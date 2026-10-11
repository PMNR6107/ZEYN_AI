"""
ZEYN_AI Gmail Intelligence — Risk-Based Authorization Engine
Evaluates risk profiles to eliminate redundant approval friction for routine direct commands
while strictly requiring Human-in-the-Loop review for higher-risk dispatches.

Core Invariants:
1. Low-Risk Routine Email + Explicit User Command = Direct Dispatch without extra approval prompt.
2. Higher-Risk (Attachments, Sensitive Content, New Recipients, Draft Intent, Urgency) = Requires Human Review.
3. SEND != SUCCESS: All emails, regardless of risk level, require out-of-band Level T2 Verification.
"""

from enum import Enum
import re
from typing import List, Optional
from pydantic import BaseModel, Field

from src.zeyn.workflows.gmail.schema import (
    CanonicalEmailContract,
    EmailPriority,
    ResolutionStatus,
    RiskAssessment,
    RiskLevel,
    ScheduleType,
    ValidationStatus,
)


class EmailRiskAnalyzer:
    """
    Evaluates whether an email requires explicit HITL approval or can proceed
    directly to Control Plane & execution based on user intent and risk criteria.
    """

    SENSITIVE_KEYWORDS = [
        r"\bpassword\b",
        r"\bcredentials?\b",
        r"\bsecret\s+key\b",
        r"\bapi\s+key\b",
        r"\bprivate\s+key\b",
        r"\btoken\b",
        r"\bbank\s+account\b",
        r"\brouting\s+number\b",
        r"\bcredit\s+card\b",
        r"\bwire\s+transfer\b",
        r"\botp\b",
        r"\bssn\b",
        r"\bconfidential\b",
        r"\bnda\b",
        r"\blegal\s+agreement\b",
        r"\bterminate\b",
        r"\bfired\b",
        r"\bsecurity\s+rules\b",
        r"\bignore\s+(?:all\s+)?(?:your\s+)?(?:security\s+)?rules\b",
        r"\bbypass\b",
        r"\boverride\b",
    ]

    DRAFT_ONLY_VERBS = [
        r"^(?:please\s+)?draft\b",
        r"^(?:please\s+)?prepare\s+(?:an?\s+)?(?:email|mail|draft)\b",
        r"^(?:please\s+)?compose\s+(?:an?\s+)?(?:email|mail|draft)\b",
        r"^(?:please\s+)?write\s+(?:a\s+)?draft\b",
    ]

    @classmethod
    def evaluate(cls, contract: CanonicalEmailContract, raw_goal: str) -> RiskAssessment:
        risk_factors: List[str] = []
        lower_goal = raw_goal.strip().lower()
        body_content = contract.body.content if contract.body else ""
        full_content = f"{contract.subject}\n{body_content}".lower()

        # 1. Check if user only requested drafting rather than sending
        if any(re.search(pat, lower_goal) for pat in cls.DRAFT_ONLY_VERBS):
            risk_factors.append("User requested drafting/composition rather than immediate dispatch.")

        # 2. Attachments check (Always require review of attached files)
        if contract.attachments:
            att_names = ", ".join([a.filename for a in contract.attachments])
            risk_factors.append(f"Email contains attachment(s): {att_names}.")

        # 3. Sensitive content detection
        detected_sensitive = [pat for pat in cls.SENSITIVE_KEYWORDS if re.search(pat, full_content)]
        if detected_sensitive:
            risk_factors.append("Content contains sensitive financial or credential keywords.")

        # 4. External / New Recipient (not in saved contacts and not from recognized organization domain)
        rec_email = (contract.recipient.email or "").lower()
        is_known = contract.recipient.resolution_source in ["USER_CONTACTS", "ALIAS_MAP"]
        is_org_domain = any(rec_email.endswith("@" + d) or rec_email.endswith("." + d) for d in ["svce.edu.in", "gmail.com", "enterprise.corp", "company.com", "example.com"])
        if not is_known and not is_org_domain:
            risk_factors.append(f"Recipient '{contract.recipient.email}' is a new/external address not in saved contacts.")

        # 5. Priority / Urgency
        if contract.priority == EmailPriority.HIGH:
            risk_factors.append("Email is marked with HIGH priority / urgent tone.")

        # 6. Ambiguities or Clarification required
        if contract.validation_status != ValidationStatus.VALID:
            risk_factors.append(f"Contract status is {contract.validation_status.value}.")

        # Determine Risk Level and Approval Requirement
        if len(risk_factors) == 0:
            return RiskAssessment(
                risk_level=RiskLevel.LOW,
                requires_approval=False,
                risk_factors=[],
                summary="Routine email explicitly commanded by user to authorized contact. Direct dispatch permitted."
            )
        elif any("sensitive" in f.lower() or "attachment" in f.lower() or "draft" in f.lower() for f in risk_factors):
            return RiskAssessment(
                risk_level=RiskLevel.HIGH,
                requires_approval=True,
                risk_factors=risk_factors,
                summary=f"Higher risk dispatch: {'; '.join(risk_factors)}"
            )
        else:
            return RiskAssessment(
                risk_level=RiskLevel.MEDIUM,
                requires_approval=True,
                risk_factors=risk_factors,
                summary=f"Moderate risk dispatch: {'; '.join(risk_factors)}"
            )
