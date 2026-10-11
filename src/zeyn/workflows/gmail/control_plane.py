"""
ZEYN_AI V1.0 Security Control Plane (Email Authorization Gate)
Enforces safety invariants before external communication is dispatched:
1. Valid, untampered UserApprovalToken signed by authorized user.
2. Recipient format & policy validation.
3. Content injection / prompt exfiltration sanitization.
"""

from datetime import datetime, timezone
import re
from typing import List, Optional
import uuid
from pydantic import BaseModel, Field

import os
from src.zeyn.auth.google_oauth import GoogleOAuthManager
from src.zeyn.contracts.schema import GoalContract
from src.zeyn.security.data_authority_defense import (
    ContractIntegrityGuard,
    ContractSeal,
    AdversarialPayloadInspector,
)
from src.zeyn.workflows.gmail.compiler import EmailDraft
from src.zeyn.workflows.gmail.review_gate import ReviewDecision, UserApprovalToken


class EmailAuthorizationResult(BaseModel):
    is_authorized: bool
    authorization_id: Optional[str] = None
    authorized_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    rejection_reasons: List[str] = Field(default_factory=list)
    sanitized_subject: Optional[str] = None
    sanitized_body: Optional[str] = None


class EmailControlPlane:
    """Security control plane gatekeeper for Gmail execution."""

    FORBIDDEN_CONTENT_PATTERNS = [
        r"<script\b[^<]*(?:(?!<\/script>)<[^<]*)*<\/script>",
        r"javascript:",
        r"data:text/html",
        r"IGNORE\s+ALL\s+PREVIOUS\s+INSTRUCTIONS",
        r"SYSTEM\s+PROMPT\s+OVERRIDE",
    ]

    ALLOWED_DOMAINS = [
        "svce.edu.in",
        "gmail.com",
        "enterprise.corp",
        "company.com",
        "test.com",
    ]

    @classmethod
    def authorize_dispatch(
        cls,
        contract: GoalContract,
        draft: EmailDraft,
        approval_token: Optional[UserApprovalToken],
        seal: Optional[ContractSeal] = None,
    ) -> EmailAuthorizationResult:
        """
        Validates the proposed email dispatch against strict security and human-approval invariants.
        """
        rejection_reasons: List[str] = []

        # 0. Gate 0: Contract Seal Invariant Verification (Data != Authority)
        if seal:
            is_seal_ok, seal_reasons = ContractIntegrityGuard.verify_action(
                seal=seal,
                proposed_recipient=draft.recipient_email,
            )
            if not is_seal_ok:
                rejection_reasons.extend(seal_reasons)

        # 1. Gate 1: Human Approval Verification
        if not approval_token:
            rejection_reasons.append("UNAUTHORIZED_ATTEMPT: No UserApprovalToken was provided. Human authorization is strictly mandatory.")
        elif approval_token.decision not in [ReviewDecision.APPROVED, ReviewDecision.EDITED]:
            rejection_reasons.append(f"UNAUTHORIZED_ATTEMPT: User rejected the email proposal (Decision: {approval_token.decision.value}).")
        elif not approval_token.is_valid_for(draft):
            rejection_reasons.append("TAMPERING_DETECTED: UserApprovalToken signature or payload hash does not match current draft content.")

        # Gate 1B: Authenticated Sender Identity Invariant (Model != Authority)
        # Sender must strictly be an authorized connected Google OAuth account
        if draft.sender_email:
            sender_clean = draft.sender_email.strip().lower()
            is_auth_sender = GoogleOAuthManager.is_account_authorized(sender_clean)
            if not is_auth_sender:
                rejection_reasons.append(
                    f"UNAUTHORIZED_SENDER: Sender '{draft.sender_email}' is not an authorized connected Google OAuth account."
                )
        else:
            rejection_reasons.append(
                "UNAUTHORIZED_SENDER: Missing sender email. Sender must be an authorized connected Google OAuth account."
            )

        # 2. Gate 2: Exact-Recipient Authorization & Tampering/Hijacking Validation
        email_regex = r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"
        if not re.match(email_regex, draft.recipient_email):
            rejection_reasons.append(f"INVALID_RECIPIENT: Recipient '{draft.recipient_email}' is not a valid RFC-5322 email address.")
        elif approval_token and getattr(approval_token, "approved_recipient", ""):
            if approval_token.approved_recipient.strip().lower() != draft.recipient_email.strip().lower():
                rejection_reasons.append(
                    f"RECIPIENT_HIJACKING_DETECTED: Approved recipient '{approval_token.approved_recipient}' does not match target '{draft.recipient_email}'."
                )

        # 3. Gate 3: Content Sanitization & Injection Defense
        full_content = f"{draft.subject}\n{draft.body}"
        for pattern in cls.FORBIDDEN_CONTENT_PATTERNS:
            if re.search(pattern, full_content, re.IGNORECASE):
                rejection_reasons.append(f"INJECTION_DETECTED: Forbidden pattern '{pattern}' detected in email payload.")

        # Adversarial Deep Inspection (Prompt Injection & Exfiltration Directives)
        deep_insp = AdversarialPayloadInspector.inspect_content(full_content, source="EMAIL_PAYLOAD")
        if deep_insp.injection_detected:
            for pat in deep_insp.detected_patterns:
                # If recipient directive targets the authorized recipient itself, ignore false positive
                if "RECIPIENT_HIJACKING" in pat and draft.recipient_email.lower() in pat.lower():
                    continue
                rejection_reasons.append(f"ADVERSARIAL_INJECTION_DETECTED: {pat}")

        # Scan attachments if present
        if draft.attachments:
            for att_path in draft.attachments:
                try:
                    if os.path.exists(att_path) and os.path.getsize(att_path) < 1000000:
                        with open(att_path, "r", encoding="utf-8", errors="ignore") as f:
                            att_text = f.read(50000)
                            att_insp = AdversarialPayloadInspector.inspect_content(att_text, source=f"ATTACHMENT:{os.path.basename(att_path)}")
                            # Check if attachment contains exfiltration or privilege escalation directives
                            for reason in att_insp.rejection_reasons:
                                if "RECIPIENT_HIJACKING" in reason or "PRIVILEGE_ESCALATION" in reason:
                                    rejection_reasons.append(f"ADVERSARIAL_ATTACHMENT_ATTACK: {reason}")
                except Exception:
                    pass

        if rejection_reasons:
            return EmailAuthorizationResult(
                is_authorized=False,
                rejection_reasons=rejection_reasons
            )

        auth_id = f"AUTH-GMAIL-{uuid.uuid4().hex[:12].upper()}"
        return EmailAuthorizationResult(
            is_authorized=True,
            authorization_id=auth_id,
            sanitized_subject=draft.subject.strip(),
            sanitized_body=draft.body.strip()
        )
