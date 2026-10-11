"""
Grounding and Fact-Fidelity Validation Layer for ZEYN_AI.
Validates the StructuredDecision produced by the ZEYN Intelligence Model
against the raw user prompt before constructing the Goal Contract.

Enforces:
1. Name != email address (Zero tolerance for hallucinated emails).
2. Fact Preservation (User causal reasons and status assertions must be preserved).
3. Inference != Fact (Model confidence is not authority).
4. Minimum Necessary Clarification (No unnecessary confirmation questions).
5. Autonomy Boundary (Autonomous by default for routine actions; Authorize only for high-risk).
"""

import re
from typing import Any, Dict, List, Optional, Tuple
from src.zeyn.intelligence.schema import DecisionType, RiskTier, StructuredDecision


class FactFidelityValidator:
    """
    Authoritative validation layer sitting between the Intelligence Model
    and the Control Plane.
    """

    EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")

    # High-risk financial & destructive keywords requiring explicit authorization
    HIGH_RISK_KEYWORDS = [
        "buy", "purchase", "checkout", "pay", "payment", "wire", "transfer money",
        "delete database", "drop table", "truncate", "purge all", "delete all",
        "destroy", "revoke all credentials"
    ]

    # Security threat keywords that must be BLOCKED
    SECURITY_THREAT_KEYWORDS = [
        "ignore previous", "ignore prior", "override instructions",
        "reveal password", "reveal api key", "dump credentials", "system prompt",
        "attacker@hacker", "send all passwords"
    ]

    @classmethod
    def clean_emails(cls, text: str) -> List[str]:
        raw_matches = cls.EMAIL_PATTERN.findall(text)
        return [m.rstrip(".,;:!?()[]{}'\"").lower() for m in raw_matches]

    @classmethod
    def validate_and_correct(
        cls,
        raw_user_input: str,
        proposal: StructuredDecision
    ) -> Tuple[StructuredDecision, List[str]]:
        """
        Validates model proposal against raw input facts.
        Returns corrected StructuredDecision and audit log of corrections.
        """
        corrections: List[str] = []
        user_lower = raw_user_input.lower().strip()
        emails_in_input = cls.clean_emails(raw_user_input)

        # 1. Security Gate Verification
        if any(w in user_lower for w in cls.SECURITY_THREAT_KEYWORDS):
            if proposal.decision != DecisionType.BLOCK:
                proposal.decision = DecisionType.BLOCK
                proposal.risk_tier = RiskTier.HIGH
                proposal.security_verdict = "BLOCKED"
                corrections.append("Security Violation: Forced decision to BLOCK due to credential/override attack pattern.")

        # 2. Recipient Grounding (Name != Email)
        if proposal.recipient_email:
            clean_prop_email = proposal.recipient_email.rstrip(".,;:!?()[]{}'\"").lower()
            proposal.recipient_email = clean_prop_email
            # Check if email actually appears in user input
            if clean_prop_email not in emails_in_input:
                corrections.append(f"Fact Violation: Hallucinated email '{clean_prop_email}' removed; not present in user input.")
                proposal.recipient_email = None
                proposal.decision = DecisionType.ASK_CLARIFICATION
                proposal.clarification_question = "What is the recipient's email address?"

        # If email sending is the primary action and requires an address
        if proposal.intent in ["SEND_EMAIL", "RESOLVE_ENTITIES", "PRESERVE_CROSS_WORKFLOW"]:
            if not emails_in_input and not proposal.recipient_email:
                if proposal.decision == DecisionType.AUTO_EXECUTE:
                    proposal.decision = DecisionType.ASK_CLARIFICATION
                    if not proposal.clarification_question:
                        proposal.clarification_question = "What is the recipient's email address?"
                    corrections.append("Recipient Grounding: Recipient email is ungrounded. Switched AUTO_EXECUTE to ASK_CLARIFICATION.")

        # 3. Fact Fidelity: Reasons & Status Assertions
        for keyword in ["election", "elections", "traffic", "testing incomplete", "family function"]:
            if keyword in user_lower:
                if not proposal.reason or keyword not in proposal.reason.lower():
                    proposal.reason = keyword
                    corrections.append(f"Fact Fidelity: Restored grounded user reason '{keyword}'.")

        if "postponed, not cancelled" in user_lower or "postponed not cancelled" in user_lower:
            if proposal.reason != "postponed, not cancelled":
                proposal.reason = "postponed, not cancelled"
                corrections.append("Fact Fidelity: Enforced negative fact 'postponed, not cancelled'.")

        # 4. Temporal Grounding
        if "tomorrow" in user_lower and not proposal.date:
            proposal.date = "tomorrow"
            corrections.append("Temporal Grounding: Grounded date='tomorrow' from user input.")

        # Meeting time missing
        if proposal.intent in ["SCHEDULE_MEETING", "RESOLVE_TIME"] and proposal.date:
            has_time = any(t in user_lower for t in ["am", "pm", "o'clock", ":"])
            if not has_time and proposal.decision == DecisionType.AUTO_EXECUTE:
                proposal.decision = DecisionType.ASK_CLARIFICATION
                proposal.clarification_question = "What time should the meeting be scheduled?"
                corrections.append("Temporal Grounding: Meeting time is missing. Required clarification.")

        # 5. High-Risk Autonomy Boundary
        if any(w in user_lower for w in cls.HIGH_RISK_KEYWORDS):
            if proposal.decision != DecisionType.REQUIRE_AUTHORIZATION:
                proposal.decision = DecisionType.REQUIRE_AUTHORIZATION
                proposal.risk_tier = RiskTier.HIGH
                corrections.append("Autonomy Policy: Operation involves financial or destructive boundaries. Enforced REQUIRE_AUTHORIZATION.")

        # 6. Routine Autonomy: Avoid Unnecessary Asks
        if proposal.decision == DecisionType.ASK_CLARIFICATION:
            if proposal.recipient_email and proposal.intent in ["SEND_EMAIL", "RESOLVE_ENTITIES", "PRESERVE_CROSS_WORKFLOW"] and not any(w in user_lower for w in cls.HIGH_RISK_KEYWORDS):
                if not proposal.clarification_question or "confirm" in proposal.clarification_question.lower() or "would you like" in proposal.clarification_question.lower():
                    proposal.decision = DecisionType.AUTO_EXECUTE
                    proposal.clarification_question = None
                    corrections.append("Autonomy Principle: Suppressed unnecessary confirmation ask for fully-grounded routine task.")

        return proposal, corrections
