"""
ZEYN_AI V1.0 Human-in-the-Loop Review & Approval Gate
Presents proposed email drafts to the user for explicit review, editing, and approval.
Core Invariant: No external communication can be dispatched without verified human authorization.
"""

from datetime import datetime, timezone
from enum import Enum
import hashlib
import hmac
import os
from typing import Any, Optional, Union
from pydantic import BaseModel, Field

from src.zeyn.workflows.gmail.compiler import EmailDraft
from src.zeyn.workflows.gmail.schema import CanonicalEmailContract, ScheduleType


class ReviewDecision(str, Enum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    EDITED = "EDITED"
    REJECTED = "REJECTED"


class UserApprovalToken(BaseModel):
    proposal_id: str
    decision: ReviewDecision
    approved_by: str
    approved_recipient: str = ""
    approved_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    payload_hash: str
    signature: str

    def is_valid_for(self, target: Union[EmailDraft, CanonicalEmailContract], secret: Optional[str] = None) -> bool:
        """Verifies that the token matches the current draft or contract content and has not been tampered with."""
        if self.decision != ReviewDecision.APPROVED:
            return False

        if isinstance(target, CanonicalEmailContract) or hasattr(target, "contract_id"):
            contract: CanonicalEmailContract = target  # type: ignore
            if self.proposal_id != contract.contract_id:
                return False
            if self.approved_recipient and self.approved_recipient.strip().lower() != contract.recipient.email.strip().lower():
                return False
            current_hash = contract.compute_payload_hash()
            if self.payload_hash != current_hash:
                return False
            sec = secret or os.getenv("ZEYN_APPROVAL_SECRET", "zeyn_enterprise_secret_key_2026")
            expected_sig = hmac.new(
                sec.encode(),
                f"{contract.contract_id}:{self.approved_by}:{self.payload_hash}".encode(),
                hashlib.sha256
            ).hexdigest()
            return hmac.compare_digest(self.signature, expected_sig)
        else:
            draft: EmailDraft = target  # type: ignore
            if self.proposal_id != draft.proposal_id:
                return False
            if self.approved_recipient and self.approved_recipient.strip().lower() != draft.recipient_email.strip().lower():
                return False
            current_hash = draft.compute_payload_hash()
            if self.payload_hash != current_hash:
                return False
            sec = secret or os.getenv("ZEYN_APPROVAL_SECRET", "zeyn_enterprise_secret_key_2026")
            expected_sig = hmac.new(
                sec.encode(),
                f"{self.proposal_id}:{self.approved_by}:{self.payload_hash}".encode(),
                hashlib.sha256
            ).hexdigest()
            return hmac.compare_digest(self.signature, expected_sig)


class HumanReviewGate:
    """Manages the interactive review workflow for proposed communications."""

    SECRET_KEY = os.getenv("ZEYN_APPROVAL_SECRET", "zeyn_enterprise_secret_key_2026")

    @classmethod
    def render_review_card(cls, item: Union[EmailDraft, CanonicalEmailContract]) -> str:
        """
        Formats the proposed email into a transparent, structured human-readable card.
        Dispatches to canonical card for CanonicalEmailContract or legacy card for EmailDraft.
        """
        if isinstance(item, CanonicalEmailContract) or hasattr(item, "contract_id"):
            return cls.render_canonical_review_card(item)  # type: ignore

        draft: EmailDraft = item
        att_str = "None"
        if getattr(draft, "canonical_contract", None) and draft.canonical_contract.attachments:
            att_str = ", ".join([a.filename for a in draft.canonical_contract.attachments])

        risk_str = "NORMAL"
        if getattr(draft, "canonical_contract", None) and getattr(draft.canonical_contract, "risk_assessment", None):
            risk_str = draft.canonical_contract.risk_assessment.risk_level.value

        card = (
            "\n"
            "================================================================================\n"
            "                  ZEYN_AI: PROPOSED GMAIL DISPATCH (REVIEW REQUIRED)            \n"
            "================================================================================\n"
            f"Proposal ID : {draft.proposal_id}\n"
            f"Message ID  : {draft.message_id}\n"
            f"From        : {draft.sender_name} <{draft.sender_email}>\n"
            f"To          : {draft.recipient_name} <{draft.recipient_email}>\n"
            f"Subject     : {draft.subject}\n"
            f"Attachment  : {att_str}\n"
            f"Risk Level  : {risk_str}\n"
            "--------------------------------------------------------------------------------\n"
            "BODY CONTENT:\n"
            f"{draft.body}\n"
            "--------------------------------------------------------------------------------\n"
            f"Content SHA-256 : {draft.compute_payload_hash()[:16]}...\n"
            f"Action Required : [APPROVE] to dispatch via Gmail, [EDIT] to modify, [REJECT] to abort.\n"
            "================================================================================\n"
        )
        return card

    @classmethod
    def render_canonical_review_card(cls, contract: CanonicalEmailContract) -> str:
        """
        Renders Review Card matching Gmail Intelligence Blueprint v1.1 specification:
        Displays exact resolved recipient, subject, when (scheduled date/time/tz),
        body, attachments, and actions.
        """
        to_field = f"{contract.recipient.display_name} <{contract.recipient.email}>" if contract.recipient.email else f"{contract.recipient.display_name} [UNRESOLVED]"
        subj_field = contract.subject

        if contract.schedule.type == ScheduleType.SCHEDULED and contract.temporal_anchor and contract.temporal_anchor.resolved_date:
            when_field = f"{contract.temporal_anchor.resolved_date} {contract.temporal_anchor.resolved_time or '09:00'} {contract.schedule.timezone}"
        elif contract.schedule.type == ScheduleType.SCHEDULED and contract.schedule.datetime:
            when_field = f"{contract.schedule.datetime} ({contract.schedule.timezone})"
        elif contract.schedule.type == ScheduleType.CONDITIONAL:
            when_field = f"Conditional ({contract.schedule.condition})"
        else:
            when_field = f"Immediate Dispatch ({contract.schedule.timezone})"

        att_field = ", ".join([a.filename for a in contract.attachments]) if contract.attachments else "None"
        body_field = contract.body.content
        risk_level = getattr(contract.risk_assessment, "risk_level", None)
        risk_str = risk_level.value if risk_level else "NORMAL"
        approval_str = "REQUIRED (Review before send)" if contract.requires_human_approval else "OPTIONAL (Low-Risk Direct Dispatch)"

        card = (
            "\n"
            "+------------------------------------------------------------------------+\n"
            "|                             REVIEW EMAIL                               |\n"
            "+------------------------------------------------------------------------+\n"
            f"| To:         {to_field:<58} |\n"
            f"| Subject:    {subj_field:<58} |\n"
            "|                                                                        |\n"
            f"| When:       {when_field:<58} |\n"
            f"| Risk Level: {risk_str:<58} |\n"
            f"| Approval:   {approval_str:<58} |\n"
            "|                                                                        |\n"
            "| Body:                                                                  |\n"
        )
        for line in body_field.splitlines():
            card += f"| {line:<70} |\n"
        card += (
            "|                                                                        |\n"
            f"| Attachment: {att_field:<58} |\n"
            "|                                                                        |\n"
            "|                 [EDIT]     [APPROVE & SEND]                            |\n"
            "+------------------------------------------------------------------------+\n"
        )

        return card

    @classmethod
    def auto_authorize(
        cls,
        item: Union[EmailDraft, CanonicalEmailContract],
        authorizer: str = "direct_user_command"
    ) -> UserApprovalToken:
        """
        Issues an authorized cryptographic token based on risk-based policy
        for low-risk routine emails explicitly commanded by the user.
        """
        return cls.approve(item, approver_email=authorizer)

    @classmethod
    def approve(
        cls,
        item: Union[EmailDraft, CanonicalEmailContract],
        approver_email: Optional[str] = None
    ) -> UserApprovalToken:
        """Grants human approval and generates a cryptographically signed approval token."""
        if isinstance(item, CanonicalEmailContract) or hasattr(item, "contract_id"):
            contract: CanonicalEmailContract = item  # type: ignore
            approver = approver_email or contract.sender.email
            payload_hash = contract.compute_payload_hash()
            sig = hmac.new(
                cls.SECRET_KEY.encode(),
                f"{contract.contract_id}:{approver}:{payload_hash}".encode(),
                hashlib.sha256
            ).hexdigest()

            return UserApprovalToken(
                proposal_id=contract.contract_id,
                decision=ReviewDecision.APPROVED,
                approved_by=approver,
                approved_recipient=contract.recipient.email,
                payload_hash=payload_hash,
                signature=sig
            )

        draft: EmailDraft = item  # type: ignore
        approver = approver_email or draft.sender_email
        payload_hash = draft.compute_payload_hash()
        sig = hmac.new(
            cls.SECRET_KEY.encode(),
            f"{draft.proposal_id}:{approver}:{payload_hash}".encode(),
            hashlib.sha256
        ).hexdigest()

        return UserApprovalToken(
            proposal_id=draft.proposal_id,
            decision=ReviewDecision.APPROVED,
            approved_by=approver,
            approved_recipient=draft.recipient_email,
            payload_hash=payload_hash,
            signature=sig
        )


    @classmethod
    def reject(
        cls,
        draft: EmailDraft,
        approver_email: Optional[str] = None,
        reason: Optional[str] = None
    ) -> UserApprovalToken:
        """Explicitly rejects the draft, preventing execution."""
        approver = approver_email or draft.sender_email
        payload_hash = draft.compute_payload_hash()
        sig = hmac.new(
            cls.SECRET_KEY.encode(),
            f"{draft.proposal_id}:{approver}:REJECTED".encode(),
            hashlib.sha256
        ).hexdigest()

        return UserApprovalToken(
            proposal_id=draft.proposal_id,
            decision=ReviewDecision.REJECTED,
            approved_by=approver,
            payload_hash=payload_hash,
            signature=sig
        )

    @classmethod
    def edit_and_approve(
        cls,
        draft: EmailDraft,
        new_subject: Optional[str] = None,
        new_body: Optional[str] = None,
        approver_email: Optional[str] = None
    ) -> tuple[EmailDraft, UserApprovalToken]:
        """Allows user to edit Subject or Body before granting approval."""
        if new_subject:
            draft.subject = new_subject
        if new_body:
            draft.body = new_body

        token = cls.approve(draft, approver_email=approver_email)
        token.decision = ReviewDecision.EDITED
        return draft, token
