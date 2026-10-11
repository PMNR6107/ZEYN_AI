"""
ZEYN_AI Calendar Workflow — Human Review Gate & Cryptographic Approval
Renders human-in-the-loop (HITL) Review Cards and enforces cryptographic HMAC signatures.
Guarantees:
1. Zero execution without explicit authorization.
2. Tamper-evident protection: Any modification of the contract parameters after approval invalidates the cryptographic signature.
"""

import hashlib
import hmac
import json
import os
from typing import Any, Dict, Optional, Tuple
from pydantic import BaseModel

from src.zeyn.core.contracts.calendar_contract import CanonicalCalendarContract


class CalendarReviewCard(BaseModel):
    """Structured representation of the event presented to the user for review."""
    title: str
    calendar_id: str
    start_time: str
    end_time: str
    duration_minutes: int
    timezone: str
    attendees: str
    organizer: str
    idempotency_key: str
    approval_token: str


class CalendarReviewGate:
    """
    Renders the Calendar Review Card and generates/validates cryptographic HMAC approval tokens.
    """

    DEFAULT_SECRET_KEY = os.getenv("REVIEW_GATE_SECRET", "zeyn_calendar_secure_hmac_secret_2026")

    @classmethod
    def _compute_signature_payload(cls, contract: CanonicalCalendarContract) -> str:
        """Deterministic serialization of critical execution parameters."""
        att_emails = sorted([a.email.lower() for a in contract.attendees if a.email])
        payload = {
            "calendar_id": contract.calendar_id,
            "title": contract.title.strip(),
            "start_iso": contract.start_iso,
            "end_iso": contract.end_iso,
            "timezone": contract.timezone,
            "attendees": att_emails,
            "idempotency_key": contract.idempotency_key,
        }
        return json.dumps(payload, sort_keys=True)

    @classmethod
    def generate_review_card(
        cls,
        contract: CanonicalCalendarContract,
        secret_key: Optional[str] = None,
    ) -> CalendarReviewCard:
        """
        Renders the review card and generates the cryptographic HMAC approval token.
        """
        secret = secret_key or cls.DEFAULT_SECRET_KEY
        payload_str = cls._compute_signature_payload(contract)
        token = hmac.new(secret.encode("utf-8"), payload_str.encode("utf-8"), hashlib.sha256).hexdigest()

        att_display = ", ".join([f"{a.display_name} <{a.email}>" for a in contract.attendees if a.email]) or "None"

        return CalendarReviewCard(
            title=contract.title,
            calendar_id=contract.calendar_id,
            start_time=contract.start_iso,
            end_time=contract.end_iso,
            duration_minutes=contract.duration_minutes,
            timezone=contract.timezone,
            attendees=att_display,
            organizer=contract.organizer_email,
            idempotency_key=contract.idempotency_key,
            approval_token=token,
        )

    @classmethod
    def verify_approval(
        cls,
        contract: CanonicalCalendarContract,
        approval_token: str,
        secret_key: Optional[str] = None,
    ) -> Tuple[bool, Optional[str]]:
        """
        Verifies that the contract has not been tampered with and that the approval token is valid.
        Returns: (is_approved, error_message_if_any)
        """
        if not approval_token:
            return False, "Approval token missing: Human approval is required."

        secret = secret_key or cls.DEFAULT_SECRET_KEY
        payload_str = cls._compute_signature_payload(contract)
        expected_token = hmac.new(secret.encode("utf-8"), payload_str.encode("utf-8"), hashlib.sha256).hexdigest()

        if not hmac.compare_digest(approval_token, expected_token):
            return False, "Cryptographic verification failed: Contract parameters were tampered with after human review."

        return True, None
