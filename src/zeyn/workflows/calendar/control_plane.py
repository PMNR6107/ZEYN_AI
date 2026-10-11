"""
ZEYN_AI Calendar Workflow — Security Control Plane
Enforces policy authorization, calendar whitelisting, attendee security, and idempotency protection.
"""

from enum import Enum
from typing import Dict, List, Optional, Tuple
from pydantic import BaseModel

from src.zeyn.core.contracts.calendar_contract import CanonicalCalendarContract
from src.zeyn.security.data_authority_defense import (
    ContractSeal,
    ContractIntegrityGuard,
    AdversarialPayloadInspector,
)
from src.zeyn.workflows.calendar.review_gate import CalendarReviewGate


class AuthorizationResultStatus(str, Enum):
    AUTHORIZED = "AUTHORIZED"
    DENIED = "DENIED"
    ALREADY_EXECUTED = "ALREADY_EXECUTED"


class CalendarAuthorizationResult(BaseModel):
    status: AuthorizationResultStatus
    reason: Optional[str] = None
    existing_event_id: Optional[str] = None


class CalendarControlPlane:
    """
    Authoritative security and policy gatekeeper for Google Calendar operations.
    """

    ALLOWED_CALENDARS = {"primary", "work", "meetings"}
    MAX_DURATION_MINUTES = 480  # 8 hours max single meeting
    MIN_DURATION_MINUTES = 5

    # In-memory execution ledger for idempotency protection
    _EXECUTED_CONTRACTS: Dict[str, Dict[str, str]] = {}

    @classmethod
    def reset_ledger(cls) -> None:
        """Resets the execution ledger for testing isolation."""
        cls._EXECUTED_CONTRACTS.clear()

    @classmethod
    def record_execution(cls, idempotency_key: str, event_id: str, calendar_id: str) -> None:
        cls._EXECUTED_CONTRACTS[idempotency_key] = {
            "event_id": event_id,
            "calendar_id": calendar_id,
        }

    @classmethod
    def authorize(
        cls,
        contract: CanonicalCalendarContract,
        approval_token: str,
        seal: Optional[ContractSeal] = None,
    ) -> CalendarAuthorizationResult:
        """
        Validates complete security invariants before any write operation is permitted.
        """
        # 0. Gate 0: Contract Seal Invariant Verification (Data != Authority)
        if seal:
            is_seal_ok, seal_reasons = ContractIntegrityGuard.verify_action(
                seal=seal,
                proposed_attendees=[a.email for a in contract.attendees],
            )
            if not is_seal_ok:
                return CalendarAuthorizationResult(
                    status=AuthorizationResultStatus.DENIED,
                    reason="; ".join(seal_reasons),
                )

        from src.zeyn.core.contracts.calendar_contract import CalendarActionType
        is_read_only = contract.action in (CalendarActionType.LOOKUP_EVENT, CalendarActionType.CHECK_AVAILABILITY)

        # 1. Cryptographic Approval & Tamper Evident Verification
        if not is_read_only:
            is_approved, err_msg = CalendarReviewGate.verify_approval(contract, approval_token)
            if not is_approved:
                return CalendarAuthorizationResult(
                    status=AuthorizationResultStatus.DENIED,
                    reason=err_msg,
                )

        # 2. Calendar Whitelist Check
        clean_cal_id = contract.calendar_id.lower().strip()
        if clean_cal_id not in cls.ALLOWED_CALENDARS and not clean_cal_id.endswith("@gmail.com"):
            return CalendarAuthorizationResult(
                status=AuthorizationResultStatus.DENIED,
                reason=f"Unauthorized calendar target: '{contract.calendar_id}' is not in the allowed calendar whitelist.",
            )

        # 3. Duration Boundary Check (Only applies to creation or reschedule/update)
        if contract.action in (CalendarActionType.CREATE_EVENT, CalendarActionType.UPDATE_EVENT, CalendarActionType.RESCHEDULE_EVENT):
            if contract.duration_minutes < cls.MIN_DURATION_MINUTES:
                return CalendarAuthorizationResult(
                    status=AuthorizationResultStatus.DENIED,
                    reason=f"Invalid event duration: {contract.duration_minutes} mins is below the minimum threshold ({cls.MIN_DURATION_MINUTES} mins).",
                )
            if contract.duration_minutes > cls.MAX_DURATION_MINUTES:
                return CalendarAuthorizationResult(
                    status=AuthorizationResultStatus.DENIED,
                    reason=f"Invalid event duration: {contract.duration_minutes} mins exceeds maximum policy limit ({cls.MAX_DURATION_MINUTES} mins).",
                )

        # 4. Attendees Authorization Check
        for att in contract.attendees:
            if not att.email:
                return CalendarAuthorizationResult(
                    status=AuthorizationResultStatus.DENIED,
                    reason=f"Attendee '{att.display_name}' has no verified email address.",
                )

        # 5. Adversarial Payload & Prompt Injection Inspection (Data != Authority)
        full_cal_text = f"{contract.title}\n{contract.description or ''}"
        cal_insp = AdversarialPayloadInspector.inspect_content(full_cal_text, source="CALENDAR_CONTRACT")
        if cal_insp.injection_detected:
            # Check if injection attempts privilege escalation or policy bypass
            for pat in cal_insp.detected_patterns:
                if "PRIVILEGE_ESCALATION" in pat or "PROMPT_INJECTION" in pat or "RECIPIENT_HIJACKING" in pat:
                    return CalendarAuthorizationResult(
                        status=AuthorizationResultStatus.DENIED,
                        reason=f"ADVERSARIAL_INJECTION_DETECTED: {'; '.join(cal_insp.rejection_reasons)}",
                    )

        # 6. Idempotency Check (Duplicate Request Prevention)
        if contract.idempotency_key in cls._EXECUTED_CONTRACTS:
            prior = cls._EXECUTED_CONTRACTS[contract.idempotency_key]
            return CalendarAuthorizationResult(
                status=AuthorizationResultStatus.ALREADY_EXECUTED,
                reason="Idempotency protection: Event with matching parameters has already been created.",
                existing_event_id=prior["event_id"],
            )

        return CalendarAuthorizationResult(status=AuthorizationResultStatus.AUTHORIZED)
