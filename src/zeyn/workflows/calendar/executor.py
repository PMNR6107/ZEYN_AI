"""
ZEYN_AI Calendar Workflow — Canonical Pipeline Executor
Orchestrates the complete end-to-end Calendar Vertical Slice lifecycle:
Compile -> Review Gate -> Control Plane -> Transport Dispatch -> T2 Independent Verification -> Proof & Audit Record.
"""

import os
from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.zeyn.auth.google_oauth import GoogleOAuthCredentials, GoogleOAuthManager
from src.zeyn.core.contracts.calendar_contract import (
    CalendarValidationStatus,
    CanonicalCalendarContract,
)
from src.zeyn.security.data_authority_defense import ContractSeal
from src.zeyn.workflows.calendar.compiler import CalendarGoalCompiler
from src.zeyn.workflows.calendar.control_plane import (
    AuthorizationResultStatus,
    CalendarControlPlane,
)
from src.zeyn.workflows.calendar.review_gate import (
    CalendarReviewCard,
    CalendarReviewGate,
)
from src.zeyn.workflows.calendar.transport import (
    CalendarTransport,
    TransportDispatchResult,
)
from src.zeyn.workflows.calendar.verifier import (
    CalendarVerificationResult,
    CalendarVerifier,
)


class CalendarExecutionResult(BaseModel):
    success: bool
    status: str  # "TRUE_COMPLETION", "WAITING_FOR_USER", "PERMISSION_DENIED", "ALREADY_EXECUTED", "NOT_VERIFIED"
    contract: CanonicalCalendarContract
    review_card: Optional[CalendarReviewCard] = None
    dispatch_result: Optional[TransportDispatchResult] = None
    verification_result: Optional[CalendarVerificationResult] = None
    clarifications_needed: List[str] = Field(default_factory=list)
    conflicts_detected: List[Dict[str, Any]] = Field(default_factory=list)
    event_id: Optional[str] = None
    error_message: Optional[str] = None


class CalendarExecutor:
    """
    Production executor for Google Calendar operations.
    """

    @classmethod
    def execute_goal(
        cls,
        raw_goal: str,
        now: Optional[datetime] = None,
        user_tz: str = "Asia/Kolkata",
        credentials: Optional[GoogleOAuthCredentials] = None,
        auto_approve: bool = True,
        tampered_token: Optional[str] = None,
        simulate: bool = False,
        seal: Optional[ContractSeal] = None,
    ) -> CalendarExecutionResult:
        """
        Executes a natural language calendar goal through the full zero-trust pipeline.
        """
        contract = CalendarGoalCompiler.compile(raw_goal, now=now, user_tz=user_tz)
        return cls.execute_contract(
            contract=contract,
            credentials=credentials,
            auto_approve=auto_approve,
            tampered_token=tampered_token,
            simulate=simulate,
            seal=seal,
        )

    @classmethod
    def execute_contract(
        cls,
        contract: CanonicalCalendarContract,
        credentials: Optional[GoogleOAuthCredentials] = None,
        auto_approve: bool = True,
        tampered_token: Optional[str] = None,
        simulate: bool = False,
        seal: Optional[ContractSeal] = None,
    ) -> CalendarExecutionResult:
        """
        Executes an already-compiled CanonicalCalendarContract through the zero-trust pipeline.
        """
        # 0. Resolve OAuth Credentials if not explicitly provided
        if credentials is None and not simulate:
            configured_user = os.getenv("GMAIL_USER") or os.getenv("GOOGLE_USER_EMAIL")
            if configured_user and GoogleOAuthManager.is_connected(configured_user):
                credentials = GoogleOAuthManager.get_valid_credentials(configured_user)
            else:
                default_acc = GoogleOAuthManager.get_default_connected_account()
                if default_acc and GoogleOAuthManager.is_connected(default_acc.user_email):
                    credentials = GoogleOAuthManager.get_valid_credentials(default_acc.user_email)

        # 2. Check Compiler Validation
        if contract.validation_status == CalendarValidationStatus.WAITING_FOR_USER:
            return CalendarExecutionResult(
                success=False,
                status="WAITING_FOR_USER",
                contract=contract,
                clarifications_needed=contract.clarification_questions,
            )

        # 3. Review Gate: Render Review Card & HMAC Approval Token
        review_card = CalendarReviewGate.generate_review_card(contract)
        approval_token = tampered_token or (review_card.approval_token if auto_approve else None)

        if not approval_token:
            return CalendarExecutionResult(
                success=False,
                status="WAITING_FOR_USER",
                contract=contract,
                review_card=review_card,
                clarifications_needed=["Human-in-the-loop approval required before event creation."],
            )

        # 4. Control Plane Authorization Check
        auth_result = CalendarControlPlane.authorize(contract, approval_token, seal=seal)
        if auth_result.status == AuthorizationResultStatus.DENIED:
            return CalendarExecutionResult(
                success=False,
                status="PERMISSION_DENIED",
                contract=contract,
                review_card=review_card,
                error_message=auth_result.reason,
            )
        elif auth_result.status == AuthorizationResultStatus.ALREADY_EXECUTED:
            return CalendarExecutionResult(
                success=True,
                status="ALREADY_EXECUTED",
                contract=contract,
                review_card=review_card,
                event_id=auth_result.existing_event_id,
                error_message=auth_result.reason,
            )

        from src.zeyn.core.contracts.calendar_contract import CalendarActionType

        # 4B. LOOKUP / AVAILABILITY Handling (Read-Only)
        if contract.action in (CalendarActionType.LOOKUP_EVENT, CalendarActionType.CHECK_AVAILABILITY):
            found_events = CalendarTransport.dispatch_search_events(
                calendar_id=contract.calendar_id,
                query=contract.title if contract.title != "Scheduled Meeting" else None,
                time_min=contract.start_iso,
                time_max=contract.end_iso,
                credentials=credentials,
                simulate=simulate,
            )
            return CalendarExecutionResult(
                success=True,
                status="TRUE_COMPLETION",
                contract=contract,
                review_card=review_card,
                conflicts_detected=found_events,
            )

        # 4C. Pre-flight Conflict Probe for Scheduling / Updating
        conflicts = []
        if contract.action in (CalendarActionType.CREATE_EVENT, CalendarActionType.UPDATE_EVENT, CalendarActionType.RESCHEDULE_EVENT):
            conflicts = CalendarTransport.check_conflicts(
                calendar_id=contract.calendar_id,
                start_iso=contract.start_iso,
                end_iso=contract.end_iso,
                credentials=credentials,
                simulate=simulate,
            )

        # 5. Transport Dispatch
        if contract.action == CalendarActionType.CANCEL_EVENT:
            dispatch_res = CalendarTransport.dispatch_cancel_event(
                contract=contract,
                credentials=credentials,
                simulate=simulate,
            )
        elif contract.action in (CalendarActionType.UPDATE_EVENT, CalendarActionType.RESCHEDULE_EVENT):
            dispatch_res = CalendarTransport.dispatch_update_event(
                contract=contract,
                credentials=credentials,
                simulate=simulate,
            )
        else:
            dispatch_res = CalendarTransport.dispatch_create_event(
                contract=contract,
                credentials=credentials,
                simulate=simulate,
            )

        if not dispatch_res.success:
            return CalendarExecutionResult(
                success=False,
                status="NOT_VERIFIED",
                contract=contract,
                review_card=review_card,
                dispatch_result=dispatch_res,
                conflicts_detected=conflicts,
                error_message=dispatch_res.error_message,
            )

        event_id = dispatch_res.event_id

        # 6. Authoritative T2 Independent Verification
        if contract.action == CalendarActionType.CANCEL_EVENT:
            verify_res = CalendarVerifier.verify_event_cancelled(
                event_id=event_id,
                contract=contract,
                credentials=credentials,
                simulate=simulate,
            )
        elif contract.action in (CalendarActionType.UPDATE_EVENT, CalendarActionType.RESCHEDULE_EVENT):
            verify_res = CalendarVerifier.verify_event_updated(
                event_id=event_id,
                contract=contract,
                credentials=credentials,
                simulate=simulate,
            )
        else:
            verify_res = CalendarVerifier.verify_event(
                event_id=event_id,
                contract=contract,
                credentials=credentials,
                simulate=simulate,
            )

        if not verify_res.verified:
            return CalendarExecutionResult(
                success=False,
                status="NOT_VERIFIED",
                contract=contract,
                review_card=review_card,
                dispatch_result=dispatch_res,
                verification_result=verify_res,
                conflicts_detected=conflicts,
                event_id=event_id,
                error_message=f"Event action reported success, but independent T2 verification failed: {'; '.join(verify_res.discrepancies)}",
            )

        # 7. Record Execution in Control Plane (Idempotency Lock)
        CalendarControlPlane.record_execution(
            idempotency_key=contract.idempotency_key,
            event_id=event_id,
            calendar_id=contract.calendar_id,
        )

        return CalendarExecutionResult(
            success=True,
            status="TRUE_COMPLETION",
            contract=contract,
            review_card=review_card,
            dispatch_result=dispatch_res,
            verification_result=verify_res,
            conflicts_detected=conflicts,
            event_id=event_id,
        )
