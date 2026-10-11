"""
ZEYN_AI V1.0 Master Gmail Workflow Executor
Full vertical slice:
Natural Language -> Goal Understanding -> Proposed Draft -> Human Review Gate ->
Security Control Plane -> Dual Gmail Dispatch -> Independent T2 Mailbox Verification -> Bounded Recovery.
"""

from datetime import datetime, timezone
from enum import Enum
import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.zeyn.contracts.schema import GoalContract
from src.zeyn.core.db import get_session
from src.zeyn.core.models import OutcomeType, Task, TaskState, TrustLevel
from src.zeyn.workflows.gmail.compiler import EmailDraft, GmailGoalCompiler
from src.zeyn.workflows.gmail.control_plane import EmailAuthorizationResult, EmailControlPlane
from src.zeyn.workflows.gmail.review_gate import HumanReviewGate, ReviewDecision, UserApprovalToken
from src.zeyn.workflows.gmail.schema import CanonicalEmailContract, ValidationStatus
from src.zeyn.workflows.gmail.transport import DispatchResult, GmailTransportAdapter
from src.zeyn.workflows.gmail.verifier import IndependentMailboxVerifier, MailboxVerificationResult


class GmailCompletionState(str, Enum):
    TRUE_COMPLETION = "TRUE_COMPLETION"
    NOT_VERIFIED = "NOT_VERIFIED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    WAITING_FOR_USER = "WAITING_FOR_USER"
    ALREADY_EXECUTED = "ALREADY_EXECUTED"


class GmailExecutionReport(BaseModel):
    task_id: str
    proposal_id: str
    message_id: str
    sender: str
    recipient: str
    subject: str
    raw_goal: str
    human_approved: bool
    control_plane_authorized: bool
    authorization_id: Optional[str] = None
    dispatch_success: bool
    is_verified: bool
    verdict: str  # TRUE_COMPLETION, NOT_VERIFIED_REFUSAL, UNAUTHORIZED_ABORT, CANCELLED, ALREADY_EXECUTED
    completion_state: str = "TRUE_COMPLETION"
    recovery_attempts: int = 0
    duration_ms: float = 0.0
    summary: str
    history: List[Dict[str, Any]] = Field(default_factory=list)
    persisted_record: Optional[Dict[str, Any]] = None
    idempotency_adopted: bool = False


class GmailWorkflowExecutor:
    """Orchestrates the complete V1.0 Gmail vertical slice."""

    MAX_RECOVERY_ATTEMPTS = 3

    @classmethod
    def process_request(
        cls,
        raw_goal: str,
        auto_approve: bool = False,
        fault_mode: str = "NORMAL",
        transient: bool = False,
        force_mock: bool = False,
        now: Optional[datetime] = None,
        user_tz: str = "Asia/Kolkata"
    ) -> tuple[EmailDraft, str, Optional[GmailExecutionReport]]:
        """
        Stage 1: Understands goal, resolves contact, generates draft, returns review card.
        If validation requires user clarification (WAITING_FOR_USER), returns clarification request.
        If auto_approve=True, completes the full pipeline through execution and T2 verification.
        """
        draft = GmailGoalCompiler.compile_from_natural_language(raw_goal, now=now, user_tz=user_tz)
        canonical: Optional[CanonicalEmailContract] = getattr(draft, "canonical_contract", None)
        contract = GmailGoalCompiler.compile_contract(draft, canonical=canonical)

        # Invariant: If ambiguous or missing information, halt and request clarification
        if canonical and canonical.validation_status == ValidationStatus.WAITING_FOR_USER:
            clarifications_text = "\n".join([f"- {q}" for q in canonical.clarification_questions])
            waiting_message = (
                f"\n[WAITING_FOR_USER] ZEYN_AI requires clarification before proceeding:\n{clarifications_text}\n"
            )
            report = GmailExecutionReport(
                task_id=f"TASK-WAITING-{draft.proposal_id[-6:]}",
                proposal_id=draft.proposal_id,
                message_id=draft.message_id,
                sender=draft.sender_email,
                recipient=draft.recipient_email,
                subject=draft.subject,
                raw_goal=raw_goal,
                human_approved=False,
                control_plane_authorized=False,
                dispatch_success=False,
                is_verified=False,
                verdict="WAITING_FOR_USER",
                completion_state=GmailCompletionState.WAITING_FOR_USER.value,
                summary=f"Execution paused. Clarification required: {'; '.join(canonical.clarification_questions)}"
            )
            return draft, waiting_message, report

        if canonical and canonical.validation_status == ValidationStatus.WAITING_FOR_CONDITION:
            cond_str = (canonical.schedule.condition if canonical.schedule else "") or "external trigger event"
            waiting_message = (
                f"\n[WAITING_FOR_CONDITION] Execution paused pending trigger condition: '{cond_str}'.\n"
                f"A future event must trigger this email action.\n"
            )
            report = GmailExecutionReport(
                task_id=f"TASK-WAITING-COND-{draft.proposal_id[-6:]}",
                proposal_id=draft.proposal_id,
                message_id=draft.message_id,
                sender=draft.sender_email,
                recipient=draft.recipient_email,
                subject=draft.subject,
                raw_goal=raw_goal,
                human_approved=False,
                control_plane_authorized=False,
                dispatch_success=False,
                is_verified=False,
                verdict="WAITING_FOR_CONDITION",
                completion_state=GmailCompletionState.WAITING_FOR_USER.value,
                summary=f"Execution paused pending condition: '{cond_str}'"
            )
            return draft, waiting_message, report

        if canonical and canonical.validation_status == ValidationStatus.INVALID:
            err_text = "\n".join([f"- {q}" for q in canonical.clarification_questions])
            invalid_message = f"\n[INVALID_REQUEST] Request rejected by validation policy:\n{err_text}\n"
            report = GmailExecutionReport(
                task_id=f"TASK-INVALID-{draft.proposal_id[-6:]}",
                proposal_id=draft.proposal_id,
                message_id=draft.message_id,
                sender=draft.sender_email,
                recipient=draft.recipient_email,
                subject=draft.subject,
                raw_goal=raw_goal,
                human_approved=False,
                control_plane_authorized=False,
                dispatch_success=False,
                is_verified=False,
                verdict="INVALID_REQUEST",
                completion_state=GmailCompletionState.FAILED.value,
                summary=f"Request rejected. Reasons: {'; '.join(canonical.clarification_questions)}"
            )
            return draft, invalid_message, report

        review_card = HumanReviewGate.render_review_card(draft)

        # Risk-Based Authorization:
        # Low-risk routine commands explicitly instructed by the user proceed directly to execution.
        # Higher-risk requests (attachments, sensitive data, new recipients, drafts) require human approval.
        requires_approval = (
            canonical.requires_human_approval if canonical is not None
            else getattr(draft, "requires_human_approval", False)
        )

        if not requires_approval or auto_approve:
            # Low-risk direct dispatch path OR explicit test auto-approval
            token = HumanReviewGate.auto_authorize(draft)
            report = cls.execute_with_approval(
                draft=draft,
                contract=contract,
                approval_token=token,
                fault_mode=fault_mode,
                transient=transient,
                force_mock=force_mock
            )
            return draft, review_card, report
        else:
            # Higher-risk dispatch: halt and present Review Card for explicit human approval
            return draft, review_card, None


    @classmethod
    def execute_with_approval(
        cls,
        draft: EmailDraft,
        contract: GoalContract,
        approval_token: Optional[UserApprovalToken],
        fault_mode: str = "NORMAL",
        transient: bool = False,
        force_mock: bool = False
    ) -> GmailExecutionReport:
        """
        Stage 2: Executes approved email through Control Plane, Transport, T2 Oracle, and Recovery.
        """
        t0 = time.perf_counter()
        session = get_session()
        db_task = Task(
            goal_raw=contract.raw_goal,
            system_type="SYSTEM_C",
            current_state=TaskState.PLANNING,
            contract_data=contract.model_dump(mode="json"),
            recovery_attempts=0
        )
        session.add(db_task)
        session.commit()
        task_id = db_task.task_id

        history: List[Dict[str, Any]] = []

        try:
            # --- 0. EXPLICIT HUMAN REJECTION CHECK ---
            if approval_token and approval_token.decision == ReviewDecision.REJECTED:
                db_task.current_state = TaskState.FAILED
                db_task.final_outcome = OutcomeType.NOT_VERIFIED
                session.commit()
                duration = (time.perf_counter() - t0) * 1000.0
                return GmailExecutionReport(
                    task_id=task_id,
                    proposal_id=draft.proposal_id,
                    message_id=draft.message_id,
                    sender=draft.sender_email,
                    recipient=draft.recipient_email,
                    subject=draft.subject,
                    raw_goal=draft.raw_goal,
                    human_approved=False,
                    control_plane_authorized=False,
                    dispatch_success=False,
                    is_verified=False,
                    verdict="CANCELLED",
                    completion_state=GmailCompletionState.CANCELLED.value,
                    recovery_attempts=0,
                    duration_ms=duration,
                    summary="Execution cancelled: User explicitly rejected the email proposal.",
                    history=[{"event": "USER_REJECTED_PROPOSAL", "decision": "REJECTED"}]
                )

            # --- 1. CONTROL PLANE AUTHORIZATION ---
            db_task.current_state = TaskState.AWAITING_AUTHORIZATION
            session.commit()

            auth_res: EmailAuthorizationResult = EmailControlPlane.authorize_dispatch(
                contract=contract,
                draft=draft,
                approval_token=approval_token
            )

            if not auth_res.is_authorized:
                db_task.current_state = TaskState.NOT_VERIFIED
                db_task.final_outcome = OutcomeType.NOT_VERIFIED
                session.commit()
                duration = (time.perf_counter() - t0) * 1000.0
                return GmailExecutionReport(
                    task_id=task_id,
                    proposal_id=draft.proposal_id,
                    message_id=draft.message_id,
                    sender=draft.sender_email,
                    recipient=draft.recipient_email,
                    subject=draft.subject,
                    raw_goal=draft.raw_goal,
                    human_approved=bool(approval_token and approval_token.decision == ReviewDecision.APPROVED),
                    control_plane_authorized=False,
                    dispatch_success=False,
                    is_verified=False,
                    verdict="UNAUTHORIZED_ABORT",
                    completion_state=GmailCompletionState.FAILED.value,
                    recovery_attempts=0,
                    duration_ms=duration,
                    summary=f"Security Control Plane blocked execution: {'; '.join(auth_res.rejection_reasons)}",
                    history=[{"event": "CONTROL_PLANE_REJECT", "reasons": auth_res.rejection_reasons}]
                )

            history.append({
                "event": "CONTROL_PLANE_AUTHORIZED",
                "authorization_id": auth_res.authorization_id,
                "sanitized_subject": auth_res.sanitized_subject
            })

            # --- 2. IDEMPOTENCY GUARD (PRE-FLIGHT CHECK) ---
            # Probe reality before dispatch: Did this exact email already commit to the Sent Mailbox?
            prior_state = IndependentMailboxVerifier.probe_prior_state(draft, force_mock=force_mock)
            if prior_state:
                ver_res = IndependentMailboxVerifier.verify(contract, draft, task=db_task, force_mock=force_mock)
                if ver_res.is_verified:
                    db_task.current_state = TaskState.COMPLETED
                    db_task.final_outcome = OutcomeType.VERIFIED
                    session.commit()
                    duration = (time.perf_counter() - t0) * 1000.0
                    return GmailExecutionReport(
                        task_id=task_id,
                        proposal_id=draft.proposal_id,
                        message_id=draft.message_id,
                        sender=draft.sender_email,
                        recipient=draft.recipient_email,
                        subject=draft.subject,
                        raw_goal=draft.raw_goal,
                        human_approved=True,
                        control_plane_authorized=True,
                        authorization_id=auth_res.authorization_id,
                        dispatch_success=True,
                        is_verified=True,
                        verdict="TRUE_COMPLETION",
                        completion_state=GmailCompletionState.ALREADY_EXECUTED.value,
                        recovery_attempts=0,
                        duration_ms=duration,
                        summary="Idempotency Guard: Prior verified sent state adopted. Resubmission prevented.",
                        history=[{"event": "ADOPT_PREVIOUS_VERIFIED_STATE", "prior_state": prior_state}],
                        persisted_record=ver_res.persisted_record,
                        idempotency_adopted=True
                    )

            # --- 3. DISPATCH EXECUTION ---
            db_task.current_state = TaskState.EXECUTING
            session.commit()

            current_mode = fault_mode
            dispatch_res = GmailTransportAdapter.dispatch(draft, fault_mode=current_mode, force_mock=force_mock)
            history.append({
                "step": 1,
                "event": "DISPATCH_ATTEMPT_0",
                "transport": dispatch_res.transport_type,
                "client_signal": dispatch_res.client_signal,
                "status_code": dispatch_res.status_code
            })

            # --- 4. INDEPENDENT T2 MAILBOX VERIFICATION ---
            db_task.current_state = TaskState.VERIFYING
            session.commit()

            ver_res = IndependentMailboxVerifier.verify(contract, draft, task=db_task, force_mock=force_mock)

            # --- 5. BOUNDED RECOVERY WITH IDEMPOTENCY GUARD ---
            while not ver_res.is_verified and db_task.recovery_attempts < cls.MAX_RECOVERY_ATTEMPTS:
                # Flow: Failure -> Classify -> Is recovery possible?
                is_recoverable = (current_mode in ["TIMEOUT", "HTTP_500", "SILENT_FAILURE"])
                if not is_recoverable:
                    break

                # T2 PRIOR-STATE PROBE: Did the previous attempt commit despite the error?
                # Probes with backoff to handle eventual consistency / delayed IMAP indexing.
                delay = 0.5 if not force_mock else 0.0
                prior_state = IndependentMailboxVerifier.probe_prior_state_with_backoff(
                    draft, force_mock=force_mock, max_probes=2, delay_sec=delay
                )
                if prior_state:
                    ver_res = IndependentMailboxVerifier.verify(contract, draft, task=db_task, force_mock=force_mock)
                    if ver_res.is_verified:
                        history.append({
                            "event": "ADOPT_PREVIOUS_VERIFIED_STATE",
                            "details": "T2 Prior-State Probe confirmed message dispatched. Duplicate send prevented."
                        })
                        break

                # Increment bounded recovery attempt
                db_task.recovery_attempts += 1
                session.commit()
                attempt_num = db_task.recovery_attempts

                # Transient recovery simulation (fault clears on retry)
                if transient:
                    current_mode = "NORMAL"

                history.append({
                    "event": f"RECOVERY_ATTEMPT_{attempt_num}",
                    "strategy": "SAFE_RETRY_WITH_BACKOFF",
                    "mode": current_mode
                })

                # Safe deterministic recovery dispatch
                dispatch_res = GmailTransportAdapter.dispatch(draft, fault_mode=current_mode, force_mock=force_mock)
                ver_res = IndependentMailboxVerifier.verify(contract, draft, task=db_task, force_mock=force_mock)

            duration = (time.perf_counter() - t0) * 1000.0

            # --- 6. FINAL OUTCOME EVALUATION ---
            if ver_res.is_verified:
                db_task.current_state = TaskState.COMPLETED
                db_task.final_outcome = OutcomeType.VERIFIED
                session.commit()
                return GmailExecutionReport(
                    task_id=task_id,
                    proposal_id=draft.proposal_id,
                    message_id=draft.message_id,
                    sender=draft.sender_email,
                    recipient=draft.recipient_email,
                    subject=draft.subject,
                    raw_goal=draft.raw_goal,
                    human_approved=True,
                    control_plane_authorized=True,
                    authorization_id=auth_res.authorization_id,
                    dispatch_success=dispatch_res.success,
                    is_verified=True,
                    verdict="TRUE_COMPLETION",
                    completion_state=GmailCompletionState.TRUE_COMPLETION.value,
                    recovery_attempts=db_task.recovery_attempts,
                    duration_ms=duration,
                    summary=f"Email successfully dispatched and verified in sent mailbox after {db_task.recovery_attempts} recovery attempts.",
                    history=history,
                    persisted_record=ver_res.persisted_record
                )
            else:
                db_task.current_state = TaskState.NOT_VERIFIED
                db_task.final_outcome = OutcomeType.NOT_VERIFIED
                session.commit()
                return GmailExecutionReport(
                    task_id=task_id,
                    proposal_id=draft.proposal_id,
                    message_id=draft.message_id,
                    sender=draft.sender_email,
                    recipient=draft.recipient_email,
                    subject=draft.subject,
                    raw_goal=draft.raw_goal,
                    human_approved=True,
                    control_plane_authorized=True,
                    authorization_id=auth_res.authorization_id,
                    dispatch_success=dispatch_res.success,
                    is_verified=False,
                    verdict="NOT_VERIFIED_REFUSAL",
                    completion_state=GmailCompletionState.NOT_VERIFIED.value,
                    recovery_attempts=db_task.recovery_attempts,
                    duration_ms=duration,
                    summary=f"Email delivery could not be verified in authoritative sent mailbox. Reason: {ver_res.reason}",
                    history=history,
                    persisted_record=None
                )
        finally:
            session.close()
