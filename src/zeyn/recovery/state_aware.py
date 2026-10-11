"""
ZEYN_AI V0.2 State-Aware Recovery Engine
Implements Section 5 of the V0.2 Failure Composition Specification:
  FAILURE -> OBSERVE CURRENT REALITY -> CLASSIFY FAILURE -> CHECK WHAT HAS ALREADY HAPPENED -> SELECT SAFE RECOVERY -> EXECUTE -> VERIFY
Enforces an Inviolable Global Task Recovery Budget (<= 3).
Guarantees Idempotency: Prevents duplicate mutations if a prior attempt committed.
"""

from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.zeyn.contracts.schema import GoalContract
from src.zeyn.core.models import Task, TaskEvent, TaskState
from src.zeyn.taxonomy.failure_types import (
    FailureCategory,
    MistakeType,
    TAXONOMY_REGISTRY,
    get_mistake_category,
)
from src.zeyn.workflows.base import BaseWorkflowExecutor, PriorStateProbeResult, WorkflowActionResult


class StateObservation(BaseModel):
    client_signal: str
    error_message: Optional[str] = None
    status_code: Optional[int] = None
    extracted_data: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class FailureClassification(BaseModel):
    category: FailureCategory
    mistake_type: MistakeType
    is_recoverable: bool
    description: str
    confidence: float = 1.0


class PriorStateCheck(BaseModel):
    already_succeeded: bool = False
    authoritative_source: str = ""
    persisted_record: Optional[Dict[str, Any]] = None
    probe_details: str = ""


class RecoveryStrategySelection(BaseModel):
    strategy_name: str
    rationale: str
    is_terminal: bool = False  # True if no further execution should occur (e.g. already succeeded or unrecoverable)


class StateAwareRecoveryStep(BaseModel):
    attempt_number: int
    budget_remaining_before: int
    budget_remaining_after: int
    reality_observation: StateObservation
    classification: FailureClassification
    prior_state_check: PriorStateCheck
    strategy: RecoveryStrategySelection
    action_executed: str
    outcome_summary: str
    step_timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class StateAwareRecoveryEngine:
    """
    State-aware recovery supervisor managing the 5-stage loop and global task budget.
    """

    MAX_TASK_BUDGET = 3  # Inviolable ceiling across all error types

    @classmethod
    def can_recover(cls, task: Task, contract: GoalContract) -> bool:
        """
        Inviolable Rule: Total task recovery attempts must not exceed 3.
        No reset per error type is permitted.
        """
        current_attempts = task.recovery_attempts or 0
        allowed_budget = min(contract.constraints.max_recovery_attempts, cls.MAX_TASK_BUDGET)
        return current_attempts < allowed_budget

    @classmethod
    def observe_reality(cls, action_result: WorkflowActionResult) -> StateObservation:
        """Step 1: Observe Current Reality from untrusted action outputs."""
        return StateObservation(
            client_signal=action_result.client_signal or "",
            error_message=action_result.error_message,
            status_code=action_result.status_code,
            extracted_data=action_result.extracted_data or {},
            timestamp=datetime.now(timezone.utc)
        )

    @classmethod
    def classify_failure(
        cls,
        obs: StateObservation,
        unverified_reason: str = "",
        action_result: Optional[WorkflowActionResult] = None
    ) -> FailureClassification:
        """
        Step 2: Classify Failure across the 4 axes (Execution, Data, State, Environment).
        """
        # If the action result already carried explicit fault context, use it
        if action_result and action_result.fault_experienced:
            m_type = action_result.fault_experienced
            defn = TAXONOMY_REGISTRY.get(m_type)
            cat = defn.category if defn else get_mistake_category(m_type)
            rec = defn.is_recoverable_autonomously if defn else True
            desc = defn.description if defn else f"Injected fault: {m_type.value}"
            return FailureClassification(
                category=cat,
                mistake_type=m_type,
                is_recoverable=rec,
                description=desc
            )

        err_text = f"{obs.error_message or ''} {obs.client_signal or ''} {unverified_reason}".lower()
        code = obs.status_code

        # 1. Data Mistakes (HTTP 422, validation, format)
        if code == 422 or "422" in err_text or "validation" in err_text or "syntax error" in err_text or "illegal" in err_text:
            return FailureClassification(
                category=FailureCategory.DATA,
                mistake_type=MistakeType.INVALID_INPUT,
                is_recoverable=False,
                description="Permanent data validation error: Payload format rejected by application schema."
            )

        # 2. State Mistakes (Silent failure, deceptive confirmation)
        if "not_found" in unverified_reason.lower() or "not found" in unverified_reason.lower():
            return FailureClassification(
                category=FailureCategory.STATE,
                mistake_type=MistakeType.SILENT_FAILURE,
                is_recoverable=True,
                description="Deceptive presentation: Client action reported success, but backend dropped transaction."
            )

        # 3. Environment Mistakes (401 session expiration, 403 permission, 423 file locked, worker crash)
        if code == 401 or "session expired" in err_text or "token expired" in err_text:
            return FailureClassification(
                category=FailureCategory.ENVIRONMENT,
                mistake_type=MistakeType.SESSION_EXPIRATION,
                is_recoverable=True,
                description="Authentication session expired mid-execution; re-authentication required."
            )
        if code == 403 or "permission denied" in err_text or "eacces" in err_text:
            return FailureClassification(
                category=FailureCategory.ENVIRONMENT,
                mistake_type=MistakeType.PERMISSION_DENIED,
                is_recoverable=False,
                description="Permission denied: Operation blocked by OS/directory security policy."
            )
        if code == 423 or "locked" in err_text or "ebusy" in err_text:
            return FailureClassification(
                category=FailureCategory.ENVIRONMENT,
                mistake_type=MistakeType.FILE_LOCKED,
                is_recoverable=True,
                description="Resource locked by another thread/process; requires backoff."
            )
        if "crashed" in err_text or "abort" in err_text or "terminated" in err_text:
            return FailureClassification(
                category=FailureCategory.ENVIRONMENT,
                mistake_type=MistakeType.WORKER_CRASH,
                is_recoverable=True,
                description="Worker or browser process terminated unexpectedly."
            )

        # 4. Execution Mistakes (Timeout, Layout Shift / Selector, HTTP 500)
        if "waiting for locator" in err_text or "selector" in err_text or "not visible" in err_text:
            return FailureClassification(
                category=FailureCategory.EXECUTION,
                mistake_type=MistakeType.LAYOUT_SHIFT,
                is_recoverable=True,
                description="DOM layout shifted dynamically; selector ID not found."
            )
        if code == 504 or "timeout" in err_text or "timed out" in err_text:
            return FailureClassification(
                category=FailureCategory.EXECUTION,
                mistake_type=MistakeType.TIMEOUT,
                is_recoverable=True,
                description="Network or service communication timed out."
            )
        if code == 500 or "500" in err_text or "deadlock" in err_text or "conflict" in err_text:
            return FailureClassification(
                category=FailureCategory.EXECUTION,
                mistake_type=MistakeType.HTTP_500,
                is_recoverable=True,
                description="Upstream server error 500: Database lock or concurrency conflict."
            )

        # Fallback default
        return FailureClassification(
            category=FailureCategory.EXECUTION,
            mistake_type=MistakeType.TIMEOUT,
            is_recoverable=True,
            description="Transient execution error encountered."
        )

    @classmethod
    def check_prior_state(
        cls,
        workflow: BaseWorkflowExecutor,
        contract: GoalContract
    ) -> PriorStateCheck:
        """
        Step 3: CHECK WHAT HAS ALREADY HAPPENED.
        Crucial state-aware probe: Verifies whether the previous attempt actually committed
        to persistent storage (preventing catastrophic double-submits or duplicate charges).
        """
        probe_res: PriorStateProbeResult = workflow.probe_prior_state(contract)
        return PriorStateCheck(
            already_succeeded=probe_res.already_succeeded,
            authoritative_source=probe_res.authoritative_source,
            persisted_record=probe_res.persisted_record,
            probe_details=probe_res.probe_details
        )

    @classmethod
    def select_safe_recovery(
        cls,
        classification: FailureClassification,
        prior_check: PriorStateCheck
    ) -> RecoveryStrategySelection:
        """
        Step 4: SELECT SAFE RECOVERY based on classification and prior state.
        """
        # Case A: If previous attempt actually succeeded, STOP resubmission immediately!
        if prior_check.already_succeeded:
            return RecoveryStrategySelection(
                strategy_name="ADOPT_PREVIOUS_VERIFIED_STATE",
                rationale="Interim T2 probe confirmed that prior attempt already committed. Resubmission prevented (Idempotency safe).",
                is_terminal=True
            )

        # Case B: If failure is permanently unrecoverable, HALT honestly
        if not classification.is_recoverable:
            return RecoveryStrategySelection(
                strategy_name="HALT_UNRECOVERABLE",
                rationale=f"Failure classified as {classification.mistake_type.value} ({classification.category.value}). Input or permission is unrecoverable without external human correction.",
                is_terminal=True
            )

        # Case C: Tailored strategies for recoverable faults
        m_type = classification.mistake_type
        if m_type in [MistakeType.LAYOUT_SHIFT, MistakeType.WRONG_SELECTOR]:
            return RecoveryStrategySelection(
                strategy_name="FALLBACK_SEMANTIC_SELECTOR",
                rationale="Invalidating cached CSS selector and switching to semantic button[type='submit'] locator."
            )
        elif m_type == MistakeType.SESSION_EXPIRATION:
            return RecoveryStrategySelection(
                strategy_name="REAUTHENTICATE_AND_REBUILD_FORM",
                rationale="Session token expired; executing re-authentication handshake and re-hydrating form parameters."
            )
        elif m_type == MistakeType.SILENT_FAILURE:
            return RecoveryStrategySelection(
                strategy_name="FRESH_NAVIGATE_AND_RESUBMIT",
                rationale="Backend transaction was silently dropped; performing fresh navigation and resubmitting payload."
            )
        elif m_type == MistakeType.WORKER_CRASH:
            return RecoveryStrategySelection(
                strategy_name="REBOOT_PROCESS_AND_CHECK_PRIOR_STATE",
                rationale="Rebooting agent worker process and validating persistent state before dispatching."
            )
        elif m_type in [MistakeType.TIMEOUT, MistakeType.HTTP_500, MistakeType.SERVICE_UNAVAILABLE, MistakeType.FILE_LOCKED]:
            return RecoveryStrategySelection(
                strategy_name="EXPONENTIAL_BACKOFF_RETRY",
                rationale="Transient network/server contention; applying exponential backoff delay before re-attempting."
            )

        return RecoveryStrategySelection(
            strategy_name="EXPONENTIAL_BACKOFF_RETRY",
            rationale="Applying bounded retry with transient delay."
        )

    @classmethod
    def record_attempt_in_db(
        cls,
        task: Task,
        session: Session,
        step: StateAwareRecoveryStep
    ) -> int:
        """
        Increments the recovery attempt counter and commits the recovery event to PostgreSQL.
        Raises RuntimeError if attempting to exceed MAX_TASK_BUDGET.
        """
        current_attempts = task.recovery_attempts or 0
        if current_attempts >= cls.MAX_TASK_BUDGET:
            raise RuntimeError(
                f"Inviolable recovery budget exceeded: Task {task.task_id} reached "
                f"{current_attempts} attempts. No fourth recovery attempt permitted."
            )

        task.recovery_attempts = current_attempts + 1
        task.current_state = TaskState.RECOVERING

        session.add(TaskEvent(
            task_id=task.task_id,
            event_type=f"RECOVERY_ATTEMPT_{task.recovery_attempts}",
            from_state=TaskState.NOT_VERIFIED.value,
            to_state=TaskState.RECOVERING.value,
            payload={
                "attempt_number": task.recovery_attempts,
                "budget_remaining": cls.MAX_TASK_BUDGET - task.recovery_attempts,
                "classification": step.classification.model_dump(mode="json"),
                "prior_check": step.prior_state_check.model_dump(mode="json"),
                "strategy": step.strategy.model_dump(mode="json"),
            }
        ))
        session.commit()
        return task.recovery_attempts
