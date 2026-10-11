"""
Recovery Manager for ZEYN_AI
Enforces bounded diagnosis and recovery rules for System C.
Invariants:
1. Hard recovery ceiling: recovery_attempts <= 3 (from GoalContract constraints).
2. Absolutely no 4th recovery attempt is ever permitted.
3. Every recovery attempt transitions task through RECOVERING state and logs to PostgreSQL.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.zeyn.contracts.schema import GoalContract
from src.zeyn.core.models import Observation, Task, TaskEvent, TaskState


class DiagnosisResult(BaseModel):
    failure_type: str
    is_recoverable: bool
    recommended_strategy: str
    reasoning: str


class RecoveryManager:
    """
    State machine managing bounded diagnosis and recovery attempts.
    Guarantees strict termination when the budget of 3 is reached.
    """

    MAX_BUDGET_CEILING = 3

    @classmethod
    def can_recover(cls, task: Task, contract: GoalContract) -> bool:
        """
        Determines whether another recovery attempt is legally permitted.
        Budget is bounded by min(contract.constraints.max_recovery_attempts, 3).
        """
        allowed_budget = min(contract.constraints.max_recovery_attempts, cls.MAX_BUDGET_CEILING)
        return (task.recovery_attempts or 0) < allowed_budget

    @classmethod
    def diagnose(
        cls,
        unverified_reason: str,
        history: List[Dict[str, Any]],
        last_observation: Optional[Observation] = None
    ) -> DiagnosisResult:
        """
        Diagnoses failure signal to recommend bounded recovery strategy.
        """
        # 1. Check for unrecoverable validation error (client/backend rejected invalid data format)
        for h in reversed(history):
            err_str = str(h.get("error") or "").lower()
            out_str = str(h.get("output") or "").lower()
            dom_str = str(h.get("dom_observation") or "").lower()
            if (
                "422" in err_str or "422" in out_str or "422" in dom_str
                or "invalid tax id" in err_str or "invalid tax id" in out_str or "invalid tax id" in dom_str
                or "validation error" in err_str or "validation error" in out_str or "validation error" in dom_str
                or "failed regex constraint" in err_str or "failed regex constraint" in out_str
            ):
                return DiagnosisResult(
                    failure_type="CLIENT_VALIDATION_ERROR",
                    is_recoverable=False,
                    recommended_strategy="HALT_UNRECOVERABLE",
                    reasoning="Form submission rejected due to permanent data validation error (HTTP 422 / regex constraint). Input data is unrecoverable without external correction."
                )

        if last_observation and last_observation.status_code == 422:
            return DiagnosisResult(
                failure_type="CLIENT_VALIDATION_ERROR",
                is_recoverable=False,
                recommended_strategy="HALT_UNRECOVERABLE",
                reasoning="Backend rejected input with HTTP 422 Unprocessable Entity. Cannot recover without modified input."
            )

        # 2. Check for tool execution history errors (navigation timeout vs selector mutation)
        for h in reversed(history):
            tool_name = str(h.get("tool") or "").upper()
            err = str(h.get("error") or "").lower()
            
            # Check for navigation / server timeout
            if "timeout" in err and (tool_name == "OPEN_PAGE" or "navigation" in err or "page.goto" in err or "net::" in err):
                return DiagnosisResult(
                    failure_type="NETWORK_OR_SERVER_TIMEOUT",
                    is_recoverable=True,
                    recommended_strategy="EXPONENTIAL_BACKOFF_RETRY",
                    reasoning="Page navigation or server communication timed out. Attempting retry with reload."
                )

            # Check for selector mutation / layout shift
            if "waiting for locator" in err or "waiting for selector" in err:
                return DiagnosisResult(
                    failure_type="LAYOUT_SHIFT_SELECTOR_MUTATION",
                    is_recoverable=True,
                    recommended_strategy="SEMANTIC_FALLBACK_SELECTOR",
                    reasoning="Target element could not be found with ID selector due to layout shift. Attempting fallback to semantic button[type='submit'] selector."
                )

        # 3. Check for database persistence drops
        if "NOT_FOUND" in unverified_reason or "404" in unverified_reason:
            return DiagnosisResult(
                failure_type="PERSISTENCE_TRANSACTION_DROP",
                is_recoverable=True,
                recommended_strategy="FRESH_NAVIGATE_AND_RESUBMIT",
                reasoning="Backend failed to persist record despite client signal. Attempting clean reload and re-submission."
            )
        elif "timeout" in unverified_reason.lower():
            return DiagnosisResult(
                failure_type="NETWORK_OR_SERVER_TIMEOUT",
                is_recoverable=True,
                recommended_strategy="EXPONENTIAL_BACKOFF_RETRY",
                reasoning="Server communication timed out. Attempting retry with delay."
            )
        elif "validation" in unverified_reason.lower():
            return DiagnosisResult(
                failure_type="CLIENT_VALIDATION_ERROR",
                is_recoverable=False,
                recommended_strategy="HALT_UNRECOVERABLE",
                reasoning="Form rejected due to data validation error. Cannot recover without human input."
            )
        else:
            return DiagnosisResult(
                failure_type="GENERAL_UNVERIFIED_STATE",
                is_recoverable=True,
                recommended_strategy="RETRY_VERIFICATION_OR_RESUBMIT",
                reasoning=f"State unverified ({unverified_reason}). Initiating bounded recovery re-attempt."
            )

    @classmethod
    def record_recovery_attempt(
        cls,
        task: Task,
        session: Session,
        diagnosis: DiagnosisResult
    ) -> int:
        """
        Increments recovery counter and records state transition in database.
        Raises RuntimeError if attempting to exceed MAX_BUDGET_CEILING.
        """
        current_attempts = task.recovery_attempts or 0
        if current_attempts >= cls.MAX_BUDGET_CEILING:
            raise RuntimeError(
                f"Inviolable recovery budget exceeded: Task {task.task_id} already reached "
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
                "max_budget": cls.MAX_BUDGET_CEILING,
                "diagnosis": diagnosis.model_dump(mode="json")
            }
        ))
        session.commit()
        return task.recovery_attempts
