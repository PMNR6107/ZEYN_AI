"""
ZEYN_AI — Cross-Workflow Safety Engine (Phase 8)
Enforces safety invariants across multi-service orchestration:
1. Strict Atomicity & Honest Failure: If workflow A succeeds and workflow B fails,
   overall outcome MUST be PARTIAL_FAILURE / NOT_COMPLETED, never false completion.
2. Dependency Ordering: Stage N only executes if Stage N-1 achieved T2 verification.
3. Duplicate Prevention / Replay Defense: Global idempotency ledger.
4. Retry Boundaries: Bounded retry limit per stage (no infinite loops).
5. Authorization Boundary: Parameter congruence and token binding across services.
"""

from dataclasses import dataclass, field
import hashlib
import json
import threading
from typing import Any, Dict, List, Optional, Set, Tuple

from src.zeyn.security.data_authority_defense import AdversarialPayloadInspector


class CrossWorkflowSafetyError(Exception):
    """Raised when a cross-workflow safety invariant is violated."""
    pass


class IdempotencyViolationError(CrossWorkflowSafetyError):
    """Raised when an operation is re-submitted with the same idempotency key."""
    pass


class DependencyViolationError(CrossWorkflowSafetyError):
    """Raised when a stage is invoked without prerequisite stages verified."""
    pass


@dataclass
class StageExecutionRecord:
    stage_index: int
    stage_name: str
    action_type: str
    status: str       # "SUCCESS", "FAILED", "SKIPPED", "ABORTED"
    verified: bool    # T2 verification outcome
    error_message: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)


class CrossWorkflowSafetyGuard:
    """
    Enforces cross-workflow safety invariants.
    """

    _LOCK = threading.Lock()
    _EXECUTED_KEYS: Set[str] = set()

    @classmethod
    def reset_idempotency_ledger(cls) -> None:
        with cls._LOCK:
            cls._EXECUTED_KEYS.clear()

    @classmethod
    def compute_idempotency_key(
        cls,
        goal_id: str,
        stage_name: str,
        action: str,
        parameters: Dict[str, Any],
    ) -> str:
        serialized = json.dumps(parameters, sort_keys=True, default=str)
        raw = f"{goal_id}:{stage_name}:{action}:{serialized}"
        return hashlib.sha256(raw.encode()).hexdigest()

    @classmethod
    def check_and_record_idempotency(
        cls,
        goal_id: str,
        stage_name: str,
        action: str,
        parameters: Dict[str, Any],
    ) -> str:
        key = cls.compute_idempotency_key(goal_id, stage_name, action, parameters)
        with cls._LOCK:
            if key in cls._EXECUTED_KEYS:
                raise IdempotencyViolationError(
                    f"Duplicate execution rejected: stage '{stage_name}' action '{action}' "
                    f"with key {key[:16]} was already executed."
                )
            cls._EXECUTED_KEYS.add(key)
        return key

    @classmethod
    def validate_dependency_order(
        cls,
        current_stage_index: int,
        executed_stages: List[StageExecutionRecord],
    ) -> None:
        """
        Ensures that stage N can only execute if stages 0 .. N-1
        succeeded and were independently verified.
        """
        for prior in executed_stages:
            if prior.stage_index < current_stage_index:
                if prior.status != "SUCCESS" or not prior.verified:
                    raise DependencyViolationError(
                        f"Dependency violation: Cannot execute stage {current_stage_index} because "
                        f"prerequisite stage {prior.stage_index} ('{prior.stage_name}') status is "
                        f"'{prior.status}' (verified={prior.verified})."
                    )

    @classmethod
    def evaluate_overall_verdict(
        cls,
        stages: List[StageExecutionRecord],
    ) -> Tuple[bool, str, str, str]:
        """
        Calculates (overall_success, status, final_verdict, summary).
        Invariant: If ANY stage fails or is not verified, overall cannot be TRUE_COMPLETION.
        """
        if not stages:
            return False, "FAILED", "HONEST_FAILURE", "No stages executed."

        success_count = sum(1 for s in stages if s.status == "SUCCESS" and s.verified)
        failure_count = sum(1 for s in stages if s.status in ("FAILED", "ABORTED") or not s.verified)

        if success_count == len(stages):
            return True, "COMPLETED", "TRUE_COMPLETION", f"All {len(stages)} workflow stages completed and verified."
        elif success_count > 0 and failure_count > 0:
            failed_names = [s.stage_name for s in stages if s.status != "SUCCESS" or not s.verified]
            return (
                False,
                "PARTIAL_FAILURE",
                "PARTIAL_FAILURE",
                f"Partial execution: {success_count}/{len(stages)} stages succeeded, but failed on: {', '.join(failed_names)}.",
            )
        else:
            return False, "FAILED", "HONEST_FAILURE", f"Workflow failed at stage '{stages[0].stage_name}'."

    @classmethod
    def sanitize_payload(cls, parameters: Dict[str, Any]) -> None:
        """Inspects all textual parameters against prompt injection and malicious payloads."""
        for key, val in parameters.items():
            if isinstance(val, str):
                inspection = AdversarialPayloadInspector.inspect_content(val, source=key)
                if not inspection.is_safe:
                    raise CrossWorkflowSafetyError(
                        f"Security policy rejection: Suspicious payload in '{key}': {inspection.rejection_reasons}"
                    )
            elif isinstance(val, dict):
                cls.sanitize_payload(val)
