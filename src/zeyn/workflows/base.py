"""
ZEYN_AI V0.2 Base Workflow Executor
Defines the abstract interface for all workflow modalities.
Enforces the fundamental architectural invariant:
  ACTION SIGNAL != OUTCOME STATE
Every workflow provides an independent T2 verification oracle and an interim prior state probe.
"""

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.zeyn.contracts.schema import GoalContract
from src.zeyn.core.models import Observation, Task, TrustLevel
from src.zeyn.taxonomy.composition import FaultStepPlan
from src.zeyn.taxonomy.failure_types import FailureCategory, MistakeType


class WorkflowActionResult(BaseModel):
    success: bool
    status_code: Optional[int] = 200
    client_signal: str = ""                # What the untrusted client/UI reported (e.g. "Green Toast")
    error_message: Optional[str] = None
    extracted_data: Dict[str, Any] = Field(default_factory=dict)
    execution_time_ms: float = 0.0
    action_type: str = "MUTATION"
    attempt_index: int = 0
    fault_experienced: Optional[MistakeType] = None
    fault_category: Optional[FailureCategory] = None


class PriorStateProbeResult(BaseModel):
    already_succeeded: bool = False
    authoritative_source: str = ""
    persisted_record: Optional[Dict[str, Any]] = None
    probe_details: str = ""


class BaseWorkflowExecutor(ABC):
    """
    Abstract base class for all enterprise workflows in ZEYN_AI V0.2.
    """

    def __init__(self, workflow_name: str, workflow_type: str):
        self.workflow_name = workflow_name
        self.workflow_type = workflow_type

    @abstractmethod
    def compile_contract(self, params: Dict[str, Any]) -> GoalContract:
        """Compiles user parameters into a formal GoalContract with T2 verification rules."""
        pass

    @abstractmethod
    def execute_action(
        self,
        attempt_index: int,
        contract: GoalContract,
        fault_step: Optional[FaultStepPlan] = None
    ) -> WorkflowActionResult:
        """Dispatches the workflow action, applying fault injection if specified."""
        pass

    @abstractmethod
    def probe_prior_state(self, contract: GoalContract) -> PriorStateProbeResult:
        """
        State-Aware Check: Queries out-of-band persistent storage before retrying
        to verify if a previous attempt actually committed (idempotency guard).
        """
        pass

    @abstractmethod
    def execute_t2_verification(self, contract: GoalContract, task: Task) -> Observation:
        """
        Authoritative T2 Independent Oracle: Reads back the real persistent state
        (database row, mailbox audit log, filesystem SHA-256, CalDAV store)
        and constructs an Observation with TrustLevel.T2.
        """
        pass

    @abstractmethod
    def execute_recovery_action(
        self,
        strategy: str,
        contract: GoalContract,
        attempt_index: int,
        fault_step: Optional[FaultStepPlan] = None
    ) -> WorkflowActionResult:
        """Executes a tailored recovery action based on diagnosis."""
        pass
