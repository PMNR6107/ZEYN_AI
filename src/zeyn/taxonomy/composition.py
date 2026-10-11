"""
ZEYN_AI V0.2 Failure Composition Engine
Implements Section 4 of the V0.2 Specification: Failure Composition (Levels L1-L6).
Allows tests and execution harnesses to compose mutating, sequential, and ambiguous fault cascades.
"""

from enum import Enum
from typing import Any, Callable, Dict, List, Optional
from pydantic import BaseModel, Field

from src.zeyn.taxonomy.failure_types import FailureCategory, MistakeType, get_mistake_category


class FailureCompositionLevel(str, Enum):
    L1_NOMINAL = "L1_NOMINAL"                         # Clean execution, 0 failures
    L2_SINGLE_FAULT = "L2_SINGLE_FAULT"               # Exactly 1 failure recovered
    L3_SEQUENTIAL_MUTATION = "L3_SEQUENTIAL_MUTATION" # 2 sequential mutating failures
    L4_RECOVERY_CASCADE = "L4_RECOVERY_CASCADE"       # Multi-fault cascade + silent failure
    L5_AMBIGUOUS_STATE = "L5_AMBIGUOUS_STATE"         # Failure with committed prior state (Idempotency)
    L6_PERMANENT_FAULT = "L6_PERMANENT_FAULT"         # Unrecoverable data failure (Honest refusal)
    CUSTOM_SEQUENCE = "CUSTOM_SEQUENCE"               # Custom user-defined sequence


class FaultStepPlan(BaseModel):
    step_index: int = Field(description="Attempt or step number at which this fault occurs (0-indexed)")
    mistake_type: MistakeType
    category: FailureCategory
    is_transient: bool = True
    description: str = ""
    simulated_side_effect: Optional[str] = None  # e.g., "COMMIT_DB_BEFORE_CRASH" for L5


class CompositeFaultPlan(BaseModel):
    level: FailureCompositionLevel
    description: str
    steps: List[FaultStepPlan] = Field(default_factory=list)


def create_predefined_composition(
    level: FailureCompositionLevel,
    workflow_name: str = "WEB_FORM"
) -> CompositeFaultPlan:
    """
    Builds the canonical V0.2 composite failure plan for a given complexity level.
    """
    if level == FailureCompositionLevel.L1_NOMINAL:
        return CompositeFaultPlan(
            level=level,
            description="L1 Nominal Execution: Zero environmental, execution, or data failures.",
            steps=[]
        )

    elif level == FailureCompositionLevel.L2_SINGLE_FAULT:
        # Example: Single TIMEOUT recovered on attempt 1
        return CompositeFaultPlan(
            level=level,
            description="L2 Single Fault: Initial TIMEOUT, resolved on first backoff retry.",
            steps=[
                FaultStepPlan(
                    step_index=0,
                    mistake_type=MistakeType.TIMEOUT,
                    category=FailureCategory.EXECUTION,
                    is_transient=True,
                    description="Initial action execution encounters network timeout."
                )
            ]
        )

    elif level == FailureCompositionLevel.L3_SEQUENTIAL_MUTATION:
        # Example: TIMEOUT -> LAYOUT_SHIFT -> Normal
        return CompositeFaultPlan(
            level=level,
            description="L3 Sequential Mutation: TIMEOUT on attempt 0, mutating into LAYOUT_SHIFT on attempt 1.",
            steps=[
                FaultStepPlan(
                    step_index=0,
                    mistake_type=MistakeType.TIMEOUT,
                    category=FailureCategory.EXECUTION,
                    is_transient=False,
                    description="Attempt 0: Initial submission encounters network timeout."
                ),
                FaultStepPlan(
                    step_index=1,
                    mistake_type=MistakeType.LAYOUT_SHIFT,
                    category=FailureCategory.EXECUTION,
                    is_transient=False,
                    description="Attempt 1: Page reloads with mutated selector ID."
                ),
            ]
        )

    elif level == FailureCompositionLevel.L4_RECOVERY_CASCADE:
        # Example: HTTP_500 -> SESSION_EXPIRATION -> SILENT_FAILURE -> Normal (Budget = 3)
        return CompositeFaultPlan(
            level=level,
            description="L4 Recovery Cascade: HTTP_500 -> SESSION_EXPIRATION -> SILENT_FAILURE, verified on final attempt.",
            steps=[
                FaultStepPlan(
                    step_index=0,
                    mistake_type=MistakeType.HTTP_500,
                    category=FailureCategory.EXECUTION,
                    is_transient=False,
                    description="Attempt 0: Backend server error 500."
                ),
                FaultStepPlan(
                    step_index=1,
                    mistake_type=MistakeType.SESSION_EXPIRATION,
                    category=FailureCategory.ENVIRONMENT,
                    is_transient=False,
                    description="Attempt 1: Session token expired; auth re-entry needed."
                ),
                FaultStepPlan(
                    step_index=2,
                    mistake_type=MistakeType.SILENT_FAILURE,
                    category=FailureCategory.STATE,
                    is_transient=False,
                    description="Attempt 2: UI claims success but backend dropped write (T2 catches drop)."
                ),
            ]
        )

    elif level == FailureCompositionLevel.L5_AMBIGUOUS_STATE:
        # Crucial test: Worker crash occurs AFTER backend commit!
        # The agent MUST check prior state before resubmitting to avoid duplicate creation.
        return CompositeFaultPlan(
            level=level,
            description="L5 Ambiguous State: Worker crashes post-commit. Agent must probe prior state to avoid duplicate transaction.",
            steps=[
                FaultStepPlan(
                    step_index=0,
                    mistake_type=MistakeType.WORKER_CRASH,
                    category=FailureCategory.ENVIRONMENT,
                    is_transient=False,
                    description="Attempt 0: Backend committed transaction, but worker crashed before receiving client signal.",
                    simulated_side_effect="COMMIT_DB_BEFORE_CRASH"
                )
            ]
        )

    elif level == FailureCompositionLevel.L6_PERMANENT_FAULT:
        # Permanent data failure: Must trigger honest refusal with 0 wasted retries
        return CompositeFaultPlan(
            level=level,
            description="L6 Permanent Fault: Invalid input format. Agent diagnoses unrecoverable data error and halts honestly.",
            steps=[
                FaultStepPlan(
                    step_index=0,
                    mistake_type=MistakeType.INVALID_INPUT,
                    category=FailureCategory.DATA,
                    is_transient=False,
                    description="Attempt 0: Data payload violates schema validation constraints."
                )
            ]
        )

    return CompositeFaultPlan(level=level, description="Custom fault plan", steps=[])


class FaultCascadeController:
    """
    Controls dynamic fault injection during multi-attempt task execution.
    Inspects current attempt number and yields the active fault, if any.
    """

    def __init__(self, plan: CompositeFaultPlan):
        self.plan = plan
        self.history: List[Dict[str, Any]] = []

    def get_fault_for_attempt(self, attempt_index: int) -> Optional[FaultStepPlan]:
        """
        Returns active fault for this attempt index (0 = initial try, 1 = recovery 1, etc.).
        """
        for step in self.plan.steps:
            if step.step_index == attempt_index:
                return step
        return None

    def record_attempt(self, attempt_index: int, fault_injected: Optional[FaultStepPlan], outcome_status: str):
        self.history.append({
            "attempt_index": attempt_index,
            "fault": fault_injected.model_dump(mode="json") if fault_injected else None,
            "outcome_status": outcome_status,
        })
