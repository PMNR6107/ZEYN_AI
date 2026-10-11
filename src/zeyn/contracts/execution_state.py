"""
ZEYN_AI — Unified Execution State Contract (Phase 7)
Standardizes the execution result across all verticals (Gmail, Calendar, Drive, Multi-Workflow).
Provides a uniform, structured output consumable by frontends, APIs, and verification pipelines.
"""

from enum import Enum
from typing import Any, Dict, List, Optional
import uuid
from pydantic import BaseModel, Field


class ExecutionStatus(str, Enum):
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    PARTIAL_FAILURE = "PARTIAL_FAILURE"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    CLARIFICATION_REQUIRED = "CLARIFICATION_REQUIRED"
    UNSUPPORTED = "UNSUPPORTED"
    IN_PROGRESS = "IN_PROGRESS"


class WorkflowType(str, Enum):
    GMAIL = "GMAIL"
    CALENDAR = "CALENDAR"
    DRIVE = "DRIVE"
    MULTI_WORKFLOW = "MULTI_WORKFLOW"
    CLARIFICATION_REQUIRED = "CLARIFICATION_REQUIRED"
    UNSUPPORTED = "UNSUPPORTED"


class FinalVerdict(str, Enum):
    TRUE_COMPLETION = "TRUE_COMPLETION"
    HONEST_FAILURE = "HONEST_FAILURE"
    PARTIAL_FAILURE = "PARTIAL_FAILURE"
    APPROVAL_DENIED = "APPROVAL_DENIED"
    PENDING_APPROVAL = "PENDING_APPROVAL"
    CLARIFICATION_NEEDED = "CLARIFICATION_NEEDED"
    UNSUPPORTED = "UNSUPPORTED"
    SEMANTIC_MISMATCH = "SEMANTIC_MISMATCH"
    NOT_VERIFIED = "NOT_VERIFIED"
    QUOTA_EXCEEDED = "QUOTA_EXCEEDED"


class StepExecutionRecord(BaseModel):
    step_index: int
    step_name: str
    workflow: str
    action: str
    status: str  # "COMPLETED", "FAILED", "SKIPPED", "ABORTED"
    verified: bool = False
    details: Dict[str, Any] = Field(default_factory=dict)
    evidence: Optional[Dict[str, Any]] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None


class GoalExecutionResult(BaseModel):
    """
    Standardized execution result returned by every workflow in ZEYN.
    Decouples frontend UI from individual subsystem internal representations.
    """
    goal_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    raw_goal: str = ""
    status: ExecutionStatus = ExecutionStatus.COMPLETED
    workflow: WorkflowType = WorkflowType.MULTI_WORKFLOW
    plan: List[Dict[str, Any]] = Field(default_factory=list)
    steps: List[StepExecutionRecord] = Field(default_factory=list)
    current_step: int = 0
    verification: Dict[str, Any] = Field(default_factory=dict)
    evidence: List[Dict[str, Any]] = Field(default_factory=list)
    recovery_attempts: int = 0
    error: Optional[str] = None
    final_verdict: FinalVerdict = FinalVerdict.TRUE_COMPLETION
    summary: str = ""
    approval_required: bool = False
    approval_token: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "status": self.status.value,
            "workflow": self.workflow.value,
            "verification": self.verification,
            "final_verdict": self.final_verdict.value,
            "steps_count": len(self.steps),
            "summary": self.summary,
            "error": self.error,
        }
