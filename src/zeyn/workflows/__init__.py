"""
ZEYN_AI Multi-Workflow Execution Layer (V0.2)
Unified architecture across Web Forms, Email, File, and Calendar workflows.
Every workflow shares:
  - Declarative GoalContract
  - Level T2 Independent Verification Oracle
  - State-aware recovery with prior state probe
  - Action Result != Task Success separation
"""

from src.zeyn.workflows.base import (
    BaseWorkflowExecutor,
    WorkflowActionResult,
    PriorStateProbeResult,
)
from src.zeyn.workflows.web_form import WebFormWorkflowExecutor
from src.zeyn.workflows.email import EmailWorkflowExecutor
from src.zeyn.workflows.file import FileWorkflowExecutor
from src.zeyn.workflows.calendar import CalendarWorkflowExecutor

WORKFLOW_REGISTRY = {
    "WEB_FORM": WebFormWorkflowExecutor,
    "EMAIL": EmailWorkflowExecutor,
    "FILE": FileWorkflowExecutor,
    "CALENDAR": CalendarWorkflowExecutor,
}

__all__ = [
    "BaseWorkflowExecutor",
    "WorkflowActionResult",
    "PriorStateProbeResult",
    "WebFormWorkflowExecutor",
    "EmailWorkflowExecutor",
    "FileWorkflowExecutor",
    "CalendarWorkflowExecutor",
    "WORKFLOW_REGISTRY",
]
