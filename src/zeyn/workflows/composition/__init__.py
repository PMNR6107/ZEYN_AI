"""
ZEYN_AI — Cross-Vertical Workflow Composition Engine (Phase 5)
Orchestrates secure, multi-step workflows across Google Calendar, Drive, and Gmail.
"""

from src.zeyn.workflows.composition.schema import (
    CompoundWorkflowType,
    CompoundIntent,
    CompoundApprovalToken,
    CompoundStepReport,
    CompoundExecutionReport,
    CompoundVerdict,
)
from src.zeyn.workflows.composition.intent_parser import CompoundIntentParser
from src.zeyn.workflows.composition.review_gate import CompoundReviewGate
from src.zeyn.workflows.composition.control_plane import CompoundControlPlane
from src.zeyn.workflows.composition.composer import MultiWorkflowComposer
from src.zeyn.workflows.composition.safety import CrossWorkflowSafetyGuard

__all__ = [
    "CompoundWorkflowType",
    "CompoundIntent",
    "CompoundApprovalToken",
    "CompoundStepReport",
    "CompoundExecutionReport",
    "CompoundVerdict",
    "CompoundIntentParser",
    "CompoundReviewGate",
    "CompoundControlPlane",
    "MultiWorkflowComposer",
    "CrossWorkflowSafetyGuard",
]
