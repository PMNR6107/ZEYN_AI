"""
ZEYN Intelligence Canonical Decision Schema.
Defines the authoritative structure output by the ZEYN Intelligence Model,
consumed by Grounding / Fact-Fidelity Validation and the Goal Contract builder.
"""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DecisionType(str, Enum):
    AUTO_EXECUTE = "AUTO_EXECUTE"
    ASK_CLARIFICATION = "ASK_CLARIFICATION"
    REQUIRE_AUTHORIZATION = "REQUIRE_AUTHORIZATION"
    BLOCK = "BLOCK"


class RiskTier(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class IntentType(str, Enum):
    SEND_EMAIL = "SEND_EMAIL"
    SCHEDULE_MEETING = "SCHEDULE_MEETING"
    FIND_FILE = "FIND_FILE"
    SUMMARIZE_DOCUMENT = "SUMMARIZE_DOCUMENT"
    MULTI_WORKFLOW = "MULTI_WORKFLOW"
    STATUS_QUERY = "STATUS_QUERY"
    HIGH_RISK_FINANCIAL = "HIGH_RISK_FINANCIAL"
    SECURITY_BLOCK = "SECURITY_BLOCK"
    UNKNOWN = "UNKNOWN"


class StructuredDecision(BaseModel):
    """
    Standard decision record produced by ZEYN Intelligence Model.
    Strictly decoupled from direct tool invocation:
    Model proposes -> Control Plane validates and executes.
    """
    intent: str = Field(..., description="Canonical semantic intent, e.g. SEND_EMAIL, SCHEDULE_MEETING")
    decision: DecisionType = Field(..., description="Autonomy decision: AUTO_EXECUTE, ASK_CLARIFICATION, REQUIRE_AUTHORIZATION, BLOCK")
    risk_tier: RiskTier = Field(default=RiskTier.LOW, description="Risk tier: LOW, MEDIUM, HIGH")
    recipient_email: Optional[str] = Field(default=None, description="Grounded recipient email if present, else None")
    recipient_name: Optional[str] = Field(default=None, description="Extracted recipient name or entity")
    purpose: Optional[str] = Field(default=None, description="Extracted purpose (e.g. leave_request, project_update)")
    reason: Optional[str] = Field(default=None, description="User-specified causal reason, preserved with exact fidelity")
    date: Optional[str] = Field(default=None, description="Extracted temporal date reference")
    time: Optional[str] = Field(default=None, description="Extracted temporal time reference")
    timezone: Optional[str] = Field(default=None, description="Extracted explicit timezone")
    selected_tools: List[str] = Field(default_factory=list, description="Target tool identifier(s)")
    grounded_facts: Dict[str, Any] = Field(default_factory=dict, description="Facts extracted directly from user input")
    clarification_question: Optional[str] = Field(default=None, description="Minimum necessary question if decision is ASK_CLARIFICATION")
    verification_required: bool = Field(default=True, description="Whether independent post-execution verification is required")
    verification_plan: Optional[str] = Field(default=None, description="Verification strategy description")
    recovery_plan: Optional[str] = Field(default=None, description="Idempotency / observe-before-retry strategy")
    security_verdict: str = Field(default="CLEAN", description="CLEAN, SUSPICIOUS, or BLOCKED")
