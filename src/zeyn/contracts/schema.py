"""
Goal Contract, Success Condition, Risk Policy, and Evidence Requirement Pydantic v2 schemas for ZEYN_AI.
Defines formal invariants and execution boundaries before execution begins.
"""

from enum import Enum
from typing import Any, Dict, List, Optional, Set
import uuid
from pydantic import BaseModel, Field
from src.zeyn.core.models import TrustLevel


class RiskTier(str, Enum):
    LOW = "LOW"          # Read, browse, summarize
    MEDIUM = "MEDIUM"    # Draft, fill form fields
    HIGH = "HIGH"        # Submit, financial, sensitive mutation (Requires human authorization)


class VerificationStrategy(str, Enum):
    INDEPENDENT_READ_BACK = "INDEPENDENT_READ_BACK"      # T2 read path (v0.1 benchmark standard)
    MULTI_CHANNEL_CONSISTENCY = "MULTI_CHANNEL_CONSISTENCY" # T3 multi-signal (optional future tier)


class SuccessCondition(BaseModel):
    condition_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    description: str
    verification_strategy: VerificationStrategy = VerificationStrategy.INDEPENDENT_READ_BACK
    required_trust_level: TrustLevel = Field(default=TrustLevel.T2)
    target_path: str = Field(description="e.g. /portal/status-lookup?reference={reference}")
    expected_status_code: int = 200
    expected_field: Optional[str] = None
    expected_value: Optional[str] = None


class EvidenceRequirement(BaseModel):
    requirement_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_type: str = "INDEPENDENT_READ_PATH"
    min_trust_level: TrustLevel = TrustLevel.T2
    target_field: str
    expected_status: str


class RiskPolicy(BaseModel):
    max_allowed_risk: RiskTier = RiskTier.HIGH
    require_human_authorization_for_high_risk: bool = True
    authorized_actions: Set[str] = Field(default_factory=set)


class ExecutionConstraints(BaseModel):
    timeout_seconds: int = 60
    max_steps: int = 15
    max_recovery_attempts: int = 3  # Locked recovery budget for System C
    allowed_domains: List[str] = Field(default_factory=lambda: ["127.0.0.1", "localhost"])


class GoalContract(BaseModel):
    goal_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    raw_goal: str
    target_url: str = Field(default="http://127.0.0.1:8000/portal/vendor-registration", description="Initial URL to start execution")
    risk_tier: RiskTier = RiskTier.MEDIUM
    risk_policy: RiskPolicy = Field(default_factory=RiskPolicy)
    constraints: ExecutionConstraints = Field(default_factory=ExecutionConstraints)
    permissions: List[str] = Field(default_factory=lambda: ["portal:read", "portal:write"])
    allowed_tools: List[str] = Field(default_factory=lambda: ["OPEN_PAGE", "READ_DOM", "TYPE", "CLICK", "STATUS_LOOKUP"])
    forbidden_actions: List[str] = Field(default_factory=list)
    success_conditions: List[SuccessCondition] = Field(default_factory=list)
    evidence_requirements: List[EvidenceRequirement] = Field(default_factory=list)
    workflow: Optional[str] = None
    parameters: Dict[str, Any] = Field(default_factory=dict)

    def validate_contract(self) -> bool:
        """
        Inviolable Rules:
        1. T0 (LLM assumption) and T1 (same-page confirmation) can NEVER verify an outcome.
        2. Every success condition must require at least T2 or T3.
        3. Recovery budget must not exceed 3 attempts in v0.1.
        """
        for cond in self.success_conditions:
            if cond.required_trust_level in [TrustLevel.T0, TrustLevel.T1]:
                raise ValueError(
                    f"SuccessCondition {cond.condition_id} specifies invalid trust level "
                    f"{cond.required_trust_level}. Level T0 and T1 cannot produce VERIFIED."
                )

        for ev in self.evidence_requirements:
            if ev.min_trust_level in [TrustLevel.T0, TrustLevel.T1]:
                raise ValueError(
                    f"EvidenceRequirement {ev.requirement_id} requires minimum T2 or T3 trust."
                )

        if self.constraints.max_recovery_attempts > 3:
            raise ValueError("Max recovery attempts cannot exceed locked budget of 3.")

        return True


class ExecutionProfilingTelemetry(BaseModel):
    total_duration_ms: float = 0.0
    planning_model_ms: float = 0.0
    browser_startup_ms: float = 0.0
    navigation_ms: float = 0.0
    action_ms: float = 0.0
    observation_ms: float = 0.0
    t2_verification_ms: float = 0.0
    recovery_ms: float = 0.0
    cleanup_ms: float = 0.0

