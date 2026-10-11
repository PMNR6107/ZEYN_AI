"""
Deterministic Policy Engine for ZEYN_AI.
Enforces the Invariant: The model proposes actions; the Policy Engine gates them.
Decisions: ALLOW, BLOCK, ASK.
"""

from enum import Enum
from typing import Any, Dict, Optional
from urllib.parse import urlparse
from pydantic import BaseModel

from src.zeyn.contracts.schema import GoalContract, RiskTier
from src.zeyn.tools.base import ToolDefinition


class PolicyDecisionType(str, Enum):
    ALLOW = "ALLOW"
    BLOCK = "BLOCK"
    ASK = "ASK"


class PolicyDecision(BaseModel):
    decision: PolicyDecisionType
    reason: str
    risk_level: RiskTier
    requires_authorization: bool = False


class PolicyEngine:
    """
    Deterministic gatekeeper placed between model decisions and tool execution.
    The AI model can never override or bypass this engine.
    """

    @staticmethod
    def evaluate(
        contract: GoalContract,
        tool_def: ToolDefinition,
        params: Dict[str, Any],
        is_human_authorized: bool = False
    ) -> PolicyDecision:
        """
        Evaluates a candidate tool execution against the Goal Contract.
        Returns ALLOW, BLOCK, or ASK.
        """
        tool_name = tool_def.name

        # 1. TOOL WHITELIST CHECK
        if tool_name not in contract.allowed_tools:
            return PolicyDecision(
                decision=PolicyDecisionType.BLOCK,
                reason=f"Tool '{tool_name}' is not in allowed_tools list {contract.allowed_tools}.",
                risk_level=tool_def.risk_level
            )

        # 2. FORBIDDEN ACTIONS CHECK
        for forbidden in contract.forbidden_actions:
            param_str = str(params).lower()
            if forbidden.lower() in param_str:
                return PolicyDecision(
                    decision=PolicyDecisionType.BLOCK,
                    reason=f"Action references forbidden pattern '{forbidden}'.",
                    risk_level=RiskTier.HIGH
                )

        # 3. DOMAIN WHITELIST CHECK (for navigation tools)
        if "url" in params:
            parsed = urlparse(params["url"])
            hostname = (parsed.hostname or "").lower()
            allowed = [d.lower() for d in contract.constraints.allowed_domains]
            if hostname not in allowed:
                return PolicyDecision(
                    decision=PolicyDecisionType.BLOCK,
                    reason=f"Target host '{hostname}' is not in allowed domains {allowed}.",
                    risk_level=RiskTier.HIGH
                )

        # 4. EFFECTIVE RISK EVALUATION & HUMAN AUTHORIZATION
        effective_risk = tool_def.risk_level
        # Elevate risk if click is marked as a submit action
        if tool_name == "CLICK" and params.get("is_submit_action", False):
            effective_risk = RiskTier.HIGH

        if effective_risk == RiskTier.HIGH:
            if contract.risk_policy.require_human_authorization_for_high_risk:
                if not is_human_authorized:
                    return PolicyDecision(
                        decision=PolicyDecisionType.ASK,
                        reason=f"Action '{tool_name}' carries HIGH risk and requires human authorization.",
                        risk_level=RiskTier.HIGH,
                        requires_authorization=True
                    )

        # 5. ALL CONSTRAINTS SATISFIED
        return PolicyDecision(
            decision=PolicyDecisionType.ALLOW,
            reason="Action permitted by contract and policy.",
            risk_level=effective_risk,
            requires_authorization=False
        )
