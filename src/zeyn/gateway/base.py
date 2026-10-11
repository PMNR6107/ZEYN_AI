"""
Base Model Gateway Abstraction for ZEYN_AI / TaskPilot.
Decouples LLM intelligence from the execution lifecycle and enforces the hard LLM budget:
MAX_PLAN_CALLS = 1
MAX_REPLAN_CALLS = 1
MAX_TOTAL_LLM_CALLS = 2
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.zeyn.contracts.schema import GoalContract
from src.zeyn.contracts.action_plan import ActionPlan, PlannedAction, ActionType
from src.zeyn.tools.base import ToolDefinition


class ProposedAction(BaseModel):
    tool_name: str
    parameters: Dict[str, Any] = Field(default_factory=dict)
    reasoning: str = ""
    is_done: bool = False
    completion_status: Optional[str] = None  # "SUCCESS" | "FAILED" | None


class BaseModelGateway(ABC):
    """
    Abstract interface for all model providers.
    Enforces the Plan-and-Execute paradigm and the strict per-trial LLM call budget.
    """

    MAX_PLAN_CALLS: int = 1
    MAX_REPLAN_CALLS: int = 1
    MAX_TOTAL_LLM_CALLS: int = 2

    def __init__(self):
        self.trial_plan_calls: int = 0
        self.trial_replan_calls: int = 0
        self.trial_total_llm_calls: int = 0

    def reset_trial_budget(self) -> None:
        """Resets the call budget counter for a new trial."""
        self.trial_plan_calls = 0
        self.trial_replan_calls = 0
        self.trial_total_llm_calls = 0

    def _ensure_budget_attrs(self) -> None:
        if not hasattr(self, "trial_plan_calls"):
            self.trial_plan_calls = 0
        if not hasattr(self, "trial_replan_calls"):
            self.trial_replan_calls = 0
        if not hasattr(self, "trial_total_llm_calls"):
            self.trial_total_llm_calls = 0

    def check_plan_budget(self) -> None:
        """Enforces that MAX_PLAN_CALLS is not exceeded."""
        self._ensure_budget_attrs()
        if self.trial_plan_calls >= self.MAX_PLAN_CALLS:
            raise RuntimeError(
                f"LLM Budget Exceeded: trial already consumed {self.trial_plan_calls} plan call(s). "
                f"Hard ceiling is {self.MAX_PLAN_CALLS}."
            )
        if self.trial_total_llm_calls >= self.MAX_TOTAL_LLM_CALLS:
            raise RuntimeError(
                f"LLM Budget Exceeded: trial already consumed {self.trial_total_llm_calls} total LLM call(s). "
                f"Hard ceiling is {self.MAX_TOTAL_LLM_CALLS}."
            )

    def check_replan_budget(self) -> None:
        """Enforces that MAX_REPLAN_CALLS is not exceeded."""
        self._ensure_budget_attrs()
        if self.trial_replan_calls >= self.MAX_REPLAN_CALLS:
            raise RuntimeError(
                f"LLM Budget Exceeded: trial already consumed {self.trial_replan_calls} replan call(s). "
                f"Hard ceiling is {self.MAX_REPLAN_CALLS}."
            )
        if self.trial_total_llm_calls >= self.MAX_TOTAL_LLM_CALLS:
            raise RuntimeError(
                f"LLM Budget Exceeded: trial already consumed {self.trial_total_llm_calls} total LLM call(s). "
                f"Hard ceiling is {self.MAX_TOTAL_LLM_CALLS}."
            )

    def generate_plan(self, contract: GoalContract) -> ActionPlan:
        """
        LLM Call #1: Generates a complete, structured ActionPlan for the GoalContract.
        Must consume exactly 1 LLM call.
        """
        self._ensure_budget_attrs()
        self.check_plan_budget()
        self.trial_plan_calls += 1
        self.trial_total_llm_calls += 1
        return self._generate_plan_impl(contract)

    def generate_replan(
        self,
        contract: GoalContract,
        failure_context: Dict[str, Any]
    ) -> ActionPlan:
        """
        LLM Call #2: Generates a revised ActionPlan when deterministic recovery fails.
        Must consume at most 1 LLM call.
        """
        self._ensure_budget_attrs()
        self.check_replan_budget()
        self.trial_replan_calls += 1
        self.trial_total_llm_calls += 1
        return self._generate_replan_impl(contract, failure_context)

    def _generate_plan_impl(self, contract: GoalContract) -> ActionPlan:
        """Provider-specific single-call planning implementation. Defaults to deterministic default."""
        return self._deterministic_default_plan(contract)

    def _generate_replan_impl(
        self,
        contract: GoalContract,
        failure_context: Dict[str, Any]
    ) -> ActionPlan:
        """Provider-specific replanning implementation. Defaults to revised plan."""
        return self._deterministic_default_plan(contract)

    @abstractmethod
    def propose_action(
        self,
        contract: GoalContract,
        history: List[Dict[str, Any]],
        available_tools: List[ToolDefinition]
    ) -> ProposedAction:
        """Legacy ReAct tool proposal interface (preserved for backward compatibility)."""
        pass

    @staticmethod
    def _deterministic_default_plan(contract: GoalContract) -> ActionPlan:
        """
        Deterministic ActionPlan fallback schema matching the 3 benchmark workflows.
        """
        workflow = (contract.workflow or "VENDOR_REGISTRATION").upper()
        actions: List[PlannedAction] = [
            PlannedAction(type=ActionType.NAVIGATE, target=contract.target_url)
        ]

        if workflow == "EMPLOYEE_PROFILE_UPDATE":
            for f in ["employee_id", "department", "effective_date", "manager_email", "notes"]:
                actions.append(PlannedAction(type=ActionType.FILL, field=f))
            actions.append(PlannedAction(type=ActionType.SUBMIT))

        elif workflow == "VENDOR_REGISTRATION":
            for f in ["company_name", "tax_id", "email", "service_tier"]:
                actions.append(PlannedAction(type=ActionType.FILL, field=f))
            actions.append(PlannedAction(type=ActionType.SUBMIT))

        elif workflow == "VENDOR_CANCELLATION":
            actions.append(PlannedAction(type=ActionType.FILL, field="reference_id"))
            if "reason" in contract.parameters:
                actions.append(PlannedAction(type=ActionType.FILL, field="reason"))
            actions.append(PlannedAction(type=ActionType.CLICK, field="ack_revocation"))
            actions.append(PlannedAction(type=ActionType.SUBMIT))

        else:
            # Generic fallback based on parameters
            for k in contract.parameters.keys():
                actions.append(PlannedAction(type=ActionType.FILL, field=k))
            actions.append(PlannedAction(type=ActionType.SUBMIT))

        return ActionPlan(
            workflow=workflow,
            actions=actions,
            reasoning=f"Structured default plan for {workflow}"
        )
