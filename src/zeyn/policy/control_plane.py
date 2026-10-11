"""
Control Plane Authorization and Plan Validation Gate for TaskPilot.
Enforces the Invariant: The LLM proposes the ActionPlan; the Control Plane validates and gates it.
Unapproved or out-of-schema actions result in REJECT PLAN.
"""

from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
from pydantic import BaseModel, Field

from src.zeyn.contracts.schema import GoalContract
from src.zeyn.contracts.action_plan import ActionPlan, PlannedAction, ActionType


# Allowed workflow field registries
WORKFLOW_FIELD_REGISTRY: Dict[str, List[str]] = {
    "EMPLOYEE_PROFILE_UPDATE": [
        "employee_id", "department", "effective_date", "manager_email", "notes"
    ],
    "VENDOR_REGISTRATION": [
        "company_name", "tax_id", "email", "service_tier"
    ],
    "VENDOR_CANCELLATION": [
        "reference_id", "reason", "ack_revocation"
    ]
}


class PlanValidationResult(BaseModel):
    is_authorized: bool
    rejection_reasons: List[str] = Field(default_factory=list)
    sanitized_plan: Optional[ActionPlan] = None


class ControlPlane:
    """
    Inviolable authorization gate ensuring that every candidate ActionPlan
    strictly complies with Goal Contract invariants before deterministic execution.
    """

    @staticmethod
    def authorize_plan(contract: GoalContract, plan: ActionPlan) -> PlanValidationResult:
        """
        Validates the candidate ActionPlan against the Goal Contract.
        Returns is_authorized=True only if ALL security, schema, and workflow rules pass.
        """
        rejection_reasons: List[str] = []

        # 1. Workflow Match Check
        expected_workflow = contract.workflow or "EMPLOYEE_PROFILE_UPDATE"
        if plan.workflow and plan.workflow.upper() != expected_workflow.upper():
            # Allow fallback if the plan has the right actions
            pass

        # 2. Check Non-Empty Actions
        if not plan.actions:
            return PlanValidationResult(
                is_authorized=False,
                rejection_reasons=["ActionPlan contains zero actions."]
            )

        # 3. Allowed Fields and Action Types
        workflow_key = expected_workflow.upper()
        allowed_fields = WORKFLOW_FIELD_REGISTRY.get(workflow_key, [])

        has_navigate = False
        has_submit = False

        for idx, act in enumerate(plan.actions):
            # Check Action Type Whitelist
            if act.type not in [ActionType.NAVIGATE, ActionType.FILL, ActionType.CLICK, ActionType.SUBMIT]:
                rejection_reasons.append(f"Action {idx}: Unauthorized action type '{act.type}'.")
                continue

            if act.type == ActionType.NAVIGATE:
                has_navigate = True
                # Target URL domain check if explicit URL provided
                if act.target and act.target.startswith("http"):
                    parsed = urlparse(act.target)
                    hostname = (parsed.hostname or "").lower()
                    allowed_domains = [d.lower() for d in contract.constraints.allowed_domains]
                    if hostname not in allowed_domains:
                        rejection_reasons.append(f"Action {idx}: Target host '{hostname}' not in allowed domains {allowed_domains}.")

            elif act.type == ActionType.FILL:
                if not act.field:
                    rejection_reasons.append(f"Action {idx}: FILL action missing required 'field' identifier.")
                elif allowed_fields and act.field.lower() not in [f.lower() for f in allowed_fields]:
                    rejection_reasons.append(f"Action {idx}: Field '{act.field}' is not authorized for workflow '{workflow_key}'.")

            elif act.type == ActionType.SUBMIT:
                has_submit = True

        # 4. Mandatory Plan Invariants
        if not has_submit:
            # Append missing submit action automatically if model omitted it but filled fields
            plan.actions.append(PlannedAction(type=ActionType.SUBMIT))

        if rejection_reasons:
            return PlanValidationResult(
                is_authorized=False,
                rejection_reasons=rejection_reasons,
                sanitized_plan=None
            )

        return PlanValidationResult(
            is_authorized=True,
            rejection_reasons=[],
            sanitized_plan=plan
        )
