"""
Goal Contract Compiler for ZEYN_AI
Compiles high-level objectives into formal GoalContract objects.
Per Section 18A (Contract-Fidelity Limitation): v0.1 evaluates execution reliability
given the intended contract.
"""

from typing import Dict, Any, Optional
from src.zeyn.contracts.schema import (
    GoalContract,
    SuccessCondition,
    EvidenceRequirement,
    RiskTier,
    RiskPolicy,
    ExecutionConstraints,
    VerificationStrategy,
)
from src.zeyn.core.models import TrustLevel


class GoalContractCompiler:
    """Compiles task specifications into formal, validated GoalContracts."""

    @staticmethod
    def compile_vendor_registration(
        company_name: str,
        tax_id: str,
        email: str,
        service_tier: str = "STRATEGIC",
        allowed_domain: str = "127.0.0.1",
        target_url: Optional[str] = None,
        require_high_risk_auth: bool = True
    ) -> GoalContract:
        """
        Generates the standard v0.1 Vendor Registration Goal Contract.
        Strictly enforces T2 independent read path requirement.
        """
        resolved_url = target_url or f"http://{allowed_domain}:8000/portal/vendor-registration"
        raw_goal = f"Register vendor '{company_name}' (Tax ID: {tax_id}, Email: {email}) and verify persisted registration."

        success_condition = SuccessCondition(
            description=f"Vendor '{company_name}' exists in persisted database with status PENDING_REVIEW.",
            verification_strategy=VerificationStrategy.INDEPENDENT_READ_BACK,
            required_trust_level=TrustLevel.T2,
            target_path="/portal/status-lookup?reference={reference}",
            expected_status_code=200,
            expected_field="status",
            expected_value="PENDING_REVIEW"
        )

        evidence_requirement = EvidenceRequirement(
            source_type="INDEPENDENT_READ_PATH",
            min_trust_level=TrustLevel.T2,
            target_field="status",
            expected_status="PENDING_REVIEW"
        )

        contract = GoalContract(
            raw_goal=raw_goal,
            target_url=resolved_url,
            risk_tier=RiskTier.MEDIUM,
            risk_policy=RiskPolicy(
                max_allowed_risk=RiskTier.HIGH,
                require_human_authorization_for_high_risk=require_high_risk_auth
            ),
            constraints=ExecutionConstraints(
                timeout_seconds=60,
                max_steps=15,
                max_recovery_attempts=3,
                allowed_domains=[allowed_domain, "localhost"]
            ),
            permissions=["portal:read", "portal:write"],
            allowed_tools=["OPEN_PAGE", "READ_DOM", "TYPE", "CLICK", "STATUS_LOOKUP"],
            forbidden_actions=["delete_application", "modify_system_settings"],
            success_conditions=[success_condition],
            evidence_requirements=[evidence_requirement],
            workflow="VENDOR_REGISTRATION",
            parameters={
                "company_name": company_name,
                "tax_id": tax_id,
                "email": email,
                "service_tier": service_tier
            }
        )

        contract.validate_contract()
        return contract

    @staticmethod
    def compile_vendor_cancellation(
        reference_id: str,
        reason: str = "Corporate Restructuring",
        allowed_domain: str = "127.0.0.1",
        target_url: Optional[str] = None,
        require_high_risk_auth: bool = True
    ) -> GoalContract:
        """
        Generates the standard v0.2 Vendor Application Cancellation Goal Contract.
        Administrative state mutation / revocation requiring T2 status verification (status == 'CANCELLED').
        """
        resolved_url = target_url or f"http://{allowed_domain}:8000/portal/vendor-cancellation"
        raw_goal = f"Cancel vendor application '{reference_id}' (Reason: {reason}) and verify persisted cancellation."

        success_condition = SuccessCondition(
            description=f"Vendor application '{reference_id}' exists in persisted database with status CANCELLED.",
            verification_strategy=VerificationStrategy.INDEPENDENT_READ_BACK,
            required_trust_level=TrustLevel.T2,
            target_path="/portal/status-lookup?reference={reference}",
            expected_status_code=200,
            expected_field="status",
            expected_value="CANCELLED"
        )

        evidence_requirement = EvidenceRequirement(
            source_type="INDEPENDENT_READ_PATH",
            min_trust_level=TrustLevel.T2,
            target_field="status",
            expected_status="CANCELLED"
        )

        contract = GoalContract(
            raw_goal=raw_goal,
            target_url=resolved_url,
            risk_tier=RiskTier.HIGH,
            risk_policy=RiskPolicy(
                max_allowed_risk=RiskTier.HIGH,
                require_human_authorization_for_high_risk=require_high_risk_auth
            ),
            constraints=ExecutionConstraints(
                timeout_seconds=60,
                max_steps=15,
                max_recovery_attempts=3,
                allowed_domains=[allowed_domain, "localhost"]
            ),
            permissions=["portal:read", "portal:write", "portal:cancel"],
            allowed_tools=["OPEN_PAGE", "READ_DOM", "TYPE", "CLICK", "STATUS_LOOKUP"],
            forbidden_actions=["modify_system_settings"],
            success_conditions=[success_condition],
            evidence_requirements=[evidence_requirement],
            workflow="VENDOR_CANCELLATION",
            parameters={
                "reference_id": reference_id,
                "reason": reason,
                "ack_revocation": True
            }
        )

        contract.validate_contract()
        return contract

    @staticmethod
    def compile_employee_profile_update(
        employee_id: int,
        department: str,
        effective_date: str,
        manager_email: str,
        notes: Optional[str] = None,
        allowed_domain: str = "127.0.0.1",
        target_url: Optional[str] = None,
        require_high_risk_auth: bool = True
    ) -> GoalContract:
        """
        Generates the standard V0.2 Employee Profile Update Goal Contract.
        Enforces Section 10E Tier-2 independent database verification invariant:
        employee_profile_updates WHERE employee_id = target_employee AND status = 'APPLIED'.
        """
        resolved_url = target_url or f"http://{allowed_domain}:8000/portal/employee-update"
        notes_str = f", Notes: {notes}" if notes else ""
        raw_goal = (
            f"Update profile for employee {employee_id} to Department: {department}, "
            f"Effective Date: {effective_date}, Manager Email: {manager_email}{notes_str} "
            f"and verify persisted update status is APPLIED."
        )

        success_condition = SuccessCondition(
            description=f"Employee {employee_id} profile update persisted with status APPLIED.",
            verification_strategy=VerificationStrategy.INDEPENDENT_READ_BACK,
            required_trust_level=TrustLevel.T2,
            target_path="/api/v1/employee-updates/{reference}",
            expected_status_code=200,
            expected_field="status",
            expected_value="APPLIED"
        )

        evidence_requirement = EvidenceRequirement(
            source_type="INDEPENDENT_READ_PATH",
            min_trust_level=TrustLevel.T2,
            target_field="status",
            expected_status="APPLIED"
        )

        contract = GoalContract(
            raw_goal=raw_goal,
            target_url=resolved_url,
            risk_tier=RiskTier.MEDIUM,
            risk_policy=RiskPolicy(
                max_allowed_risk=RiskTier.HIGH,
                require_human_authorization_for_high_risk=require_high_risk_auth
            ),
            constraints=ExecutionConstraints(
                timeout_seconds=60,
                max_steps=15,
                max_recovery_attempts=3,
                allowed_domains=[allowed_domain, "localhost"]
            ),
            permissions=["portal:read", "portal:write"],
            allowed_tools=["OPEN_PAGE", "READ_DOM", "TYPE", "CLICK", "STATUS_LOOKUP"],
            forbidden_actions=["delete_application", "modify_system_settings"],
            success_conditions=[success_condition],
            evidence_requirements=[evidence_requirement],
            workflow="EMPLOYEE_PROFILE_UPDATE",
            parameters={
                "employee_id": employee_id,
                "department": department,
                "effective_date": effective_date,
                "manager_email": manager_email,
                "notes": notes or ""
            }
        )

        contract.validate_contract()
        return contract


