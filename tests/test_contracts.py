"""
Unit tests for ZEYN_AI Goal Contracts and Compiler.
Validates Section 10E Trust Level constraints and Section 18A Contract-Fidelity boundaries.
"""

import pytest
from src.zeyn.contracts.compiler import GoalContractCompiler
from src.zeyn.contracts.schema import GoalContract, SuccessCondition, RiskTier, VerificationStrategy
from src.zeyn.core.models import TrustLevel


def test_vendor_registration_contract_compilation():
    """Verifies that the standard vendor registration contract is properly compiled."""
    contract = GoalContractCompiler.compile_vendor_registration(
        company_name="Apex Logistics",
        tax_id="11-2233445",
        email="ops@apex.com"
    )

    assert contract.raw_goal is not None
    assert "Apex Logistics" in contract.raw_goal
    assert len(contract.success_conditions) == 1
    
    cond = contract.success_conditions[0]
    assert cond.required_trust_level == TrustLevel.T2
    assert cond.verification_strategy == VerificationStrategy.INDEPENDENT_READ_BACK
    assert "/portal/status-lookup" in cond.target_path
    assert contract.constraints.max_recovery_attempts == 3


def test_t0_and_t1_rejection_invariant():
    """
    CRITICAL INVARIANT:
    Section 10E mandates that T0 (LLM assumption) and T1 (same-page confirmation)
    can NEVER be accepted as verification success conditions.
    """
    contract = GoalContractCompiler.compile_vendor_registration("Test Co", "11-1111111", "t@t.com")

    # Tamper with condition to set T1 (same-page confirmation)
    contract.success_conditions[0].required_trust_level = TrustLevel.T1
    with pytest.raises(ValueError, match="Level T0 and T1 cannot produce VERIFIED"):
        contract.validate_contract()

    # Tamper with condition to set T0 (LLM assumption)
    contract.success_conditions[0].required_trust_level = TrustLevel.T0
    with pytest.raises(ValueError, match="Level T0 and T1 cannot produce VERIFIED"):
        contract.validate_contract()


def test_recovery_budget_invariant():
    """Verifies that recovery attempts cannot exceed the locked budget of 3."""
    contract = GoalContractCompiler.compile_vendor_registration("Test Co", "11-1111111", "t@t.com")
    contract.constraints.max_recovery_attempts = 5
    with pytest.raises(ValueError, match="cannot exceed locked budget of 3"):
        contract.validate_contract()
