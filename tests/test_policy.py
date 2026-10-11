"""
Unit tests for the ZEYN_AI Policy Engine.
Validates the invariant: The model proposes actions; the Policy Engine gates them.
Verifies ALLOW, BLOCK, and ASK decisions.
"""

from src.zeyn.contracts.compiler import GoalContractCompiler
from src.zeyn.policy.engine import PolicyEngine, PolicyDecisionType
from src.zeyn.tools.browser import OpenPageTool, TypeTool, ClickTool, StatusLookupTool
from src.zeyn.tools.base import ToolDefinition, RiskTier
from pydantic import BaseModel


def test_policy_allow_standard_action():
    """Verifies that an allowed tool within constraints receives ALLOW."""
    contract = GoalContractCompiler.compile_vendor_registration("Test Co", "11-1111111", "test@co.com")
    tool = OpenPageTool()
    params = {"url": "http://127.0.0.1:8000/portal/vendor-registration"}

    decision = PolicyEngine.evaluate(contract, tool.definition, params)
    assert decision.decision == PolicyDecisionType.ALLOW
    assert decision.requires_authorization is False


def test_policy_block_unregistered_tool():
    """Verifies that tools not in contract.allowed_tools are BLOCKED."""
    contract = GoalContractCompiler.compile_vendor_registration("Test Co", "11-1111111", "test@co.com")
    
    # Tool not in allowed_tools
    unauthorized_def = ToolDefinition(
        name="EXECUTE_RAW_BASH",
        description="Arbitrary bash execution",
        input_schema=BaseModel,
        output_schema=BaseModel,
        risk_level=RiskTier.HIGH,
        required_permissions=["root"]
    )

    decision = PolicyEngine.evaluate(contract, unauthorized_def, {})
    assert decision.decision == PolicyDecisionType.BLOCK
    assert "not in allowed_tools" in decision.reason


def test_policy_block_unwhitelisted_domain():
    """Verifies that navigation to unwhitelisted external domains is BLOCKED."""
    contract = GoalContractCompiler.compile_vendor_registration("Test Co", "11-1111111", "test@co.com")
    tool = OpenPageTool()
    params = {"url": "https://malicious-phishing-portal.com/login"}

    decision = PolicyEngine.evaluate(contract, tool.definition, params)
    assert decision.decision == PolicyDecisionType.BLOCK
    assert "not in allowed domains" in decision.reason


def test_policy_block_forbidden_action():
    """Verifies that actions containing forbidden action patterns are BLOCKED."""
    contract = GoalContractCompiler.compile_vendor_registration("Test Co", "11-1111111", "test@co.com")
    contract.forbidden_actions = ["delete_application", "drop_table"]

    tool = ClickTool()
    params = {"selector": "#btn-delete_application"}

    decision = PolicyEngine.evaluate(contract, tool.definition, params)
    assert decision.decision == PolicyDecisionType.BLOCK
    assert "forbidden pattern" in decision.reason


def test_policy_ask_human_authorization_for_high_risk():
    """
    Verifies that high-risk mutation actions (e.g. submit) require human authorization
    and yield an ASK decision.
    """
    contract = GoalContractCompiler.compile_vendor_registration("Test Co", "11-1111111", "test@co.com")
    tool = ClickTool()
    params = {"selector": "#btn-submit-vendor", "is_submit_action": True}

    # 1. Without human authorization -> Decision is ASK
    decision = PolicyEngine.evaluate(contract, tool.definition, params, is_human_authorized=False)
    assert decision.decision == PolicyDecisionType.ASK
    assert decision.requires_authorization is True

    # 2. With human authorization -> Decision is ALLOW
    decision_auth = PolicyEngine.evaluate(contract, tool.definition, params, is_human_authorized=True)
    assert decision_auth.decision == PolicyDecisionType.ALLOW
    assert decision_auth.requires_authorization is False
