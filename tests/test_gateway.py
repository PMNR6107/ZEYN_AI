"""
Unit tests for the Model Gateway.
Validates the decoupled ModelGateway interface and deterministic replay mechanism.
"""

from src.zeyn.contracts.compiler import GoalContractCompiler
from src.zeyn.gateway.gemini import GeminiGateway
from src.zeyn.tools.base import ToolRegistry
from src.zeyn.tools.browser import OpenPageTool, TypeTool, ClickTool, StatusLookupTool


def test_gemini_gateway_mock_sequence():
    """Verifies that GeminiGateway in mock/replay mode produces valid proposed actions."""
    contract = GoalContractCompiler.compile_vendor_registration("Acme Co", "12-3456789", "contact@acme.com")

    registry = ToolRegistry()
    registry.register(OpenPageTool())
    registry.register(TypeTool())
    registry.register(ClickTool())
    registry.register(StatusLookupTool())
    available_tools = registry.list_definitions()

    gateway = GeminiGateway(mock_mode=True)
    history = []

    # Step 0: Should propose OPEN_PAGE
    action0 = gateway.propose_action(contract, history, available_tools)
    assert action0.tool_name == "OPEN_PAGE"
    assert "url" in action0.parameters
    history.append({"tool": action0.tool_name, "output": {}})

    # Step 1: Should propose TYPE company name
    action1 = gateway.propose_action(contract, history, available_tools)
    assert action1.tool_name == "TYPE"
    assert action1.parameters["selector"] == "#company_name"
    history.append({"tool": action1.tool_name, "output": {}})

    # Step 4: Click submit
    history.extend([
        {"tool": "TYPE", "output": {}},
        {"tool": "TYPE", "output": {}}
    ])
    action4 = gateway.propose_action(contract, history, available_tools)
    assert action4.tool_name == "CLICK"
    assert action4.parameters["is_submit_action"] is True
