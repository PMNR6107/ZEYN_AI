"""
Unit tests for the NVIDIA NIM Model Gateway (GLM-5.3).
Validates:
- Provider initialization and configuration
- Reasoning effort parameter validation
- Strict completion status parsing invariance
- Markdown-wrapped JSON parsing
- Deterministic replay state machine parity
- ModelGatewayFactory provider selection
- Zero API key leakage
"""

import json
import os
import pytest

from src.zeyn.contracts.compiler import GoalContractCompiler
from src.zeyn.gateway.nvidia import NvidiaGateway
from src.zeyn.gateway.factory import ModelGatewayFactory, get_gateway
from src.zeyn.tools.base import ToolRegistry
from src.zeyn.tools.browser import OpenPageTool, TypeTool, ClickTool, StatusLookupTool


def test_nvidia_gateway_initialization():
    """Verifies default configuration and environment variable loading."""
    expected_model = os.getenv("NVIDIA_MODEL_NAME", "z-ai/glm-5.3")
    gw = NvidiaGateway(mock_mode=True)
    assert gw.model_name == expected_model
    assert gw.base_url == "https://integrate.api.nvidia.com/v1"
    assert gw.reasoning_effort in ["low", "high", "max"]


def test_nvidia_gateway_reasoning_effort_normalization():
    """Verifies that invalid reasoning effort settings are normalized to 'high'."""
    gw_invalid = NvidiaGateway(reasoning_effort="ultra_extreme", mock_mode=True)
    assert gw_invalid.reasoning_effort == "high"

    for valid_effort in ["low", "high", "max"]:
        gw_valid = NvidiaGateway(reasoning_effort=valid_effort, mock_mode=True)
        assert gw_valid.reasoning_effort == valid_effort


def test_nvidia_strict_completion_parsing():
    """Verifies strict completion invariant: SUCCESS, FAILED, None, NOT_VALID."""
    gw = NvidiaGateway(mock_mode=True)

    # 1. SUCCESS
    res_success = gw._clean_and_parse_action(json.dumps({
        "tool_name": "NONE",
        "is_done": True,
        "completion_status": "SUCCESS"
    }))
    assert res_success.completion_status == "SUCCESS"

    # 2. FAILED
    res_failed = gw._clean_and_parse_action(json.dumps({
        "tool_name": "NONE",
        "is_done": True,
        "completion_status": "FAILED"
    }))
    assert res_failed.completion_status == "FAILED"

    # 3. Missing completion status -> None
    res_missing = gw._clean_and_parse_action(json.dumps({
        "tool_name": "NONE",
        "is_done": True
    }))
    assert res_missing.completion_status is None
    assert (res_missing.completion_status == "SUCCESS") is False

    # 4. Invalid status -> NOT_VALID
    for inv in ["COMPLETED", "DONE", "True", "OK", "finished"]:
        res_inv = gw._clean_and_parse_action(json.dumps({
            "tool_name": "NONE",
            "is_done": True,
            "completion_status": inv
        }))
        assert res_inv.completion_status == "NOT_VALID"
        assert (res_inv.completion_status == "SUCCESS") is False


def test_nvidia_markdown_wrapped_json_parsing():
    """Verifies safe extraction of markdown-wrapped JSON output from GLM-5.3."""
    gw = NvidiaGateway(mock_mode=True)
    markdown_content = """```json
{
    "tool_name": "CLICK",
    "parameters": {"selector": "#btn-submit-vendor", "is_submit_action": true},
    "reasoning": "Submitting registration form for corporate vendor.",
    "is_done": false,
    "completion_status": null
}
```"""
    action = gw._clean_and_parse_action(markdown_content)
    assert action.tool_name == "CLICK"
    assert action.parameters["is_submit_action"] is True
    assert action.is_done is False
    assert action.completion_status is None


def test_nvidia_mock_deterministic_replay_workflow_1():
    """Verifies that NvidiaGateway in replay mode generates valid action sequence for Registration."""
    contract = GoalContractCompiler.compile_vendor_registration("Acme Co", "12-3456789", "contact@acme.com")

    registry = ToolRegistry()
    registry.register(OpenPageTool())
    registry.register(TypeTool())
    registry.register(ClickTool())
    registry.register(StatusLookupTool())
    available_tools = registry.list_definitions()

    gw = NvidiaGateway(mock_mode=True)
    history = []

    # Step 0: Propose OPEN_PAGE
    action0 = gw.propose_action(contract, history, available_tools)
    assert action0.tool_name == "OPEN_PAGE"
    assert "url" in action0.parameters


def test_nvidia_mock_deterministic_replay_workflow_2():
    """Verifies that NvidiaGateway in replay mode generates valid action sequence for Cancellation."""
    contract = GoalContractCompiler.compile_vendor_cancellation("VND-2026-X892", "Corporate Restructuring")

    registry = ToolRegistry()
    registry.register(OpenPageTool())
    registry.register(TypeTool())
    registry.register(ClickTool())
    registry.register(StatusLookupTool())
    available_tools = registry.list_definitions()

    gw = NvidiaGateway(mock_mode=True)
    history = []

    # Step 0: Propose OPEN_PAGE
    action0 = gw.propose_action(contract, history, available_tools)
    assert action0.tool_name == "OPEN_PAGE"

    history.append({"tool": action0.tool_name, "output": {}})
    # Step 1: Propose TYPE reference ID
    action1 = gw.propose_action(contract, history, available_tools)
    assert action1.tool_name == "TYPE"
    assert action1.parameters["selector"] == "#reference_id"


def test_model_gateway_factory_selection():
    """Verifies centralized ModelGatewayFactory creates appropriate provider instances."""
    nvidia_gw = ModelGatewayFactory.create_gateway(provider="nvidia", mock_mode=True)
    assert isinstance(nvidia_gw, NvidiaGateway)

    gemini_gw = ModelGatewayFactory.create_gateway(provider="gemini", mock_mode=True)
    from src.zeyn.gateway.gemini import GeminiGateway
    assert isinstance(gemini_gw, GeminiGateway)

    from unittest.mock import patch
    with patch.dict(os.environ, {"ZEYN_MODEL_PROVIDER": "nvidia"}):
        default_gw = get_gateway(mock_mode=True)
        assert isinstance(default_gw, NvidiaGateway)


def test_no_api_key_leakage():
    """Verifies that API keys are never exposed in prompt construction or compact task state."""
    gw = NvidiaGateway(api_key="nvapi-SECRET-KEY-12345", mock_mode=True)
    contract = GoalContractCompiler.compile_vendor_registration("Acme Co", "12-3456789", "contact@acme.com")
    prompt = gw._format_compact_task_state(contract, [], [])

    assert "SECRET-KEY" not in prompt
    assert "nvapi-" not in prompt
    assert "NVIDIA_API_KEY" not in prompt
