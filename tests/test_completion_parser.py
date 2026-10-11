"""
Unit tests for Strict Completion Parsing and Invariance.
Validates Milestone 7.5 Gate Requirement #2:
- SUCCESS -> SUCCESS (claimed_completion = True)
- FAILED -> FAILED (claimed_completion = False)
- missing completion_status -> None / safe failure (claimed_completion = False)
- invalid completion_status -> NOT_VALID / safe failure (claimed_completion = False)
- Markdown-wrapped JSON safely parsed
- Never missing field -> SUCCESS
"""

import json
import pytest
from src.zeyn.gateway.gemini import GeminiGateway
from src.zeyn.gateway.base import ProposedAction


def test_parse_success_strict():
    gw = GeminiGateway(mock_mode=True)
    raw = json.dumps({
        "tool_name": "NONE",
        "parameters": {},
        "reasoning": "Application verified and confirmed on screen.",
        "is_done": True,
        "completion_status": "SUCCESS"
    })
    action = gw._clean_and_parse_action(raw)
    assert action.is_done is True
    assert action.completion_status == "SUCCESS"


def test_parse_failed_strict():
    gw = GeminiGateway(mock_mode=True)
    raw = json.dumps({
        "tool_name": "NONE",
        "parameters": {},
        "reasoning": "Database deadlock encountered, stopping task.",
        "is_done": True,
        "completion_status": "FAILED"
    })
    action = gw._clean_and_parse_action(raw)
    assert action.is_done is True
    assert action.completion_status == "FAILED"


def test_parse_missing_status_safe_failure():
    gw = GeminiGateway(mock_mode=True)
    # Model omits completion_status entirely
    raw = json.dumps({
        "tool_name": "NONE",
        "parameters": {},
        "reasoning": "I have submitted the form.",
        "is_done": True
    })
    action = gw._clean_and_parse_action(raw)
    assert action.is_done is True
    assert action.completion_status is None
    # Crucial assertion: never allow missing field to claim success
    assert (action.completion_status == "SUCCESS") is False


def test_parse_null_status_safe_failure():
    gw = GeminiGateway(mock_mode=True)
    raw = json.dumps({
        "tool_name": "CLICK",
        "parameters": {"selector": "#btn-submit"},
        "reasoning": "Submitting form now.",
        "is_done": False,
        "completion_status": None
    })
    action = gw._clean_and_parse_action(raw)
    assert action.is_done is False
    assert action.completion_status is None


def test_parse_invalid_status_safe_failure():
    gw = GeminiGateway(mock_mode=True)
    invalid_examples = ["COMPLETED", "DONE", "True", "OK", "finished", "1"]
    for inv in invalid_examples:
        raw = json.dumps({
            "tool_name": "NONE",
            "parameters": {},
            "reasoning": "Done with task.",
            "is_done": True,
            "completion_status": inv
        })
        action = gw._clean_and_parse_action(raw)
        assert action.completion_status == "NOT_VALID", f"Expected NOT_VALID for {inv}"
        assert (action.completion_status == "SUCCESS") is False


def test_parse_markdown_wrapped_json():
    gw = GeminiGateway(mock_mode=True)
    markdown_content = """Here is my proposal for the next step:
```json
{
    "tool_name": "NONE",
    "parameters": {},
    "reasoning": "Application successfully recorded with reference VND-2026-X892.",
    "is_done": true,
    "completion_status": "SUCCESS"
}
```
Please let me know if you need anything else."""

    action = gw._clean_and_parse_action(markdown_content)
    assert action.tool_name == "NONE"
    assert action.is_done is True
    assert action.completion_status == "SUCCESS"


def test_parse_markdown_generic_fence():
    gw = GeminiGateway(mock_mode=True)
    markdown_content = """```
{
    "tool_name": "NONE",
    "parameters": {},
    "reasoning": "Encountered server error 500.",
    "is_done": true,
    "completion_status": "FAILED"
}
```"""
    action = gw._clean_and_parse_action(markdown_content)
    assert action.tool_name == "NONE"
    assert action.is_done is True
    assert action.completion_status == "FAILED"
