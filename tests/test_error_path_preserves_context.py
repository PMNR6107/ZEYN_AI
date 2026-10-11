"""
Regression Test: Mistake Class 2 — Error Path Preserves Context.
Verifies that error handlers and timeout fallbacks in runner.py never manufacture
plausible benchmark metadata (e.g. defaulting workflow to REGISTRATION or system to SYSTEM_B).
"""

import pytest
from benchmark.runner import execute_trial, EvaluationVerdict, BenchmarkRunResult


def test_error_path_preserves_workflow_and_system():
    """Simulates an execution failure and verifies context preservation."""
    trial = {
        "trial_number": 99,
        "task_id": "task_custom_042",
        "workflow": "EMPLOYEE_PROFILE_UPDATE",
        "fault_mode": "TIMEOUT",
        "transient": True,
        "layout_variant": "obfuscated",
        "seed": 2026,
        "system": "SYSTEM_C"
    }

    # Execute against an invalid port so an error occurs immediately
    result = execute_trial(
        trial=trial,
        server_host="127.0.0.1",
        port=59999,  # Port with no listening server
        headless=True,
        deadline_seconds=2.0
    )

    assert isinstance(result, BenchmarkRunResult)
    assert result.task_id == "task_custom_042"
    assert result.system_type == "SYSTEM_C"
    assert result.workflow == "EMPLOYEE_PROFILE_UPDATE"
    assert result.seed == 2026
    assert result.fault_mode == "TIMEOUT"
    assert result.is_transient is True
    assert result.claimed_completion is False
    assert result.ground_truth_persisted is False


def test_error_path_preserves_cancellation_workflow():
    """Verifies CANCELLATION workflow is preserved on execution failure."""
    trial = {
        "trial_number": 105,
        "task_id": "task_cancel_010",
        "workflow": "CANCELLATION",
        "fault_mode": "HTTP_500",
        "transient": False,
        "layout_variant": "semantic",
        "seed": 100,
        "system": "SYSTEM_A"
    }

    result = execute_trial(
        trial=trial,
        server_host="127.0.0.1",
        port=59998,
        headless=True,
        deadline_seconds=2.0
    )

    assert result.task_id == "task_cancel_010"
    assert result.system_type == "SYSTEM_A"
    assert result.workflow == "CANCELLATION"
    assert result.seed == 100
    assert result.fault_mode == "HTTP_500"
