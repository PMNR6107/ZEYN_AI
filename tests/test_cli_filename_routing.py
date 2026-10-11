"""
Regression Test: Mistake Class 3 — CLI Filename Routing.
Verifies that all CLI routes resolve to exact, expected output file naming patterns:
1. --catalog v3 --seed 42 --reset-db
2. --run-all --limit 6
3. Single-task mode (--task-id task_001 --system SYSTEM_A --workflow EMPLOYEE_PROFILE_UPDATE)
4. Custom --output override
5. Live model routing
"""

import re
import pytest
from benchmark.runner import resolve_output_filepath


def test_cli_routing_catalog_v3_seed42():
    """Route: --catalog v3 --seed 42 --reset-db"""
    path = resolve_output_filepath(
        catalog="v3",
        profile="resilience",
        target_seeds=[42],
        is_batch_mode=True,
        timestamp_str="20260930_120000"
    )
    assert path == "benchmark/results/benchmark_resilience_v3_seed42_20260930_120000.json"
    assert path.endswith(".json")
    assert "v3" in path
    assert "seed42" in path


def test_cli_routing_run_all_limit6():
    """Route: --run-all --limit 6"""
    path = resolve_output_filepath(
        catalog="v2",
        profile="resilience",
        target_seeds=[42, 100, 2026],
        is_batch_mode=True,
        timestamp_str="20260930_120000"
    )
    assert path == "benchmark/results/benchmark_resilience_v2_seeds_42_100_2026_20260930_120000.json"
    assert "seeds_42_100_2026" in path


def test_cli_routing_single_task_mode():
    """Route: single-task mode"""
    path = resolve_output_filepath(
        catalog="v3",
        profile="resilience",
        is_batch_mode=False,
        system="SYSTEM_A",
        workflow="EMPLOYEE_PROFILE_UPDATE",
        fault_mode="SILENT_FAILURE",
        timestamp_str="20260930_120000"
    )
    assert path == "benchmark/results/single_SYSTEM_A_EMPLOYEE_PROFILE_UPDATE_SILENT_FAILURE_20260930_120000.json"
    assert path.startswith("benchmark/results/single_")
    assert "SYSTEM_A" in path
    assert "EMPLOYEE_PROFILE_UPDATE" in path
    assert "SILENT_FAILURE" in path


def test_cli_routing_custom_output_override():
    """Route: explicit --output override preserves caller-specified path unmodified."""
    custom = "custom/dir/my_benchmark.json"
    path = resolve_output_filepath(
        catalog="v3",
        profile="resilience",
        custom_output=custom
    )
    assert path == custom


def test_cli_routing_live_model_gemini():
    """Route: --live-model with Gemini provider."""
    path = resolve_output_filepath(
        catalog="v3",
        target_seeds=[42],
        live_model=True,
        provider="gemini",
        is_batch_mode=True
    )
    assert path == "benchmark/results/benchmark_live_gemini_seed42.json"


def test_cli_routing_live_model_nvidia():
    """Route: --live-model with NVIDIA/GLM provider."""
    path = resolve_output_filepath(
        catalog="v3",
        target_seeds=[42],
        live_model=True,
        provider="nvidia",
        is_batch_mode=True
    )
    assert path == "benchmark/results/glm53_m8_seed42.json"


def test_cli_routing_live_model_groq():
    """Route: --live-model with Groq provider."""
    path = resolve_output_filepath(
        catalog="v3",
        target_seeds=[42],
        live_model=True,
        provider="groq",
        is_batch_mode=True
    )
    assert path == "benchmark/results/live_groq_gpt120b_seed42.json"
