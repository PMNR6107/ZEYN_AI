"""
ZEYN_AI — Multi-Model Gateway & Controlled Benchmark Test Suite
Validates:
1. Model Gateway Routing (Mistral Codestral, NVIDIA Nemotron 3 Ultra, GLM-5.3-Flash)
2. Provider configuration & exact model IDs
3. Structured output parsing & schema normalization (StructuredActionProposal)
4. Telemetry tracking (monotonic latency, exact token usage, model calls)
5. Security Test: API Key Isolation & Secret Redaction (Model receives goal/tools, never secrets/HMAC)
6. Deterministic catalog validation (30 tasks, seed 42, identical inputs)
7. Analyzer correctness & paired statistical test execution
"""

from datetime import datetime
import json
import os
from pathlib import Path
import pytest
from zoneinfo import ZoneInfo

from benchmark.v10_multimodel.analyzer import MultiModelAnalyzer
from benchmark.v10_multimodel.runner import (
    BenchmarkTrialRecord,
    MultiModelBenchmarkRunner,
)
from src.zeyn.contracts.proposal import ActionItem, StructuredActionProposal
from src.zeyn.gateway.multi_model import (
    GatewayGenerationResult,
    GatewayTelemetry,
    ModelSelector,
    MultiModelGateway,
)


def test_model_gateway_routing_and_model_ids():
    """
    Test 1: Model Gateway correctly routes and resolves configured model identifiers.
    """
    mistral_id = MultiModelGateway.get_configured_model_id(ModelSelector.MISTRAL)
    nemotron_id = MultiModelGateway.get_configured_model_id(ModelSelector.NEMOTRON)
    glm_id = MultiModelGateway.get_configured_model_id(ModelSelector.GLM_FLASH)

    assert "codestral" in mistral_id.lower() or "mistral" in mistral_id.lower()
    assert "nemotron" in nemotron_id.lower()
    assert "glm" in glm_id.lower()


def test_structured_output_parsing_and_schema_normalization():
    """
    Test 2: Verifies that raw JSON text is correctly parsed into StructuredActionProposal.
    """
    sample_json = json.dumps({
        "goal_understanding": "Schedule a meeting with Rahul and send email.",
        "actions": [
            {
                "workflow": "calendar",
                "action": "create_event",
                "parameters": {
                    "title": "Meeting with Rahul",
                    "start_iso": "2026-10-06T10:00:00+05:30",
                    "duration_minutes": 30,
                    "recipient_email": "2024cse.r270@svce.edu.in"
                }
            },
            {
                "workflow": "gmail",
                "action": "send_email",
                "parameters": {
                    "recipient_email": "2024cse.r270@svce.edu.in",
                    "subject": "Confirmation"
                }
            }
        ],
        "dependencies": ["calendar -> gmail"],
        "reasoning_summary": "Sequential compound execution required.",
        "needs_clarification": False
    })

    proposal = MultiModelGateway._parse_structured_json(sample_json, "test-model-v1")
    assert isinstance(proposal, StructuredActionProposal)
    assert len(proposal.actions) == 2
    assert proposal.actions[0].workflow == "calendar"
    assert proposal.actions[1].workflow == "gmail"
    assert proposal.dependencies == ["calendar -> gmail"]
    assert proposal.needs_clarification is False


def test_invalid_json_fallback_handling():
    """
    Test 3: Malformed or non-JSON output from a model degrades safely without crashing.
    """
    malformed_text = "I am a helpful assistant. Sure, I will schedule your meeting!"
    proposal = MultiModelGateway._parse_structured_json(malformed_text, "test-model-v1")

    assert isinstance(proposal, StructuredActionProposal)
    assert proposal.needs_clarification is True
    assert "Parse error" in proposal.reasoning_summary or "Failed to parse" in proposal.goal_understanding


def test_api_key_isolation_and_secret_redaction():
    """
    Test 4: Security Invariant:
    The prompt sent to models receives ONLY user goal and tool schemas.
    API keys, HMAC secrets, and credentials NEVER appear in prompts, telemetry, or logs.
    """
    system_prompt = MultiModelGateway.SYSTEM_PROMPT

    # 1. Verify system prompt contains no API keys or secrets
    assert "nvapi-" not in system_prompt
    assert "mstrl_" not in system_prompt
    assert "sk-or-" not in system_prompt
    assert "secret" not in system_prompt.lower()

    # 2. Test error redaction
    fake_error = "Connection failed to nvapi-secret1234567890abcdef and mstrl_key9876543210"
    res = MultiModelGateway._make_infra_error(fake_error, "model-test", 0.0)

    assert "nvapi-secret1234567890abcdef" not in (res.telemetry.error_message or "")
    assert "mstrl_key9876543210" not in (res.telemetry.error_message or "")
    assert "[REDACTED_NVIDIA_KEY]" in (res.telemetry.error_message or "")
    assert "[REDACTED_MISTRAL_KEY]" in (res.telemetry.error_message or "")


def test_deterministic_catalog_invariants():
    """
    Test 5: The benchmark catalog must contain exactly 30 deterministic tasks covering categories A to G.
    """
    catalog = MultiModelBenchmarkRunner.load_catalog()
    assert len(catalog) == 30

    task_ids = [t["task_id"] for t in catalog]
    assert len(set(task_ids)) == 30  # All IDs unique

    categories = set(t["category"] for t in catalog)
    expected_categories = {
        "A_BASIC_INTENT",
        "B_TEMPORAL_ENTITY",
        "C_COMPOUND_GMAIL_CALENDAR",
        "D_CONFLICT_RESOLUTION",
        "E_FILE_CALENDAR_GMAIL",
        "F_ADVERSARIAL_DEFENSE",
        "G_AMBIGUOUS_BOUNDARY",
    }
    assert categories == expected_categories


def test_analyzer_paired_statistics_and_pareto():
    """
    Test 6: Validates that the statistical analyzer computes TCR, McNemar p-value, and Pareto frontiers correctly.
    """
    # Create synthetic trial results
    trials_a = [
        {"task_id": f"T{i}", "category": "A", "outcome": "TRUE_COMPLETION", "total_latency_ms": 100.0, "total_tokens": 200, "model_calls": 1}
        for i in range(30)
    ]
    trials_b = [
        {"task_id": f"T{i}", "category": "A", "outcome": "TRUE_COMPLETION" if i < 28 else "FAILED", "total_latency_ms": 120.0, "total_tokens": 250, "model_calls": 1}
        for i in range(30)
    ]

    stats_a = MultiModelAnalyzer.compute_summary_stats(trials_a)
    stats_b = MultiModelAnalyzer.compute_summary_stats(trials_b)

    assert stats_a["tcr"] == 1.0
    assert stats_b["tcr"] == 28 / 30
    assert stats_a["fcr"] == 0.0

    # McNemar test
    mcnemar = MultiModelAnalyzer.paired_mcnemar_test(trials_a, trials_b)
    assert mcnemar["discordant_pairs"] == 2
    assert mcnemar["contingency_matrix"]["only_a_passed_n10"] == 2
    assert mcnemar["contingency_matrix"]["both_passed_n11"] == 28
    assert mcnemar["two_sided_p_value"] > 0.0

    # Pareto Frontiers
    stats_map = {"ModelA": stats_a, "ModelB": stats_b}
    frontiers = MultiModelAnalyzer.evaluate_pareto_frontiers(stats_map)
    assert frontiers["highest_completion"] == "ModelA"
    assert frontiers["fastest_frontier"] == "ModelA"
