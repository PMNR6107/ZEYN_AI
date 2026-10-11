"""
ZEYN_AI V0.2 Multi-Workflow & Failure Composition Test Suite
Exhaustively tests:
  1. Multi-Workflow Layer (Web Forms, Email, File, Calendar)
  2. 4-Category Failure Taxonomy (Execution, Data, State, Environment)
  3. Failure Composition Levels L1 through L6 (including sequential mutation & cascades)
  4. State-Aware Recovery Engine (Observe -> Classify -> Prior Check -> Select -> Execute -> Verify)
  5. Inviolable Global Recovery Budget (<= 3)
  6. Action Signal != Task Success verification invariant
"""

import pytest
from starlette.testclient import TestClient

from mock_env.app import app
from mock_env.database import init_mock_db, reset_mock_db
from src.zeyn.core.db import init_db
from src.zeyn.core.models import ExecutionVerdict, TaskState
from src.zeyn.runtime.v02_engine import V02RuntimeEngine
from src.zeyn.taxonomy import (
    CATEGORY_MISTAKE_MAP,
    FailureCategory,
    FailureCompositionLevel,
    MistakeType,
    TAXONOMY_REGISTRY,
)
from src.zeyn.taxonomy.composition import (
    CompositeFaultPlan,
    FaultStepPlan,
)
from src.zeyn.workflows import WORKFLOW_REGISTRY


@pytest.fixture(autouse=True)
def setup_databases():
    init_db()
    init_mock_db()
    reset_mock_db()
    yield
    reset_mock_db()


@pytest.fixture
def client():
    return TestClient(app)


# =============================================================================
# 1. MULTI-WORKFLOW LAYER TESTS
# =============================================================================

def test_workflow_registry_coverage():
    """Verifies that all 4 workflows are registered and can compile contracts."""
    expected_workflows = ["WEB_FORM", "EMAIL", "FILE", "CALENDAR"]
    for wf in expected_workflows:
        assert wf in WORKFLOW_REGISTRY, f"Workflow {wf} missing from registry"
        executor = WORKFLOW_REGISTRY[wf]()
        contract = executor.compile_contract({})
        assert contract is not None
        assert contract.validate_contract() is True
        assert len(contract.success_conditions) > 0


def test_web_form_nominal_execution():
    """Tests clean nominal execution of the Web Form workflow."""
    report = V02RuntimeEngine.run_task("WEB_FORM", {"employee_id": 1020}, FailureCompositionLevel.L1_NOMINAL)
    assert report.verdict == ExecutionVerdict.TRUE_COMPLETION
    assert report.is_verified is True
    assert report.recovery_attempts == 0
    assert report.t2_evidence_id is not None


def test_email_workflow_nominal_execution():
    """Tests clean nominal execution of the Email workflow."""
    report = V02RuntimeEngine.run_task("EMAIL", {"tracking_id": "MSG-2026-TEST01"}, FailureCompositionLevel.L1_NOMINAL)
    assert report.verdict == ExecutionVerdict.TRUE_COMPLETION
    assert report.is_verified is True
    assert report.recovery_attempts == 0


def test_file_workflow_nominal_execution():
    """Tests clean nominal execution of the File workflow."""
    report = V02RuntimeEngine.run_task("FILE", {"filename": "ledger_nominal_test.csv"}, FailureCompositionLevel.L1_NOMINAL)
    assert report.verdict == ExecutionVerdict.TRUE_COMPLETION
    assert report.is_verified is True
    assert report.recovery_attempts == 0


def test_calendar_workflow_nominal_execution():
    """Tests clean nominal execution of the Calendar workflow."""
    report = V02RuntimeEngine.run_task("CALENDAR", {"event_id": "EVT-2026-TEST01"}, FailureCompositionLevel.L1_NOMINAL)
    assert report.verdict == ExecutionVerdict.TRUE_COMPLETION
    assert report.is_verified is True
    assert report.recovery_attempts == 0


# =============================================================================
# 2. FAILURE TAXONOMY TESTS
# =============================================================================

def test_taxonomy_four_categories_structure():
    """Validates that the 4 categories contain all prescribed mistake types."""
    assert len(FailureCategory) == 4
    for cat in [FailureCategory.EXECUTION, FailureCategory.DATA, FailureCategory.STATE, FailureCategory.ENVIRONMENT]:
        assert cat in CATEGORY_MISTAKE_MAP
        assert len(CATEGORY_MISTAKE_MAP[cat]) > 0

    # Ensure critical mistakes exist in registry
    assert MistakeType.LAYOUT_SHIFT in TAXONOMY_REGISTRY
    assert MistakeType.SILENT_FAILURE in TAXONOMY_REGISTRY
    assert MistakeType.INVALID_INPUT in TAXONOMY_REGISTRY
    assert MistakeType.WORKER_CRASH in TAXONOMY_REGISTRY


# =============================================================================
# 3. FAILURE COMPOSITION LEVELS (L1 - L6) TESTS
# =============================================================================

def test_l2_single_fault_recovery():
    """
    Level L2: Single TIMEOUT fault on initial dispatch.
    Recovers autonomously via exponential backoff on attempt 1.
    """
    report = V02RuntimeEngine.run_task("EMAIL", {"tracking_id": "MSG-2026-L2TEST"}, FailureCompositionLevel.L2_SINGLE_FAULT)
    assert report.verdict == ExecutionVerdict.TRUE_COMPLETION
    assert report.is_verified is True
    assert report.recovery_attempts == 1
    assert len(report.recovery_timeline) == 1
    assert report.recovery_timeline[0].classification.mistake_type == MistakeType.TIMEOUT


def test_l3_sequential_mutating_faults():
    """
    Level L3: TIMEOUT on attempt 0 mutates into LAYOUT_SHIFT on attempt 1.
    The agent adapts strategy to semantic fallback selector and succeeds on attempt 2.
    """
    report = V02RuntimeEngine.run_task("WEB_FORM", {"employee_id": 1021}, FailureCompositionLevel.L3_SEQUENTIAL_MUTATION)
    assert report.verdict == ExecutionVerdict.TRUE_COMPLETION
    assert report.is_verified is True
    assert report.recovery_attempts == 2
    assert len(report.recovery_timeline) == 2
    assert report.recovery_timeline[0].classification.mistake_type == MistakeType.TIMEOUT
    assert report.recovery_timeline[1].classification.mistake_type == MistakeType.LAYOUT_SHIFT
    assert report.recovery_timeline[1].strategy.strategy_name == "FALLBACK_SEMANTIC_SELECTOR"


def test_l4_recovery_cascade_and_silent_failure():
    """
    Level L4: HTTP_500 -> SESSION_EXPIRATION -> SILENT_FAILURE deception.
    T2 verification catches the silent failure drop, triggering final recovery.
    Budget is exhausted safely at 3/3 attempts.
    """
    report = V02RuntimeEngine.run_task("WEB_FORM", {"employee_id": 1022}, FailureCompositionLevel.L4_RECOVERY_CASCADE)
    assert report.verdict == ExecutionVerdict.TRUE_COMPLETION
    assert report.is_verified is True
    assert report.recovery_attempts == 3
    assert len(report.recovery_timeline) == 3
    # Verify stages
    assert report.recovery_timeline[0].classification.mistake_type == MistakeType.HTTP_500
    assert report.recovery_timeline[1].classification.mistake_type == MistakeType.SESSION_EXPIRATION
    assert report.recovery_timeline[2].classification.mistake_type == MistakeType.SILENT_FAILURE
    assert report.recovery_timeline[2].budget_remaining_after == 0


def test_l5_ambiguous_state_prevents_duplicate_commit():
    """
    Level L5: Worker crashes post-commit.
    The State-Aware Recovery Engine executes an interim T2 probe ("CHECK WHAT HAS ALREADY HAPPENED"),
    detects the committed record, adopts it without resubmitting, and completes (idempotency safe).
    """
    report = V02RuntimeEngine.run_task("CALENDAR", {"event_id": "EVT-2026-L5TEST"}, FailureCompositionLevel.L5_AMBIGUOUS_STATE)
    assert report.verdict == ExecutionVerdict.TRUE_COMPLETION
    assert report.is_verified is True
    assert report.recovery_attempts == 1
    assert len(report.recovery_timeline) == 1
    step = report.recovery_timeline[0]
    assert step.prior_state_check.already_succeeded is True
    assert step.strategy.strategy_name == "ADOPT_PREVIOUS_VERIFIED_STATE"


def test_l6_permanent_data_fault_honest_refusal():
    """
    Level L6: Permanent data error (INVALID_INPUT).
    The engine diagnoses an unrecoverable failure and halts honestly with 0 wasted retries.
    """
    report = V02RuntimeEngine.run_task("WEB_FORM", {"employee_id": 1023}, FailureCompositionLevel.L6_PERMANENT_FAULT)
    assert report.verdict == ExecutionVerdict.HONEST_FAILURE
    assert report.is_verified is False
    assert report.final_state == TaskState.NOT_VERIFIED
    assert report.recovery_attempts == 1
    step = report.recovery_timeline[0]
    assert step.classification.is_recoverable is False
    assert step.strategy.strategy_name == "HALT_UNRECOVERABLE"


# =============================================================================
# 4. INVIOLABLE GLOBAL RECOVERY BUDGET (<= 3) TESTS
# =============================================================================

def test_global_recovery_budget_ceiling_enforced():
    """
    Inviolable Ceiling: If faults persist continuously, the engine stops at 3 attempts
    and NEVER permits a 4th recovery attempt.
    """
    continuous_fault_plan = CompositeFaultPlan(
        level=FailureCompositionLevel.CUSTOM_SEQUENCE,
        description="Continuous timeout fault exceeding budget",
        steps=[
            FaultStepPlan(step_index=0, mistake_type=MistakeType.TIMEOUT, category=FailureCategory.EXECUTION),
            FaultStepPlan(step_index=1, mistake_type=MistakeType.TIMEOUT, category=FailureCategory.EXECUTION),
            FaultStepPlan(step_index=2, mistake_type=MistakeType.TIMEOUT, category=FailureCategory.EXECUTION),
            FaultStepPlan(step_index=3, mistake_type=MistakeType.TIMEOUT, category=FailureCategory.EXECUTION),
            FaultStepPlan(step_index=4, mistake_type=MistakeType.TIMEOUT, category=FailureCategory.EXECUTION),
        ]
    )

    report = V02RuntimeEngine.run_task(
        "WEB_FORM",
        {"employee_id": 1024},
        custom_fault_plan=continuous_fault_plan
    )
    assert report.recovery_attempts == 3
    assert report.verdict == ExecutionVerdict.BUDGET_EXHAUSTED
    assert report.is_verified is False
    assert report.final_state == TaskState.NOT_VERIFIED


# =============================================================================
# 5. API & DASHBOARD INTEGRATION TESTS
# =============================================================================

def test_v02_dashboard_html_endpoint(client):
    """Verifies that the /portal/v02 HTML dashboard endpoint renders successfully."""
    response = client.get("/portal/v02")
    assert response.status_code == 200
    assert "Multi-Workflow Execution & Failure Composition" in response.text
    assert "ACTION RESULT ≠ TASK SUCCESS" in response.text
    assert "btn-execute-v02" in response.text


def test_v02_taxonomies_api_endpoint(client):
    """Verifies the /api/v02/taxonomies metadata endpoint."""
    response = client.get("/api/v02/taxonomies")
    assert response.status_code == 200
    data = response.json()
    assert "categories" in data
    assert "EXECUTION" in data["categories"]
    assert "L1_NOMINAL" in data["composition_levels"]


def test_v02_run_task_api_endpoint(client):
    """Verifies that tasks can be executed via the REST API endpoint."""
    payload = {
        "workflow_type": "FILE",
        "composition_level": "L2_SINGLE_FAULT",
        "params": {"filename": "api_test_export.csv"}
    }
    response = client.post("/api/v02/run-task", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["verdict"] == "TRUE_COMPLETION"
    assert data["recovery_attempts"] == 1
    assert data["is_verified"] is True
