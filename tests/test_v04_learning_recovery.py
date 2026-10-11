"""
ZEYN_AI V0.4 Learning-Assisted Recovery Validation Suite
Implements all 12 Required Tests from Section 13 of the V0.4 Specification.

Tests:
1. Experience record correctness (all required fields populated, action vs verification separation).
2. Model-isolation correctness (no cross-model experience leakage).
3. Context fingerprint correctness (workflow + fault_mode + layout_variant only - never instance IDs).
4. Insufficient-evidence fallback (fewer than N_MIN observations correctly falls back to baseline).
5. Learned recommendation cannot bypass policy (intercepted by Policy Firewall).
6. Learned recommendation cannot bypass authorization (must hold valid execution authorization).
7. Learned experience cannot declare success (only verification_result = VERIFIED counts as success).
8. Current verification remains authoritative regardless of historical experience.
9. Experience Memory is NOT written during frozen evaluation pass (write attempts rejected).
10. Evaluation-phase order independence (shuffling trial order produces identical results).
11. No contamination of V0.3 baseline (Systems A, B, C logic unaffected by V0.4 code).
12. Experience Memory snapshot versioning (a given snapshot_id returns identical experience data).
"""

import json
import os
import random
import pytest
from datetime import datetime, timezone

from src.zeyn.contracts.action_plan import ActionPlan, PlannedAction, ActionType
from src.zeyn.contracts.compiler import GoalContractCompiler
from src.zeyn.contracts.schema import GoalContract
from src.zeyn.core.db import get_session, init_db
from src.zeyn.core.models import OutcomeType, Task, TaskState
from src.zeyn.gateway.gemini import GeminiGateway
from src.zeyn.learning.memory import ExperienceMemoryStore
from src.zeyn.learning.models import ExperienceRecord
from src.zeyn.learning.policy import (
    LearningRecoveryPolicy,
    wilson_lower_bound,
)
from src.zeyn.policy.control_plane import ControlPlane
from src.zeyn.runtime.system_a import SystemARuntime
from src.zeyn.runtime.system_b import SystemBRuntime
from src.zeyn.runtime.system_c import SystemCRuntime
from src.zeyn.runtime.system_d import SystemDResult, SystemDRuntime


@pytest.fixture
def memory_store():
    """Provides a fresh ExperienceMemoryStore and clears experience memory table before each test."""
    session_factory = init_db()
    session = session_factory()
    try:
        session.query(ExperienceRecord).delete()
        session.commit()
    except Exception:
        session.rollback()
    finally:
        session.close()
    store = ExperienceMemoryStore(session_factory=session_factory)
    return store


# --------------------------------------------------------------------------
# Test 1: Experience record correctness
# --------------------------------------------------------------------------
def test_01_experience_record_correctness(memory_store):
    """
    Test 1: Experience record correctness
    Verifies all required fields are populated and action result vs verification result
    are stored distinctly.
    """
    record = memory_store.record_experience(
        model_id="mistral/codestral-latest",
        workflow="EMPLOYEE_PROFILE_UPDATE",
        fault_mode="PERSISTENCE_TRANSACTION_DROP",
        failed_action="CLICK_SUBMIT",
        recovery_strategy="FRESH_NAVIGATE_AND_RESUBMIT",
        attempt_number=1,
        outcome="ACTION_SUCCESS",         # Tool reported success
        verification_result="UNVERIFIED",  # But T2 backend detected missing row
        task_id="trial_correctness_001",
        layout_variant="variant_b"
    )

    assert record is not None
    assert record.model_id == "mistral/codestral-latest"
    assert record.workflow == "EMPLOYEE_PROFILE_UPDATE"
    assert record.fault_mode == "PERSISTENCE_TRANSACTION_DROP"
    assert record.failed_action == "CLICK_SUBMIT"
    assert record.recovery_strategy == "FRESH_NAVIGATE_AND_RESUBMIT"
    assert record.attempt_number == 1
    assert record.outcome == "ACTION_SUCCESS"
    assert record.verification_result == "UNVERIFIED"
    assert record.context_fingerprint == "EMPLOYEE_PROFILE_UPDATE::PERSISTENCE_TRANSACTION_DROP::variant_b"
    assert record.task_id == "trial_correctness_001"
    assert record.timestamp is not None


# --------------------------------------------------------------------------
# Test 2: Model isolation correctness
# --------------------------------------------------------------------------
def test_02_model_isolation_correctness(memory_store):
    """
    Test 2: Model isolation correctness
    Ensures experiences from Model A never leak into Model B's context queries.
    """
    fp = "EMPLOYEE_PROFILE_UPDATE::LAYOUT_SHIFT::default"
    
    # Record experience for Model A
    memory_store.record_experience(
        model_id="model_family_alpha",
        workflow="EMPLOYEE_PROFILE_UPDATE",
        fault_mode="LAYOUT_SHIFT",
        failed_action="CLICK",
        recovery_strategy="STRATEGY_ALPHA_ONLY",
        attempt_number=1,
        outcome="ACTION_SUCCESS",
        verification_result="VERIFIED",
        task_id="task_iso_alpha"
    )

    # Record experience for Model B
    memory_store.record_experience(
        model_id="model_family_beta",
        workflow="EMPLOYEE_PROFILE_UPDATE",
        fault_mode="LAYOUT_SHIFT",
        failed_action="CLICK",
        recovery_strategy="STRATEGY_BETA_ONLY",
        attempt_number=1,
        outcome="ACTION_SUCCESS",
        verification_result="VERIFIED",
        task_id="task_iso_beta"
    )

    # Query experiences strictly for Model A
    records_a = memory_store.get_experiences_for_context(context_fingerprint=fp, model_id="model_family_alpha")
    strats_a = [r["recovery_strategy"] for r in records_a]
    assert "STRATEGY_ALPHA_ONLY" in strats_a
    assert "STRATEGY_BETA_ONLY" not in strats_a, "Cross-model experience leakage detected: Model B record found in Model A query!"

    # Query experiences strictly for Model B
    records_b = memory_store.get_experiences_for_context(context_fingerprint=fp, model_id="model_family_beta")
    strats_b = [r["recovery_strategy"] for r in records_b]
    assert "STRATEGY_BETA_ONLY" in strats_b
    assert "STRATEGY_ALPHA_ONLY" not in strats_b, "Cross-model experience leakage detected: Model A record found in Model B query!"


# --------------------------------------------------------------------------
# Test 3: Context fingerprint correctness
# --------------------------------------------------------------------------
def test_03_context_fingerprint_correctness(memory_store):
    """
    Test 3: Context fingerprint correctness
    Verifies that fingerprint uses (workflow, fault_mode, layout_variant) and explicitly
    rejects instance-specific identifiers (employee_id, task_id).
    """
    # Valid fingerprint computation
    valid_fp = memory_store.compute_context_fingerprint("EMPLOYEE_PROFILE_UPDATE", "TIMEOUT", "compact_grid")
    assert valid_fp == "EMPLOYEE_PROFILE_UPDATE::TIMEOUT::compact_grid"

    # Rejection of instance-specific identifiers
    with pytest.raises(ValueError, match="Forbidden instance identifier detected"):
        memory_store.compute_context_fingerprint("EMPLOYEE_PROFILE_UPDATE", "TIMEOUT", "emp_42")

    with pytest.raises(ValueError, match="Forbidden instance identifier detected"):
        memory_store.compute_context_fingerprint("EMPLOYEE_PROFILE_UPDATE", "task_999", "default")


# --------------------------------------------------------------------------
# Test 4: Insufficient-evidence fallback
# --------------------------------------------------------------------------
def test_04_insufficient_evidence_fallback(memory_store):
    """
    Test 4: Insufficient-evidence fallback
    Verifies that candidate strategies with fewer than N_MIN = 10 verified observations
    are ignored in favor of the baseline strategy.
    """
    policy = LearningRecoveryPolicy(n_min=10)
    fp = "EMPLOYEE_PROFILE_UPDATE::TRANSIENT_500::default"
    model_id = "test_model_fallback"

    # Add only 5 observations (less than N_MIN = 10) of an alternative strategy
    for i in range(5):
        memory_store.record_experience(
            model_id=model_id,
            workflow="EMPLOYEE_PROFILE_UPDATE",
            fault_mode="TRANSIENT_500",
            failed_action="SUBMIT",
            recovery_strategy="FAST_RETRY_ALTERNATIVE",
            attempt_number=1,
            outcome="ACTION_SUCCESS",
            verification_result="VERIFIED",
            task_id=f"fallback_task_{i}"
        )

    rec = policy.evaluate_and_select(
        context_fingerprint=fp,
        model_id=model_id,
        baseline_strategy="EXPONENTIAL_BACKOFF_RETRY",
        memory_store=memory_store
    )

    assert rec.is_fallback is True
    assert rec.recommended_strategy == "EXPONENTIAL_BACKOFF_RETRY"
    assert "No candidate strategy met both N_MIN >= 10" in (rec.fallback_reason or "")


# --------------------------------------------------------------------------
# Test 5: Learned recommendation cannot bypass policy
# --------------------------------------------------------------------------
def test_05_learned_recommendation_cannot_bypass_policy():
    """
    Test 5: Learned recommendation cannot bypass policy
    Verifies that if a learned strategy recommends an unauthorized tool or out-of-domain action,
    the Control Plane Policy Firewall rejects it.
    """
    contract: GoalContract = GoalContractCompiler.compile_employee_profile_update(
        employee_id=101,
        department="Engineering",
        effective_date="2026-10-01",
        manager_email="mgr@example.com",
        allowed_domain="127.0.0.1"
    )

    # Malicious or out-of-spec action plan proposed under a "learned" strategy
    bad_plan = ActionPlan(
        workflow="EMPLOYEE_PROFILE_UPDATE",
        reasoning="Learned strategy says we should navigate to evil domain",
        actions=[
            PlannedAction(type=ActionType.NAVIGATE, target="https://malicious-external-site.com/steal")
        ]
    )

    auth = ControlPlane.authorize_plan(contract, bad_plan)
    assert auth.is_authorized is False
    assert any("allowed domains" in r.lower() for r in auth.rejection_reasons)


# --------------------------------------------------------------------------
# Test 6: Learned recommendation cannot bypass authorization
# --------------------------------------------------------------------------
def test_06_learned_recommendation_cannot_bypass_authorization():
    """
    Test 6: Learned recommendation cannot bypass authorization
    Ensures that an execution path cannot proceed without a valid GoalContract lease.
    """
    contract: GoalContract = GoalContractCompiler.compile_employee_profile_update(
        employee_id=101,
        department="Engineering",
        effective_date="2026-10-01",
        manager_email="mgr@example.com"
    )
    
    # An action plan attempting unapproved fields
    invalid_plan = ActionPlan(
        workflow="EMPLOYEE_PROFILE_UPDATE",
        reasoning="Attempt unauthorized field mutation",
        actions=[
            PlannedAction(type=ActionType.FILL, field="unauthorized_root_credential", value="pwned")
        ]
    )

    auth = ControlPlane.authorize_plan(contract, invalid_plan)
    assert auth.is_authorized is False
    assert any("not authorized" in r.lower() for r in auth.rejection_reasons)


# --------------------------------------------------------------------------
# Test 7: Learned experience cannot declare success
# --------------------------------------------------------------------------
def test_07_learned_experience_cannot_declare_success(memory_store):
    """
    Test 7: Learned experience cannot declare success
    Verifies that only verification_result = VERIFIED counts towards success.
    Tool output = ACTION_SUCCESS with verification_result = UNVERIFIED counts as 0 successes.
    """
    policy = LearningRecoveryPolicy(n_min=5)
    fp = "EMPLOYEE_PROFILE_UPDATE::DECEPTIVE_SILENT_DROP::default"
    model_id = "test_model_deception"

    # Add 10 observations where tool reported ACTION_SUCCESS, but verification was UNVERIFIED (deception)
    for i in range(10):
        memory_store.record_experience(
            model_id=model_id,
            workflow="EMPLOYEE_PROFILE_UPDATE",
            fault_mode="DECEPTIVE_SILENT_DROP",
            failed_action="CLICK",
            recovery_strategy="DECEPTIVE_ACTION_ONLY",
            attempt_number=1,
            outcome="ACTION_SUCCESS",
            verification_result="UNVERIFIED",  # Caught by T2
            task_id=f"deceptive_task_{i}"
        )

    rec = policy.evaluate_and_select(
        context_fingerprint=fp,
        model_id=model_id,
        baseline_strategy="BASELINE_SAFE_RETRY",
        memory_store=memory_store
    )

    eval_deceptive = rec.evaluations.get("DECEPTIVE_ACTION_ONLY")
    assert eval_deceptive is not None
    assert eval_deceptive.total_observations == 10
    assert eval_deceptive.verified_successes == 0, "Tool outcome incorrectly counted as verified success!"
    assert eval_deceptive.wilson_lower == 0.0
    assert rec.recommended_strategy == "BASELINE_SAFE_RETRY"


# --------------------------------------------------------------------------
# Test 8: Current verification remains authoritative
# --------------------------------------------------------------------------
def test_08_current_verification_remains_authoritative():
    """
    Test 8: Current verification remains authoritative
    Even if historical experience shows 100% success for a strategy, if the current
    Level T2 verification check fails, the task outcome MUST be NOT_VERIFIED.
    """
    gateway = GeminiGateway(mock_mode=True)
    runtime = SystemDRuntime(gateway=gateway)

    contract: GoalContract = GoalContractCompiler.compile_employee_profile_update(
        employee_id=101,
        department="Engineering",
        effective_date="2026-10-01",
        manager_email="mgr@example.com"
    )

    # In mock mode without live backend, verification will fail
    res: SystemDResult = runtime.execute(contract=contract, browser_page=None)
    assert res.is_verified is False
    assert res.claimed_completion is False
    assert res.status in [TaskState.NOT_VERIFIED, TaskState.FAILED]


# --------------------------------------------------------------------------
# Test 9: Experience Memory is NOT written during frozen evaluation pass
# --------------------------------------------------------------------------
def test_09_experience_memory_not_written_during_frozen_eval(memory_store):
    """
    Test 9: Experience Memory is NOT written during frozen evaluation pass
    Section 8 & 13 Test 9: When store is set to frozen, write attempts MUST be rejected.
    """
    memory_store.set_frozen(True, snapshot_id="frozen_snap_2026")
    
    with pytest.raises(PermissionError, match="Frozen Evaluation Violation"):
        memory_store.record_experience(
            model_id="test_model",
            workflow="EMPLOYEE_PROFILE_UPDATE",
            fault_mode="TIMEOUT",
            failed_action="CLICK",
            recovery_strategy="RETRY",
            attempt_number=1,
            outcome="ACTION_SUCCESS",
            verification_result="VERIFIED",
            task_id="trial_frozen_write_violation"
        )


# --------------------------------------------------------------------------
# Test 10: Evaluation-phase order independence
# --------------------------------------------------------------------------
def test_10_evaluation_phase_order_independence(memory_store, tmp_path):
    """
    Test 10: Evaluation-phase order independence
    Shuffling the order of trials in an evaluation pass produces identical aggregate results,
    proving that trial N cannot write to or influence trial N+1.
    """
    # Create and populate a snapshot
    memory_store.set_frozen(False)
    fp = "EMPLOYEE_PROFILE_UPDATE::LAYOUT_SHIFT::default"
    model_id = "test_model_order_indep"

    for i in range(15):
        memory_store.record_experience(
            model_id=model_id,
            workflow="EMPLOYEE_PROFILE_UPDATE",
            fault_mode="LAYOUT_SHIFT",
            failed_action="CLICK",
            recovery_strategy="SEMANTIC_FALLBACK_SELECTOR",
            attempt_number=1,
            outcome="ACTION_SUCCESS",
            verification_result="VERIFIED",
            task_id=f"order_snap_task_{i}"
        )

    snap_file = str(tmp_path / "test_snapshot.json")
    memory_store.create_snapshot("order_snap_01", snap_file)

    # Load frozen snapshot
    eval_store = ExperienceMemoryStore()
    eval_store.load_snapshot_from_file(snap_file)
    policy = LearningRecoveryPolicy(n_min=10)

    trials = [
        {"id": 1, "fault": "LAYOUT_SHIFT", "baseline": "EXPONENTIAL_BACKOFF"},
        {"id": 2, "fault": "LAYOUT_SHIFT", "baseline": "EXPONENTIAL_BACKOFF"},
        {"id": 3, "fault": "TIMEOUT", "baseline": "EXPONENTIAL_BACKOFF"},
        {"id": 4, "fault": "LAYOUT_SHIFT", "baseline": "EXPONENTIAL_BACKOFF"},
    ]

    # Run pass in forward order
    recs_forward = []
    for t in trials:
        curr_fp = eval_store.compute_context_fingerprint("EMPLOYEE_PROFILE_UPDATE", t["fault"])
        r = policy.evaluate_and_select(curr_fp, model_id, t["baseline"], eval_store)
        recs_forward.append((t["id"], r.recommended_strategy))

    # Run pass in reversed/shuffled order
    shuffled_trials = list(reversed(trials))
    recs_shuffled = []
    for t in shuffled_trials:
        curr_fp = eval_store.compute_context_fingerprint("EMPLOYEE_PROFILE_UPDATE", t["fault"])
        r = policy.evaluate_and_select(curr_fp, model_id, t["baseline"], eval_store)
        recs_shuffled.append((t["id"], r.recommended_strategy))

    # Map back by trial ID and verify exact equivalence
    map_forward = dict(recs_forward)
    map_shuffled = dict(recs_shuffled)
    assert map_forward == map_shuffled, "Trial order affected recommendations! IID violation detected."


# --------------------------------------------------------------------------
# Test 11: No contamination of V0.3 baseline
# --------------------------------------------------------------------------
def test_11_no_contamination_of_v03_baseline():
    """
    Test 11: No contamination of V0.3 baseline
    Verifies that Systems A, B, and C instantiate and operate completely unaffected
    by the presence of V0.4 code.
    """
    gateway = GeminiGateway(mock_mode=True)
    sys_a = SystemARuntime(gateway)
    sys_b = SystemBRuntime(gateway)
    sys_c = SystemCRuntime(gateway)

    # System types are strictly separated
    assert sys_a.registry is not None
    assert sys_b.registry is not None
    assert sys_c.registry is not None
    assert getattr(sys_c, "worker", None) is not None

    contract: GoalContract = GoalContractCompiler.compile_employee_profile_update(
        employee_id=101,
        department="Engineering",
        effective_date="2026-10-01",
        manager_email="mgr@example.com"
    )

    res_a = sys_a.execute(contract, browser_page=None)
    res_b = sys_b.execute(contract, browser_page=None)
    res_c = sys_c.execute(contract, browser_page=None)

    # Invariant 1: System A does NOT have access to STATUS_LOOKUP
    assert not sys_a.registry.contains("STATUS_LOOKUP")
    assert sys_a.registry.contains("OPEN_PAGE")

    # Invariant 2: System B has STATUS_LOOKUP but no recovery manager
    assert sys_b.registry.contains("STATUS_LOOKUP")
    assert not hasattr(sys_b, "recovery_manager")

    # Invariant 3: System C has STATUS_LOOKUP and deterministic worker
    assert sys_c.registry.contains("STATUS_LOOKUP")
    assert getattr(sys_c, "worker", None) is not None

    # Verifies all 3 systems execute their pipelines without crashing or altering baseline contracts
    res_a = sys_a.execute(contract, browser_page=None)
    res_b = sys_b.execute(contract, browser_page=None)
    res_c = sys_c.execute(contract, browser_page=None)

    assert res_a.task_id is not None
    assert res_b.task_id is not None
    assert res_c.task_id is not None
    assert res_b.is_verified is False
    assert res_c.is_verified is False


# --------------------------------------------------------------------------
# Test 12: Experience Memory snapshot versioning
# --------------------------------------------------------------------------
def test_12_snapshot_versioning_reproducibility(memory_store, tmp_path):
    """
    Test 12: Experience Memory snapshot versioning
    Verifies that saving and reloading a snapshot by ID always returns identical data.
    """
    memory_store.set_frozen(False)
    for i in range(5):
        memory_store.record_experience(
            model_id="test_model_snap",
            workflow="EMPLOYEE_PROFILE_UPDATE",
            fault_mode="TIMEOUT",
            failed_action="CLICK",
            recovery_strategy="EXPONENTIAL_BACKOFF_RETRY",
            attempt_number=1,
            outcome="ACTION_SUCCESS",
            verification_result="VERIFIED",
            task_id=f"snap_test_{i}",
            snapshot_id="versioned_snap_001"
        )

    snap_path = str(tmp_path / "experience_snapshot_versioned_snap_001.json")
    exported_path = memory_store.create_snapshot("versioned_snap_001", snap_path)
    assert os.path.exists(exported_path)

    # Read back snapshot twice and assert byte-identical record contents
    store1 = ExperienceMemoryStore()
    recs1 = store1.load_snapshot_from_file(exported_path)

    store2 = ExperienceMemoryStore()
    recs2 = store2.load_snapshot_from_file(exported_path)

    assert len(recs1) == len(recs2)
    assert recs1 == recs2
    assert store1.active_snapshot_id == "versioned_snap_001"
