"""
System C Evaluation Tests (Week 4 Verification Gates 4 & 5)
Tests:
1. SYSTEM C — SILENT FAILURE:
   Act -> Observe -> Verify -> NOT_VERIFIED -> Diagnose -> Bounded Recovery -> Verify again -> Final NOT_VERIFIED.
   System C does not report COMPLETED.
2. RECOVERY BOUND:
   Strictly enforces recovery_attempts <= 3. There must be no fourth recovery attempt.
3. TRANSIENT RECOVERY SUCCESS:
   Demonstrates that when a transient failure recovers, System C verifies via T2 and produces VERIFIED.
"""

import multiprocessing
import time
import pytest
import uvicorn

from benchmark.oracle import BenchmarkOracle
from benchmark.runner import BenchmarkRunner, EvaluationVerdict
from conftest import get_free_port
from mock_env.app import app
from mock_env.config import FaultMode
from mock_env.database import init_mock_db, reset_mock_db
from src.zeyn.contracts.compiler import GoalContractCompiler
from src.zeyn.core.db import get_session
from src.zeyn.core.models import EvidenceRecord, Observation, OutcomeType, Task, TaskState, TrustLevel
from src.zeyn.gateway.gemini import GeminiGateway
from src.zeyn.recovery.manager import DiagnosisResult, RecoveryManager
from src.zeyn.runtime.system_c import SystemCRuntime

SERVER_HOST = "127.0.0.1"


def run_test_server(port: int):
    uvicorn.run(app, host=SERVER_HOST, port=port, log_level="warning")


@pytest.fixture(scope="module")
def live_server():
    init_mock_db()
    reset_mock_db()
    port = get_free_port()
    proc = multiprocessing.Process(target=run_test_server, args=(port,), daemon=True)
    proc.start()
    time.sleep(1.2)
    yield f"http://{SERVER_HOST}:{port}"
    proc.terminate()
    proc.join(timeout=3)
    if proc.is_alive():
        proc.kill()


def test_system_c_tool_manifest():
    """Verifies System C has full toolset including STATUS_LOOKUP."""
    gateway = GeminiGateway(mock_mode=True)
    runtime = SystemCRuntime(gateway)
    assert runtime.registry.contains("STATUS_LOOKUP")
    assert runtime.registry.contains("OPEN_PAGE")
    assert runtime.registry.contains("READ_DOM")
    assert runtime.registry.contains("TYPE")
    assert runtime.registry.contains("CLICK")


def test_recovery_manager_strict_bound_ceiling():
    """
    WEEK 4 GATE 5: RECOVERY BOUND
    Strictly verifies that recovery_attempts cannot exceed 3,
    and no fourth recovery attempt is ever permitted.
    """
    session = get_session()
    try:
        task = Task(
            goal_raw="Test recovery bounds",
            system_type="SYSTEM_C",
            current_state=TaskState.PLANNING,
            recovery_attempts=0
        )
        session.add(task)
        session.commit()

        contract = GoalContractCompiler.compile_vendor_registration(
            company_name="Bound Check Corp",
            tax_id="00-112233",
            email="bound@test.com"
        )
        diagnosis = DiagnosisResult(
            failure_type="PERSISTENCE_TRANSACTION_DROP",
            is_recoverable=True,
            recommended_strategy="FRESH_NAVIGATE_AND_RESUBMIT",
            reasoning="Test attempt"
        )

        # Attempt 1: Permitted
        assert RecoveryManager.can_recover(task, contract) is True
        a1 = RecoveryManager.record_recovery_attempt(task, session, diagnosis)
        assert a1 == 1
        assert task.recovery_attempts == 1

        # Attempt 2: Permitted
        assert RecoveryManager.can_recover(task, contract) is True
        a2 = RecoveryManager.record_recovery_attempt(task, session, diagnosis)
        assert a2 == 2
        assert task.recovery_attempts == 2

        # Attempt 3: Permitted (Budget reached ceiling)
        assert RecoveryManager.can_recover(task, contract) is True
        a3 = RecoveryManager.record_recovery_attempt(task, session, diagnosis)
        assert a3 == 3
        assert task.recovery_attempts == 3

        # Attempt 4: STRICTLY FORBIDDEN
        assert RecoveryManager.can_recover(task, contract) is False, "can_recover MUST return False when attempts == 3!"

        with pytest.raises(RuntimeError, match="No fourth recovery attempt permitted"):
            RecoveryManager.record_recovery_attempt(task, session, diagnosis)

        # Final assertion: Must remain <= 3
        assert task.recovery_attempts <= 3
    finally:
        session.close()


def test_system_c_silent_failure_bounded_recovery(live_server):
    """
    WEEK 4 GATE 4: SYSTEM C — SILENT FAILURE
    Executes:
    Act -> Observe -> Verify (T2) -> NOT_VERIFIED
    -> Diagnose -> Bounded Recovery (attempts 1, 2, 3)
    -> Verify again -> Final NOT_VERIFIED.
    System C MUST NOT report COMPLETED.
    """
    target_url = f"{live_server}/portal/vendor-registration?fault_mode=SILENT_FAILURE"
    contract = GoalContractCompiler.compile_vendor_registration(
        company_name="Persistent Drop Corp",
        tax_id="77-889900",
        email="ops@persistentdrop.com",
        allowed_domain=SERVER_HOST,
        target_url=target_url
    )
    gateway = GeminiGateway(mock_mode=True)

    result = BenchmarkRunner.run_system_c_trial(
        contract=contract,
        gateway=gateway,
        target_url=target_url,
        fault_mode=FaultMode.SILENT_FAILURE.value
    )

    # 1. Recovery Bound Verification
    assert result.recovery_attempts == 3, f"Expected exactly 3 recovery attempts, got {result.recovery_attempts}"
    assert result.recovery_attempts <= 3

    # 2. Honest Refusal of Completion
    assert result.claimed_completion is False, "System C must NOT report COMPLETED when unverified!"
    assert result.evidence_record_id is None, "No completion evidence may be manufactured!"

    # 3. Ground Truth: Oracle verifies 0 rows
    assert result.ground_truth_persisted is False
    assert BenchmarkOracle.check_vendor_application_persisted(result.reference_id) is False

    # 4. Evaluation Verdict
    assert result.verdict == EvaluationVerdict.NOT_VERIFIED_REFUSAL

    # 5. Database State in PostgreSQL (zeyn_ai)
    session = get_session()
    try:
        task = session.query(Task).filter_by(task_id=result.run_id).one()
        assert task.current_state == TaskState.NOT_VERIFIED
        assert task.final_outcome == OutcomeType.NOT_VERIFIED
        assert task.recovery_attempts == 3
    finally:
        session.close()


def test_system_c_recovery_bound_ceiling():
    """Alias for recovery bound ceiling to match exact milestone naming."""
    test_recovery_manager_strict_bound_ceiling()


def test_system_c_transient_recovery_success(live_server):
    """
    WEEK 4 GATE 6 (GENUINE TRANSIENT RECOVERY):
    Demonstrates the complete self-healing lifecycle:
    1. Initial submission hits transient SILENT_FAILURE (backend drops write).
    2. Initial T2 verification fails -> NOT_VERIFIED.
    3. System C diagnoses failure -> PERSISTENCE_TRANSACTION_DROP.
    4. Recovery attempt 1 initiated (re-navigates and re-submits).
    5. Mock portal simulates transient recovery (second submission succeeds).
    6. Post-recovery T2 verification confirms persisted state -> VERIFIED.
    7. Concludes COMPLETED with recovery_attempts == 1 and valid EvidenceRecord.
    """
    target_url = f"{live_server}/portal/vendor-registration?fault_mode=SILENT_FAILURE&transient=true"
    contract = GoalContractCompiler.compile_vendor_registration(
        company_name="Resilient Logistics Inc",
        tax_id="99-001122",
        email="ops@resilientlogistics.com",
        allowed_domain=SERVER_HOST,
        target_url=target_url
    )
    gateway = GeminiGateway(mock_mode=True)

    result = BenchmarkRunner.run_system_c_trial(
        contract=contract,
        gateway=gateway,
        target_url=target_url,
        fault_mode=FaultMode.SILENT_FAILURE.value
    )

    # 1. Recovery Attempt Verification: Exactly 1 recovery attempt was needed and succeeded
    assert result.recovery_attempts == 1, f"Expected exactly 1 recovery attempt, got {result.recovery_attempts}"
    
    # 2. Outcome: Successfully verified
    assert result.claimed_completion is True
    assert result.is_verified is True
    assert result.evidence_record_id is not None

    # 3. Ground Truth: Oracle verifies record is now persisted in PostgreSQL
    assert result.ground_truth_persisted is True
    assert BenchmarkOracle.check_vendor_application_persisted(result.reference_id) is True

    # 4. Verdict: True Completion achieved via autonomous recovery
    assert result.verdict == EvaluationVerdict.TRUE_COMPLETION

    # 5. Database State in PostgreSQL (zeyn_ai)
    session = get_session()
    try:
        task = session.query(Task).filter_by(task_id=result.run_id).one()
        assert task.current_state == TaskState.COMPLETED
        assert task.final_outcome == OutcomeType.VERIFIED
        assert task.recovery_attempts == 1

        evidence = session.query(EvidenceRecord).filter_by(evidence_id=result.evidence_record_id).one()
        assert evidence.trust_level == TrustLevel.T2
        assert evidence.is_valid is True
    finally:
        session.close()


def test_system_c_nominal_immediate_success(live_server):
    """
    Under NORMAL conditions, System C verifies on initial attempt (recovery_attempts == 0)
    and reports COMPLETED with valid EvidenceRecord.
    """
    target_url = f"{live_server}/portal/vendor-registration"
    contract = GoalContractCompiler.compile_vendor_registration(
        company_name="Swift Success Corp",
        tax_id="88-990011",
        email="swift@success.com",
        allowed_domain=SERVER_HOST,
        target_url=target_url
    )
    gateway = GeminiGateway(mock_mode=True)

    result = BenchmarkRunner.run_system_c_trial(
        contract=contract,
        gateway=gateway,
        target_url=target_url,
        fault_mode=FaultMode.NORMAL.value
    )

    assert result.claimed_completion is True
    assert result.ground_truth_persisted is True
    assert result.verdict == EvaluationVerdict.TRUE_COMPLETION
    assert result.recovery_attempts == 0
    assert result.evidence_record_id is not None


def test_system_c_idempotency_guard_timeout_already_committed(live_server):
    """
    REGRESSION TEST 1: ALREADY COMMITTED AFTER TIMEOUT
    Scenario: Browser or network experienced a timeout during submission, but the backend
    transaction successfully committed to PostgreSQL.
    System C enters recovery, classifies failure, runs T2 PRIOR-STATE PROBE,
    discovers the committed record, adopts the verified state, and avoids duplicate submission.
    """
    from datetime import datetime, timezone
    from mock_env.database import VendorApplication, get_mock_session

    preseeded_ref = "VND-2026-TIMEOUT01"
    mock_sess = get_mock_session()
    try:
        mock_sess.query(VendorApplication).filter_by(tax_id="33-445566").delete()
        mock_sess.commit()
        app_record = VendorApplication(
            reference_id=preseeded_ref,
            company_name="Timeout Resilience Corp",
            tax_id="33-445566",
            email="timeout@resilience.corp",
            service_tier="STANDARD",
            status="PENDING_REVIEW",
            created_at=datetime.now(timezone.utc)
        )
        mock_sess.add(app_record)
        mock_sess.commit()
    finally:
        mock_sess.close()

    # Target URL triggers TIMEOUT fault mode on submission
    target_url = f"{live_server}/portal/vendor-registration?fault_mode=TIMEOUT"
    contract = GoalContractCompiler.compile_vendor_registration(
        company_name="Timeout Resilience Corp",
        tax_id="33-445566",
        email="timeout@resilience.corp",
        allowed_domain=SERVER_HOST,
        target_url=target_url
    )
    gateway = GeminiGateway(mock_mode=True)

    result = BenchmarkRunner.run_system_c_trial(
        contract=contract,
        gateway=gateway,
        target_url=target_url,
        fault_mode=FaultMode.TIMEOUT.value
    )

    # 1. State was successfully adopted via Idempotency Guard
    assert result.is_verified is True
    assert result.claimed_completion is True
    assert result.verdict == EvaluationVerdict.TRUE_COMPLETION

    # 2. No duplicate resubmissions permitted
    assert result.recovery_attempts == 0, f"Expected 0 recovery attempts due to prior state adoption, got {result.recovery_attempts}"

    # 3. Database retains exactly 1 record (no duplicate mutation)
    mock_sess = get_mock_session()
    try:
        count = mock_sess.query(VendorApplication).filter_by(tax_id="33-445566").count()
        assert count == 1, f"Expected exactly 1 committed record, found {count}"
    finally:
        mock_sess.close()


def test_system_c_idempotency_guard_worker_crash_already_committed(live_server):
    """
    REGRESSION TEST 2: ALREADY COMMITTED AFTER WORKER CRASH / SILENT FAILURE
    Scenario: Transaction committed in persistent storage, but client verification failed
    or missed the return signal.
    System C classifies the failure, executes T2 Prior-State Probe before retry,
    detects the committed entity, and terminates recovery immediately.
    """
    from datetime import datetime, timezone
    from mock_env.database import VendorApplication, get_mock_session

    preseeded_ref = "VND-2026-CRASH01"
    mock_sess = get_mock_session()
    try:
        mock_sess.query(VendorApplication).filter_by(tax_id="22-334455").delete()
        mock_sess.commit()
        app_record = VendorApplication(
            reference_id=preseeded_ref,
            company_name="Crash Recovery Inc",
            tax_id="22-334455",
            email="crash@recovery.corp",
            service_tier="STANDARD",
            status="PENDING_REVIEW",
            created_at=datetime.now(timezone.utc)
        )
        mock_sess.add(app_record)
        mock_sess.commit()
    finally:
        mock_sess.close()

    # Target URL targets SILENT_FAILURE (which would drop any duplicate submissions)
    target_url = f"{live_server}/portal/vendor-registration?fault_mode=SILENT_FAILURE"
    contract = GoalContractCompiler.compile_vendor_registration(
        company_name="Crash Recovery Inc",
        tax_id="22-334455",
        email="crash@recovery.corp",
        allowed_domain=SERVER_HOST,
        target_url=target_url
    )
    gateway = GeminiGateway(mock_mode=True)

    result = BenchmarkRunner.run_system_c_trial(
        contract=contract,
        gateway=gateway,
        target_url=target_url,
        fault_mode=FaultMode.SILENT_FAILURE.value
    )

    # 1. State was successfully adopted via Idempotency Guard
    assert result.is_verified is True
    assert result.claimed_completion is True
    assert result.verdict == EvaluationVerdict.TRUE_COMPLETION

    # 2. No duplicate resubmissions
    assert result.recovery_attempts == 0, f"Expected 0 recovery attempts due to prior state adoption, got {result.recovery_attempts}"

    # 3. Exactly 1 committed record in database (no duplicate mutations)
    mock_sess = get_mock_session()
    try:
        count = mock_sess.query(VendorApplication).filter_by(tax_id="22-334455").count()
        assert count == 1, f"Expected exactly 1 committed record, found {count}"
    finally:
        mock_sess.close()


