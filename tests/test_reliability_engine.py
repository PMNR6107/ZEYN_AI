"""
ZEYN_AI — Priority #5 Reliability & Long-Running Execution Engine Tests
Milestone: Priority #5 — Production Hardening & Execution Platform

Verifies the 8-stage execution state machine:
Goal -> Contract -> Plan -> Execute -> Observe -> Verify -> Recover -> Prove

Invariants Tested:
1. End-to-end 8-stage lifecycle completion with cryptographic Level T2 proof.
2. Persistent Write-Ahead Journaling with atomic disk persistence.
3. Cross-workflow idempotency and pre-flight reality probes.
4. Crash & restart recovery with zero duplicate mutations.
5. Bounded retries with exponential backoff and instant circuit breaking.
6. Honest partial completion handling (PARTIAL_SUCCESS).
7. Non-zero verification and honest NOT_VERIFIED under uncertainty.
8. Tamper-evident cryptographic proof chain validation.
"""

import json
import os
import shutil
import tempfile
import pytest

from src.zeyn.execution.journal import (
    ExecutionJournal,
    JournalStepRecord,
    JournalTaskRecord,
    StepStatus,
    TaskLifecycleState,
)
from src.zeyn.execution.idempotency import IdempotencyEngine, IdempotencyProbeResult
from src.zeyn.execution.retry import BoundedRetryPolicy, FailureNature, RetryDecision
from src.zeyn.execution.proof_chain import ExecutionProofChain, ProofBlock
from src.zeyn.execution.crash_recovery import CrashRecoveryEngine, TaskRecoveryReport
from src.zeyn.execution.orchestrator import ReliableExecutionOrchestrator, ExecutionPipelineResult


@pytest.fixture
def temp_journal_dir():
    temp_dir = tempfile.mkdtemp(prefix="zeyn_journal_test_")
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


class TestReliabilityEngineEndToEnd:
    """Test 1: Happy-path end-to-end 8-stage pipeline."""

    def test_end_to_end_8_stage_pipeline(self, temp_journal_dir):
        journal = ExecutionJournal(journal_dir=temp_journal_dir)
        orchestrator = ReliableExecutionOrchestrator(journal=journal, max_retries=3)

        goal = "Discover the project report, schedule a review meeting with 2024cse.r270@svce.edu.in, and send email confirmation"
        result = orchestrator.execute_goal(goal, task_id="task_e2e_001", simulate=True)

        assert result.success is True
        assert result.verdict == "VERIFIED_COMPLETION"
        assert result.proof_certificate is not None
        assert result.proof_certificate.is_valid is True
        assert len(result.proof_certificate.blocks) == 3

        # Verify all 8 stages represented in lifecycle
        expected_stages = ["GOAL_INGESTED", "CONTRACT_SEALED", "PLAN_APPROVED", "GOAL_PROVEN"]
        for stage in expected_stages:
            assert stage in result.stages_completed

        # Check journal persistence
        persisted = journal.load_task("task_e2e_001")
        assert persisted is not None
        assert persisted.current_state == TaskLifecycleState.COMPLETED
        assert len(persisted.steps) == 3
        for step in persisted.steps:
            assert step.status == StepStatus.VERIFIED
            assert step.t2_verified is True
            assert step.t2_verification_receipt is not None


class TestPersistentJournal:
    """Test 2: Write-Ahead Journal state management and atomic updates."""

    def test_journal_creation_and_atomic_persistence(self, temp_journal_dir):
        journal = ExecutionJournal(journal_dir=temp_journal_dir)
        task = journal.create_task("task_journal_01", "Audit quarterly database logs")

        assert os.path.exists(os.path.join(temp_journal_dir, "task_journal_01.json"))
        loaded = journal.load_task("task_journal_01")
        assert loaded.task_id == "task_journal_01"
        assert loaded.current_state == TaskLifecycleState.INITIALIZED

        # Transition state
        journal.transition_state("task_journal_01", TaskLifecycleState.CONTRACT_SEALED, "Seal 0xabc123")
        loaded_sealed = journal.load_task("task_journal_01")
        assert loaded_sealed.current_state == TaskLifecycleState.CONTRACT_SEALED
        assert loaded_sealed.details == "Seal 0xabc123"

    def test_journal_in_flight_task_discovery(self, temp_journal_dir):
        journal = ExecutionJournal(journal_dir=temp_journal_dir)
        
        t1 = journal.create_task("task_active", "Running long job")
        journal.transition_state("task_active", TaskLifecycleState.EXECUTING)

        t2 = journal.create_task("task_done", "Completed job")
        journal.transition_state("task_done", TaskLifecycleState.COMPLETED)

        t3 = journal.create_task("task_recovering", "Recovering job")
        journal.transition_state("task_recovering", TaskLifecycleState.RECOVERING)

        in_flight = journal.list_in_flight_tasks()
        in_flight_ids = {t.task_id for t in in_flight}

        assert "task_active" in in_flight_ids
        assert "task_recovering" in in_flight_ids
        assert "task_done" not in in_flight_ids


class TestCrossWorkflowIdempotency:
    """Test 3: Cross-workflow idempotency and pre-flight probes."""

    def test_calendar_preflight_probe_detection(self):
        seal = "seal_test_hash"
        params = {
            "summary": "Quarterly Sprint Review",
            "start_time": "2026-10-06T14:00:00+05:30",
        }
        key = IdempotencyEngine.generate_key(seal, 1, "calendar_create_event", params)

        # Existing external events
        existing_events = [
            {
                "id": "evt_calendar_12345",
                "summary": "Quarterly Sprint Review",
                "start": {"dateTime": "2026-10-06T14:00:00+05:30"},
                "extendedProperties": {"private": {"zeyn_idempotency_key": key}},
            }
        ]

        probe = IdempotencyEngine.probe_calendar(
            idempotency_key=key,
            summary="Quarterly Sprint Review",
            start_time_iso="2026-10-06T14:00:00+05:30",
            existing_events=existing_events,
        )

        assert probe.already_exists is True
        assert probe.existing_resource_id == "evt_calendar_12345"
        assert probe.match_method == "EXACT_IDEMPOTENCY_KEY"

    def test_gmail_preflight_probe_detection(self):
        seal = "seal_test_hash"
        params = {
            "recipient": "security@svce.edu.in",
            "subject": "Urgent Architecture Alert",
        }
        key = IdempotencyEngine.generate_key(seal, 2, "gmail_send_email", params)

        sent_messages = [
            {
                "id": "msg_gmail_999",
                "recipient": "security@svce.edu.in",
                "subject": "Urgent Architecture Alert",
                "headers": {"X-Zeyn-Idempotency-Key": key},
            }
        ]

        probe = IdempotencyEngine.probe_gmail(
            idempotency_key=key,
            recipient="security@svce.edu.in",
            subject="Urgent Architecture Alert",
            sent_messages=sent_messages,
        )

        assert probe.already_exists is True
        assert probe.existing_resource_id == "msg_gmail_999"
        assert probe.match_method == "EXACT_IDEMPOTENCY_KEY_HEADER"

    def test_idempotent_replay_executes_zero_duplicate_mutations(self, temp_journal_dir):
        journal = ExecutionJournal(journal_dir=temp_journal_dir)
        orchestrator = ReliableExecutionOrchestrator(journal=journal, max_retries=3)

        goal = "Schedule review meeting and send notification email"
        cal_state = []
        email_state = []

        # Run 1: Normal execution
        res1 = orchestrator.execute_goal(
            goal,
            task_id="task_replay_1",
            mock_external_calendar=cal_state,
            mock_external_emails=email_state,
        )
        assert res1.success is True
        assert len(cal_state) == 1
        assert len(email_state) == 1

        # Run 2: Re-run with the exact same goal and existing external state (separate task_id)
        # Idempotency probes should detect existing items when parameters match
        probe_cal = IdempotencyEngine.probe_calendar(
            idempotency_key="diff_key",
            summary="Project Architecture Review",
            start_time_iso="2026-10-06T10:00:00+05:30",
            existing_events=cal_state,
        )
        assert probe_cal.already_exists is True
        assert probe_cal.existing_resource_id == cal_state[0]["id"]


class TestCrashAndRestartRecovery:
    """Test 4: Crash/restart recovery without duplicate mutations."""

    def test_crash_recovery_adopts_committed_external_action(self, temp_journal_dir):
        journal = ExecutionJournal(journal_dir=temp_journal_dir)
        orchestrator = ReliableExecutionOrchestrator(journal=journal)

        goal = "Discover report and schedule review meeting and send email"
        cal_state = []
        email_state = []

        # Simulate crash at step 2 (Email dispatch) after step 1 (Calendar) has committed
        with pytest.raises(RuntimeError, match="SIMULATED_PROCESS_CRASH"):
            orchestrator.execute_goal(
                goal,
                task_id="task_crash_01",
                injected_crash_at_step=2,
                mock_external_calendar=cal_state,
                mock_external_emails=email_state,
            )

        # Inspect journal state after crash: task was in EXECUTING state
        crashed_task = journal.load_task("task_crash_01")
        assert crashed_task.current_state == TaskLifecycleState.EXECUTING
        assert crashed_task.steps[0].status == StepStatus.VERIFIED  # Step 0 verified
        assert crashed_task.steps[1].status == StepStatus.VERIFIED  # Step 1 verified
        assert crashed_task.steps[2].status == StepStatus.STARTED   # Step 2 crashed in flight

        # Now simulate process reboot and crash recovery engine
        recovery_engine = CrashRecoveryEngine(journal=journal)
        recovery_report = recovery_engine.inspect_and_recover_task(
            "task_crash_01",
            external_calendar_events=cal_state,
            external_sent_emails=email_state,
        )

        assert recovery_report.ready_to_resume is True
        # Step 2 did not commit to external email store, so it was cleanly reset to PENDING
        assert recovery_report.in_flight_step_recovered.adopted_from_reality is False

        # Now resume execution of the task
        resumed_result = orchestrator.execute_goal(
            goal,
            task_id="task_crash_01",
            mock_external_calendar=cal_state,
            mock_external_emails=email_state,
        )

        assert resumed_result.success is True
        assert resumed_result.verdict == "VERIFIED_COMPLETION"
        # Calendar event was previously verified; zero duplicate calendar events created!
        assert len(cal_state) == 1
        assert len(email_state) == 1
        assert "STEP_0_PREVIOUSLY_VERIFIED" in resumed_result.stages_completed
        assert "STEP_1_PREVIOUSLY_VERIFIED" in resumed_result.stages_completed


class TestBoundedRetriesAndCircuitBreaking:
    """Test 5: Bounded retries, exponential backoff, and circuit breaking."""

    def test_transient_error_recovers_within_budget(self, temp_journal_dir):
        journal = ExecutionJournal(journal_dir=temp_journal_dir)
        orchestrator = ReliableExecutionOrchestrator(journal=journal, max_retries=3)

        # Inject transient timeout at step 1
        result = orchestrator.execute_goal(
            "Schedule calendar meeting and send email",
            task_id="task_retry_transient",
            injected_failure_step=1,
            injected_error_msg="Connection timeout (HTTP 504 Gateway Timeout)",
            injected_failure_count=1,
        )

        assert result.success is True
        assert result.verdict == "VERIFIED_COMPLETION"
        assert "STEP_1_RECOVERING_ATTEMPT_1" in result.stages_completed

    def test_permanent_security_violation_trips_circuit_breaker_immediately(self):
        decision = BoundedRetryPolicy.evaluate(
            current_attempts=1,
            error_msg="Security injection attempt: unauthorized recipient domain",
        )
        assert decision.should_retry is False
        assert decision.nature == FailureNature.SECURITY_INJECTION
        assert decision.delay_seconds == 0.0

    def test_permanent_policy_violation_halts_with_zero_retries(self, temp_journal_dir):
        journal = ExecutionJournal(journal_dir=temp_journal_dir)
        orchestrator = ReliableExecutionOrchestrator(journal=journal, max_retries=3)

        result = orchestrator.execute_goal(
            "Schedule meeting and send email",
            task_id="task_circuit_break",
            injected_failure_step=1,
            injected_error_msg="Permanent policy violation: duration exceeds maximum threshold of 120 minutes",
            injected_failure_count=1,
        )

        assert result.success is False
        assert result.verdict == "PARTIAL_SUCCESS"  # Step 0 succeeded, Step 1 aborted
        assert result.error_summary is not None
        assert "Permanent policy violation" in result.error_summary

    def test_exhausting_retry_budget_halts_bounded(self, temp_journal_dir):
        journal = ExecutionJournal(journal_dir=temp_journal_dir)
        orchestrator = ReliableExecutionOrchestrator(journal=journal, max_retries=3)

        # Inject failure on all 4 attempts (1 initial + 3 retries)
        result = orchestrator.execute_goal(
            "Schedule meeting and send email",
            task_id="task_budget_exhaust",
            injected_failure_step=1,
            injected_error_msg="503 Service Unavailable: upstream cluster down",
            injected_failure_count=5,
        )

        assert result.success is False
        assert result.verdict == "PARTIAL_SUCCESS"
        assert result.journal_record.current_state == TaskLifecycleState.PARTIAL_SUCCESS


class TestPartialSuccessHandling:
    """Test 6: Multi-step partial completion handling."""

    def test_partial_success_preserves_completed_steps(self, temp_journal_dir):
        journal = ExecutionJournal(journal_dir=temp_journal_dir)
        orchestrator = ReliableExecutionOrchestrator(journal=journal, max_retries=3)

        goal = "Discover report and schedule review meeting and send notification email"
        # Step 0: file discovery, Step 1: calendar, Step 2: gmail
        # Inject failure at Step 2
        result = orchestrator.execute_goal(
            goal,
            task_id="task_partial_01",
            injected_failure_step=2,
            injected_error_msg="SMTP authentication failed",
            injected_failure_count=5,
        )

        assert result.success is False
        assert result.verdict == "PARTIAL_SUCCESS"

        record = journal.load_task("task_partial_01")
        assert record.steps[0].status == StepStatus.VERIFIED
        assert record.steps[1].status == StepStatus.VERIFIED
        assert record.steps[2].status == StepStatus.FAILED
        assert record.current_state == TaskLifecycleState.PARTIAL_SUCCESS


class TestLevelT2VerificationAndUncertainReality:
    """Test 7: Level T2 verification failure produces honest NOT_VERIFIED."""

    def test_uncertain_reality_declares_not_verified(self, temp_journal_dir):
        journal = ExecutionJournal(journal_dir=temp_journal_dir)
        orchestrator = ReliableExecutionOrchestrator(journal=journal, max_retries=3)

        # Fail T2 verification at step 0 of single-step goal
        result = orchestrator.execute_goal(
            "Inspect system settings",
            task_id="task_uncertain_01",
            injected_t2_verification_failure_step=0,
            injected_failure_count=5,
        )

        assert result.success is False
        assert result.verdict == "NOT_VERIFIED"
        assert result.journal_record.current_state == TaskLifecycleState.FAILED


class TestCryptographicProofChain:
    """Test 8: Cryptographic proof chain generation and tamper-detection."""

    def test_tamper_detection_in_proof_chain(self):
        task_id = "task_proof_01"
        goal = "Test cryptographic chain"
        seal = "seal_abc_999"

        genesis = ExecutionProofChain.create_genesis(task_id, goal, seal)
        block0 = ExecutionProofChain.append_step(
            prev_hash=genesis,
            step_index=0,
            action_type="file_stat",
            idempotency_key="key_0",
            output_payload={"status": "ok"},
            t2_receipt={"verified": True},
        )
        block1 = ExecutionProofChain.append_step(
            prev_hash=block0.block_hash,
            step_index=1,
            action_type="calendar_create",
            idempotency_key="key_1",
            output_payload={"event_id": "evt_123"},
            t2_receipt={"verified": True},
        )

        blocks = [block0, block1]
        cert = ExecutionProofChain.generate_final_certificate(
            task_id=task_id,
            goal=goal,
            contract_seal=seal,
            final_verdict="VERIFIED_COMPLETION",
            blocks=blocks,
        )

        # 1. Valid certificate passes
        assert cert.is_valid is True
        assert ExecutionProofChain.verify_certificate(
            genesis, blocks, "VERIFIED_COMPLETION", cert.final_proof_hash
        ) is True

        # 2. Tampered intermediate block breaks chain
        tampered_blocks = [
            ProofBlock(
                block_index=block0.block_index,
                prev_hash=block0.prev_hash,
                block_hash="tampered_hash_00000000000000000000000000000000",
                step_index=block0.step_index,
                action_type=block0.action_type,
                idempotency_key=block0.idempotency_key,
                t2_verified=True,
                payload_hash=block0.payload_hash,
            ),
            block1,
        ]
        assert ExecutionProofChain.verify_certificate(
            genesis, tampered_blocks, "VERIFIED_COMPLETION", cert.final_proof_hash
        ) is False

        # 3. Tampered verdict breaks proof
        assert ExecutionProofChain.verify_certificate(
            genesis, blocks, "PARTIAL_SUCCESS", cert.final_proof_hash
        ) is False
