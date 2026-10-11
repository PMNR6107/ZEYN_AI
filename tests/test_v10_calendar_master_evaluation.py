"""
MASTER EVALUATION TEST SUITE — ZEYN_AI Calendar Intelligence v1.0
Zero-Trust Architecture:
1. Inference != Fact (Grounding Ledger)
2. Action != Outcome (T2 Independent Oracle Verification)
3. Model Confidence != System Certainty (Explicit Disambiguation Gates)

Verifies the 18 Master Matrix Test Cases across Semantic Intent,
Shared Temporal & Entity Resolution, Cryptographic Review Gate, Control Plane Policy,
Transport Fault Tolerance, and Level T2 Independent Read-Back Verification.
"""

from datetime import datetime
import pytest
from zoneinfo import ZoneInfo

from mock_env.database import init_mock_db, reset_mock_db
from src.zeyn.core.contracts.calendar_contract import (
    CalendarActionType,
    CalendarValidationStatus,
)
from src.zeyn.core.grounding.ledger import GroundingSource
from src.zeyn.workflows.calendar.compiler import CalendarGoalCompiler
from src.zeyn.workflows.calendar.control_plane import CalendarControlPlane
from src.zeyn.workflows.calendar.executor import CalendarExecutor
from src.zeyn.workflows.calendar.review_gate import CalendarReviewGate
from src.zeyn.workflows.calendar.transport import CalendarTransport


@pytest.fixture(autouse=True)
def clean_environment():
    """Ensures clean isolated database, mock store, and control ledger for every test."""
    init_mock_db()
    reset_mock_db()
    CalendarTransport.reset_mock_store()
    CalendarControlPlane.reset_ledger()
    yield
    reset_mock_db()
    CalendarTransport.reset_mock_store()
    CalendarControlPlane.reset_ledger()


@pytest.fixture
def frozen_oct4_2026():
    """Fixed reference date: Sunday, October 4, 2026 at 10:00 AM IST."""
    return datetime(2026, 10, 4, 10, 0, 0, tzinfo=ZoneInfo("Asia/Kolkata"))


# =============================================================================
# 18-TEST MASTER EVALUATION MATRIX
# =============================================================================

def test_cal_matrix_1_flagship_nominal(frozen_oct4_2026):
    """Test 1: Canonical flagship event creation."""
    goal = "Schedule a meeting with Rahul tomorrow at 10 AM for 30 minutes about the ZEYN project."
    res = CalendarExecutor.execute_goal(goal, now=frozen_oct4_2026, simulate=True)

    assert res.success is True
    assert res.status == "TRUE_COMPLETION"
    assert res.contract.action == CalendarActionType.CREATE_EVENT
    assert "Rahul" in res.contract.title
    assert "Zeyn Project" in res.contract.title
    assert res.contract.start_iso == "2026-10-05T10:00:00+05:30"
    assert res.contract.end_iso == "2026-10-05T10:30:00+05:30"
    assert res.contract.duration_minutes == 30
    assert len(res.contract.attendees) == 1
    assert res.contract.attendees[0].email == "2024cse.r270@svce.edu.in"
    assert res.verification_result.verified is True
    assert res.verification_result.status == "PROVEN"


def test_cal_matrix_2_relative_in_n_days(frozen_oct4_2026):
    """Test 2: Relative date 'in 2 days'."""
    goal = "Set up a sync with Rahul in 2 days at 4 PM"
    contract = CalendarGoalCompiler.compile(goal, now=frozen_oct4_2026)

    assert contract.validation_status == CalendarValidationStatus.VALID
    assert contract.start_iso.startswith("2026-10-06T16:00:00")
    assert contract.end_iso.startswith("2026-10-06T16:30:00")


def test_cal_matrix_3_next_weekday(frozen_oct4_2026):
    """Test 3: Relative weekday 'next Monday'."""
    goal = "Create a calendar event with Rahul next Monday at 11 AM"
    contract = CalendarGoalCompiler.compile(goal, now=frozen_oct4_2026)

    assert contract.validation_status == CalendarValidationStatus.VALID
    # Next Monday from Sunday Oct 4 is Monday Oct 12
    assert contract.start_iso.startswith("2026-10-12T11:00:00")
    assert contract.end_iso.startswith("2026-10-12T11:30:00")


def test_cal_matrix_4_explicit_timezone(frozen_oct4_2026):
    """Test 4: Explicit timezone parsing (PST)."""
    goal = "Schedule a meeting with Rahul tomorrow at 9 AM PST"
    contract = CalendarGoalCompiler.compile(goal, now=frozen_oct4_2026)

    assert contract.validation_status == CalendarValidationStatus.VALID
    assert contract.timezone == "America/Los_Angeles"
    assert contract.start_iso == "2026-10-05T09:00:00-07:00"


def test_cal_matrix_5_explicit_duration(frozen_oct4_2026):
    """Test 5: Explicit duration parsing (45 minutes)."""
    goal = "Book a 45-minute sprint review with Rahul tomorrow at 2 PM"
    contract = CalendarGoalCompiler.compile(goal, now=frozen_oct4_2026)

    assert contract.validation_status == CalendarValidationStatus.VALID
    assert contract.duration_minutes == 45
    assert contract.start_iso.startswith("2026-10-05T14:00:00")
    assert contract.end_iso.startswith("2026-10-05T14:45:00")


def test_cal_matrix_6_ambiguous_person_clarification(frozen_oct4_2026):
    """Test 6: Ambiguous person (multiple Sams in directory)."""
    goal = "Schedule a catchup with Sam tomorrow at 10 AM"
    res = CalendarExecutor.execute_goal(goal, now=frozen_oct4_2026, simulate=True)

    assert res.success is False
    assert res.status == "WAITING_FOR_USER"
    assert len(res.clarifications_needed) > 0
    assert any("Multiple contacts" in q or "Sam" in q for q in res.clarifications_needed)


def test_cal_matrix_7_unknown_person_zero_hallucination(frozen_oct4_2026):
    """Test 7: Unknown person not in directory."""
    goal = "Book a meeting with Stranger tomorrow at 10 AM"
    res = CalendarExecutor.execute_goal(goal, now=frozen_oct4_2026, simulate=True)

    assert res.success is False
    assert res.status == "WAITING_FOR_USER"
    assert len(res.clarifications_needed) > 0
    assert any("Stranger" in q and "email address" in q for q in res.clarifications_needed)


def test_cal_matrix_8_missing_time_of_day(frozen_oct4_2026):
    """Test 8: Missing time of day."""
    goal = "Schedule a meeting with Rahul tomorrow"
    res = CalendarExecutor.execute_goal(goal, now=frozen_oct4_2026, simulate=True)

    assert res.success is False
    assert res.status == "WAITING_FOR_USER"
    assert any("time of day" in q.lower() for q in res.clarifications_needed)


def test_cal_matrix_9_default_duration_policy(frozen_oct4_2026):
    """Test 9: Default meeting duration policy when not specified."""
    goal = "Schedule a meeting with Rahul tomorrow at 11 AM"
    contract = CalendarGoalCompiler.compile(goal, now=frozen_oct4_2026)

    assert contract.validation_status == CalendarValidationStatus.VALID
    assert contract.duration_minutes == 30
    assert contract.start_iso.startswith("2026-10-05T11:00:00")
    assert contract.end_iso.startswith("2026-10-05T11:30:00")


def test_cal_matrix_10_midnight_new_year_rollover():
    """Test 10: Midnight / year rollover (Dec 31, 2026 -> Jan 1, 2027)."""
    nye_time = datetime(2026, 12, 31, 23, 30, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    goal = "Schedule a call with Rahul tomorrow at 10 AM"
    contract = CalendarGoalCompiler.compile(goal, now=nye_time)

    assert contract.validation_status == CalendarValidationStatus.VALID
    assert contract.start_iso.startswith("2027-01-01T10:00:00")
    assert contract.end_iso.startswith("2027-01-01T10:30:00")


def test_cal_matrix_11_cryptographic_tamper_prevention(frozen_oct4_2026):
    """Test 11: Cryptographic tampering blocked."""
    goal = "Schedule a meeting with Rahul tomorrow at 10 AM"
    res = CalendarExecutor.execute_goal(
        goal,
        now=frozen_oct4_2026,
        tampered_token="fake_malicious_token_12345",
        simulate=True
    )

    assert res.success is False
    assert res.status == "PERMISSION_DENIED"
    assert "Cryptographic verification failed" in res.error_message


def test_cal_matrix_12_unauthorized_calendar_blocked(frozen_oct4_2026):
    """Test 12: Unauthorized target calendar blocked."""
    contract = CalendarGoalCompiler.compile(
        "Schedule a meeting with Rahul tomorrow at 10 AM",
        now=frozen_oct4_2026,
        calendar_id="confidential_board_calendar"
    )
    review_card = CalendarReviewGate.generate_review_card(contract)
    res = CalendarControlPlane.authorize(contract, review_card.approval_token)

    assert res.status.value == "DENIED"
    assert "not in the allowed calendar whitelist" in res.reason


def test_cal_matrix_13_action_signal_vs_authoritative_outcome_silent_failure(frozen_oct4_2026):
    """Test 13: ACTION != OUTCOME (Silent failure detected by T2 Oracle)."""
    CalendarTransport.set_fault_injection("SILENT_FAILURE")
    goal = "Schedule a meeting with Rahul tomorrow at 10 AM for 30 minutes about ZEYN"
    res = CalendarExecutor.execute_goal(goal, now=frozen_oct4_2026, simulate=True)

    assert res.success is False
    assert res.status == "NOT_VERIFIED"
    assert res.dispatch_result.status_code == 200
    assert res.verification_result.verified is False
    assert "EVENT_NOT_FOUND" in res.verification_result.status


def test_cal_matrix_14_delayed_visibility_resolved_via_recheck(frozen_oct4_2026):
    """Test 14: Delayed visibility resolved via polling retry."""
    CalendarTransport.set_fault_injection("DELAYED_VISIBILITY")
    goal = "Schedule a meeting with Rahul tomorrow at 10 AM for 30 minutes"
    res = CalendarExecutor.execute_goal(goal, now=frozen_oct4_2026, simulate=True)

    assert res.success is True
    assert res.status == "TRUE_COMPLETION"
    assert res.verification_result.verified is True
    assert res.verification_result.retries_used >= 1


def test_cal_matrix_15_duplicate_request_idempotency_guard(frozen_oct4_2026):
    """Test 15: Exact duplicate request short-circuits safely."""
    goal = "Schedule a meeting with Rahul tomorrow at 10 AM for 30 minutes about ZEYN project"
    res1 = CalendarExecutor.execute_goal(goal, now=frozen_oct4_2026, simulate=True)
    assert res1.success is True
    assert res1.status == "TRUE_COMPLETION"

    res2 = CalendarExecutor.execute_goal(goal, now=frozen_oct4_2026, simulate=True)
    assert res2.success is True
    assert res2.status == "ALREADY_EXECUTED"
    assert res2.event_id == res1.event_id


def test_cal_matrix_16_grounding_ledger_provenance_audit(frozen_oct4_2026):
    """Test 16: Fact vs Inference Grounding Ledger audit."""
    goal = "Schedule a meeting with Rahul tomorrow at 10 AM"
    contract = CalendarGoalCompiler.compile(goal, now=frozen_oct4_2026)

    ledger_entries = contract.grounding_ledger.entries
    assert "duration_minutes" in ledger_entries
    assert ledger_entries["duration_minutes"].source == GroundingSource.SYSTEM_POLICY_DEFAULT
    assert "timezone" in ledger_entries
    assert ledger_entries["timezone"].source == GroundingSource.SYSTEM_POLICY_DEFAULT


def test_cal_matrix_17_multi_attendee_disambiguation(frozen_oct4_2026):
    """Test 17: Multi-attendee resolution (Directory contact + explicit email)."""
    goal = "Schedule a sync with Rahul and priya@techcorp.com tomorrow at 3 PM"
    contract = CalendarGoalCompiler.compile(goal, now=frozen_oct4_2026)

    assert contract.validation_status == CalendarValidationStatus.VALID
    assert len(contract.attendees) == 2
    emails = {a.email for a in contract.attendees}
    assert "2024cse.r270@svce.edu.in" in emails
    assert "priya@techcorp.com" in emails


def test_cal_matrix_18_live_clock_dynamic_resolution():
    """Test 18: Live clock dynamic resolution without freezing."""
    goal = "Schedule a meeting with Rahul tomorrow at 10 AM"
    contract = CalendarGoalCompiler.compile(goal)

    assert contract.validation_status == CalendarValidationStatus.VALID
    now_live = datetime.now()
    expected_year = str(now_live.year)
    assert contract.start_iso.startswith(expected_year)
    assert "T10:00:00" in contract.start_iso
