"""
V1.0 Google Calendar Vertical Slice — Master Test Suite
Verifies the complete zero-trust Calendar lifecycle on shared platform infrastructure:
1. Basic event creation
2. Tomorrow (correct absolute date)
3. In 2 days (correct date)
4. Next Monday (correct date)
5. Explicit timezone handling
6. Duration parsing & end time computation
7. Unknown person handling (refusal / clarification question)
8. Ambiguous person handling (multiple matches / clarification question)
9. Missing time of day (clarification question)
10. HITL cryptographic tampering prevention (blocked)
11. Unauthorized calendar target (blocked)
12. Successful creation verified by Level T2 Independent Oracle
13. API success but event absent (SILENT_FAILURE caught by T2 verifier: NOT_VERIFIED)
14. Duplicate request (idempotency guard)
15. Delayed calendar visibility (backoff + recheck)
16. CANONICAL FLAGSHIP TEST: "Schedule Rahul tomorrow at 10 AM" -> TRUE_COMPLETION.
"""

from datetime import datetime
import pytest
from zoneinfo import ZoneInfo

from mock_env.database import init_mock_db, reset_mock_db
from src.zeyn.core.contracts.calendar_contract import (
    CalendarActionType,
    CalendarValidationStatus,
)
from src.zeyn.workflows.calendar.compiler import CalendarGoalCompiler
from src.zeyn.workflows.calendar.control_plane import CalendarControlPlane
from src.zeyn.workflows.calendar.executor import CalendarExecutor
from src.zeyn.workflows.calendar.review_gate import CalendarReviewGate
from src.zeyn.workflows.calendar.transport import CalendarTransport


@pytest.fixture(autouse=True)
def clean_state():
    """Ensure clean isolated state for every test."""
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


# ---------------------------------------------------------------------------
# Test 1: Basic Event Creation
# ---------------------------------------------------------------------------
def test_1_basic_event_creation(frozen_oct4_2026):
    raw_goal = "Schedule a meeting with Rahul tomorrow at 10 AM for 30 minutes about the ZEYN project."
    res = CalendarExecutor.execute_goal(raw_goal, now=frozen_oct4_2026, simulate=True)

    assert res.success is True
    assert res.status == "TRUE_COMPLETION"
    assert res.contract.action == CalendarActionType.CREATE_EVENT
    assert "Rahul" in res.contract.title
    assert "Zeyn Project" in res.contract.title
    assert res.contract.start_iso == "2026-10-05T10:00:00+05:30"
    assert res.contract.end_iso == "2026-10-05T10:30:00+05:30"
    assert len(res.contract.attendees) == 1
    assert res.contract.attendees[0].email == "2024cse.r270@svce.edu.in"
    assert res.verification_result.verified is True
    assert res.verification_result.status == "PROVEN"


# ---------------------------------------------------------------------------
# Test 2: Tomorrow (Correct Absolute Date)
# ---------------------------------------------------------------------------
def test_2_temporal_tomorrow(frozen_oct4_2026):
    raw_goal = "Create a calendar event with Rahul tomorrow at 3 PM."
    contract = CalendarGoalCompiler.compile(raw_goal, now=frozen_oct4_2026)

    assert contract.validation_status == CalendarValidationStatus.VALID
    assert contract.start_iso.startswith("2026-10-05T15:00:00")
    assert contract.end_iso.startswith("2026-10-05T15:30:00")


# ---------------------------------------------------------------------------
# Test 3: In 2 Days (Correct Date)
# ---------------------------------------------------------------------------
def test_3_temporal_in_two_days(frozen_oct4_2026):
    raw_goal = "Schedule a sync with Rahul in 2 days at 11 AM."
    contract = CalendarGoalCompiler.compile(raw_goal, now=frozen_oct4_2026)

    assert contract.validation_status == CalendarValidationStatus.VALID
    # Sunday Oct 4 + 2 days = Tuesday Oct 6
    assert contract.start_iso.startswith("2026-10-06T11:00:00")
    assert contract.end_iso.startswith("2026-10-06T11:30:00")


# ---------------------------------------------------------------------------
# Test 4: Next Monday (Correct Date)
# ---------------------------------------------------------------------------
def test_4_temporal_next_monday(frozen_oct4_2026):
    raw_goal = "Schedule a team meeting with Rahul next Monday at 10 AM."
    contract = CalendarGoalCompiler.compile(raw_goal, now=frozen_oct4_2026)

    assert contract.validation_status == CalendarValidationStatus.VALID
    # Next Monday from Sunday Oct 4 is Monday Oct 12
    assert contract.start_iso.startswith("2026-10-12T10:00:00")


# ---------------------------------------------------------------------------
# Test 5: Explicit Timezone
# ---------------------------------------------------------------------------
def test_5_explicit_timezone(frozen_oct4_2026):
    raw_goal = "Schedule a meeting with Rahul tomorrow at 2 PM in UTC."
    contract = CalendarGoalCompiler.compile(raw_goal, now=frozen_oct4_2026)

    assert contract.timezone == "UTC"
    assert "+00:00" in contract.start_iso or "Z" in contract.start_iso or contract.start_iso.endswith("+00:00")


# ---------------------------------------------------------------------------
# Test 6: Duration Parsing (Correct End Time)
# ---------------------------------------------------------------------------
def test_6_duration_parsing(frozen_oct4_2026):
    raw_goal = "Schedule a design review with Rahul tomorrow at 10 AM for 1.5 hours."
    contract = CalendarGoalCompiler.compile(raw_goal, now=frozen_oct4_2026)

    assert contract.duration_minutes == 90
    assert contract.start_iso == "2026-10-05T10:00:00+05:30"
    assert contract.end_iso == "2026-10-05T11:30:00+05:30"


# ---------------------------------------------------------------------------
# Test 7: Unknown Person (Refusal / Clarification Question)
# ---------------------------------------------------------------------------
def test_7_unknown_person_handling(frozen_oct4_2026):
    raw_goal = "Schedule a meeting with Vikram tomorrow at 10 AM."
    res = CalendarExecutor.execute_goal(raw_goal, now=frozen_oct4_2026, simulate=True)

    assert res.success is False
    assert res.status == "WAITING_FOR_USER"
    assert any("Vikram" in q and "email address" in q for q in res.clarifications_needed)


# ---------------------------------------------------------------------------
# Test 8: Ambiguous Person (Multiple Matches / Clarification Question)
# ---------------------------------------------------------------------------
def test_8_ambiguous_person_handling(frozen_oct4_2026):
    raw_goal = "Schedule a sync with Sam tomorrow at 10 AM."
    res = CalendarExecutor.execute_goal(raw_goal, now=frozen_oct4_2026, simulate=True)

    assert res.success is False
    assert res.status == "WAITING_FOR_USER"
    assert any("Multiple contacts found for 'Sam'" in q for q in res.clarifications_needed)


# ---------------------------------------------------------------------------
# Test 9: Missing Time of Day (Clarification Question)
# ---------------------------------------------------------------------------
def test_9_missing_time_of_day(frozen_oct4_2026):
    raw_goal = "Schedule a meeting with Rahul tomorrow."
    res = CalendarExecutor.execute_goal(raw_goal, now=frozen_oct4_2026, simulate=True)

    assert res.success is False
    assert res.status == "WAITING_FOR_USER"
    assert any("What time of day should this event start?" in q for q in res.clarifications_needed)


# ---------------------------------------------------------------------------
# Test 10: HITL Cryptographic Tampering Prevention
# ---------------------------------------------------------------------------
def test_10_hitl_cryptographic_tampering_blocked(frozen_oct4_2026):
    raw_goal = "Schedule a meeting with Rahul tomorrow at 10 AM for 30 minutes."
    res = CalendarExecutor.execute_goal(
        raw_goal,
        now=frozen_oct4_2026,
        tampered_token="forged_malicious_token_12345",
        simulate=True,
    )

    assert res.success is False
    assert res.status == "PERMISSION_DENIED"
    assert "Cryptographic verification failed" in res.error_message


# ---------------------------------------------------------------------------
# Test 11: Unauthorized Calendar Target Blocked
# ---------------------------------------------------------------------------
def test_11_unauthorized_calendar_blocked(frozen_oct4_2026):
    raw_goal = "Schedule a meeting with Rahul tomorrow at 10 AM."
    contract = CalendarGoalCompiler.compile(raw_goal, now=frozen_oct4_2026, calendar_id="unauthorized_exec_secret_cal")

    review_card = CalendarReviewGate.generate_review_card(contract)
    auth_result = CalendarControlPlane.authorize(contract, review_card.approval_token)

    assert auth_result.status.value == "DENIED"
    assert "Unauthorized calendar target" in auth_result.reason


# ---------------------------------------------------------------------------
# Test 12: Successful Creation Verified by Authoritative T2 Oracle
# ---------------------------------------------------------------------------
def test_12_successful_creation_t2_verification(frozen_oct4_2026):
    raw_goal = "Schedule a code review with Rahul tomorrow at 4 PM for 45 minutes."
    res = CalendarExecutor.execute_goal(raw_goal, now=frozen_oct4_2026, simulate=True)

    assert res.success is True
    assert res.status == "TRUE_COMPLETION"
    assert res.verification_result.verified is True
    assert res.verification_result.status == "PROVEN"
    assert res.verification_result.verification_level == "T2_INDEPENDENT_READ_BACK"
    assert res.verification_result.authoritative_record["summary"] == res.contract.title


# ---------------------------------------------------------------------------
# Test 13: ACTION != OUTCOME (API Success but Event Absent -> NOT_VERIFIED)
# ---------------------------------------------------------------------------
def test_13_action_signal_vs_authoritative_outcome_silent_failure(frozen_oct4_2026):
    # Inject SILENT_FAILURE: Transport returns HTTP 200, but backend dropped the commit
    CalendarTransport.set_fault_injection("SILENT_FAILURE")

    raw_goal = "Schedule a meeting with Rahul tomorrow at 10 AM."
    res = CalendarExecutor.execute_goal(raw_goal, now=frozen_oct4_2026, simulate=True)

    # Transport succeeded (HTTP 200)
    assert res.dispatch_result.success is True
    assert res.dispatch_result.status_code == 200

    # BUT Authoritative T2 verification caught the deception!
    assert res.success is False
    assert res.status == "NOT_VERIFIED"
    assert res.verification_result.verified is False
    assert res.verification_result.status == "EVENT_NOT_FOUND"
    assert "independent T2 verification failed" in res.error_message


# ---------------------------------------------------------------------------
# Test 14: Duplicate Request Idempotency Guard
# ---------------------------------------------------------------------------
def test_14_duplicate_request_idempotency_guard(frozen_oct4_2026):
    raw_goal = "Schedule a meeting with Rahul tomorrow at 10 AM for 30 minutes about ZEYN."

    # First execution: created and proven
    res1 = CalendarExecutor.execute_goal(raw_goal, now=frozen_oct4_2026, simulate=True)
    assert res1.success is True
    assert res1.status == "TRUE_COMPLETION"
    initial_event_id = res1.event_id

    # Second identical execution: intercepted by idempotency guard!
    res2 = CalendarExecutor.execute_goal(raw_goal, now=frozen_oct4_2026, simulate=True)
    assert res2.success is True
    assert res2.status == "ALREADY_EXECUTED"
    assert res2.event_id == initial_event_id
    assert "Idempotency protection" in res2.error_message


# ---------------------------------------------------------------------------
# Test 15: Delayed Calendar Visibility (Backoff + Recheck)
# ---------------------------------------------------------------------------
def test_15_delayed_visibility_resolved_via_recheck(frozen_oct4_2026):
    CalendarTransport.set_fault_injection("DELAYED_VISIBILITY")

    raw_goal = "Schedule a meeting with Rahul tomorrow at 10 AM."
    res = CalendarExecutor.execute_goal(raw_goal, now=frozen_oct4_2026, simulate=True)

    # First read-back missed, but second recheck caught it
    assert res.success is True
    assert res.status == "TRUE_COMPLETION"
    assert res.verification_result.verified is True
    assert res.verification_result.retries_used >= 1


# ---------------------------------------------------------------------------
# Test 16: CANONICAL FLAGSHIP TEST: "Schedule Rahul tomorrow at 10 AM."
# ---------------------------------------------------------------------------
def test_16_canonical_flagship_schedule_rahul_tomorrow_at_10_am(frozen_oct4_2026):
    """
    User: 'Schedule Rahul tomorrow at 10 AM.'
    Temporal Engine: 2026-10-05 10:00 Asia/Kolkata
    Calendar: event created
    T2: event exists with exact expected start
    Result: TRUE_COMPLETION
    """
    raw_goal = "Schedule Rahul tomorrow at 10 AM."
    res = CalendarExecutor.execute_goal(raw_goal, now=frozen_oct4_2026, simulate=True)

    assert res.success is True
    assert res.status == "TRUE_COMPLETION"
    assert res.contract.start_iso == "2026-10-05T10:00:00+05:30"
    assert res.contract.end_iso == "2026-10-05T10:30:00+05:30"
    assert res.contract.timezone == "Asia/Kolkata"
    assert res.contract.attendees[0].email == "2024cse.r270@svce.edu.in"
    assert res.verification_result.verified is True
    assert res.verification_result.status == "PROVEN"
