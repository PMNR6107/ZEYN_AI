"""
TASKPILOT (ZEYN_AI) — Master Test Suite: 5 Real User Scenarios
Tests the progression from simple calendar events to multi-action cross-workflow orchestration.

Scenarios:
1. Simple event: "Schedule a meeting with Rahul tomorrow at 10 AM for 30 minutes."
2. Event with details: "Schedule a project review with Priya next Monday at 2 PM for 1 hour. Add 'Review ZEYN progress and next milestones' to the description."
3. Multiple attendees: "Schedule a ZEYN team meeting with Rahul, Priya and Arjun this Friday at 4 PM for 45 minutes."
4. Natural-language date + reminder: "Schedule my GATE study session two days from now at 7 PM for 2 hours and remind me 30 minutes before."
5. Multi-action goal: "Schedule a meeting with Rahul tomorrow at 10 AM for 30 minutes about ZEYN and send him an email confirming the meeting."
"""

from datetime import datetime, timedelta
import pytest
from zoneinfo import ZoneInfo

from src.zeyn.core.contracts.calendar_contract import CalendarValidationStatus
from src.zeyn.runtime.compound_orchestrator import CompoundGoalOrchestrator
from src.zeyn.workflows.calendar.compiler import CalendarGoalCompiler
from src.zeyn.workflows.calendar.control_plane import CalendarControlPlane
from src.zeyn.workflows.calendar.executor import CalendarExecutor
from src.zeyn.workflows.calendar.transport import CalendarTransport


@pytest.fixture(autouse=True)
def clean_environment():
    CalendarTransport.reset_mock_store()
    CalendarControlPlane.reset_ledger()
    yield
    CalendarTransport.reset_mock_store()
    CalendarControlPlane.reset_ledger()


@pytest.fixture
def fixed_now():
    """Deterministic reference timestamp: Sunday, Oct 4, 2026, 10:00:00 IST."""
    return datetime(2026, 10, 4, 10, 0, 0, tzinfo=ZoneInfo("Asia/Kolkata"))


def test_scenario_1_simple_event(fixed_now):
    """
    Scenario 1: Simple event
    'Schedule a meeting with Rahul tomorrow at 10 AM for 30 minutes.'
    Expectation: Resolve Rahul -> resolve tomorrow -> create event -> Level T2 verify.
    """
    goal = "Schedule a meeting with Rahul tomorrow at 10 AM for 30 minutes."
    res = CalendarExecutor.execute_goal(goal, now=fixed_now, simulate=True)

    assert res.success is True
    assert res.status == "TRUE_COMPLETION"
    contract = res.contract
    assert contract.validation_status == CalendarValidationStatus.VALID
    assert "Rahul" in contract.title
    assert contract.start_iso == "2026-10-05T10:00:00+05:30"
    assert contract.end_iso == "2026-10-05T10:30:00+05:30"
    assert contract.duration_minutes == 30
    assert len(contract.attendees) == 1
    assert contract.attendees[0].email == "2024cse.r270@svce.edu.in"
    assert res.verification_result.verified is True
    assert res.verification_result.status == "PROVEN"


def test_scenario_2_event_with_details(fixed_now):
    """
    Scenario 2: Event with details
    'Schedule a project review with Priya next Monday at 2 PM for 1 hour. Add 'Review ZEYN progress and next milestones' to the description.'
    Expectation: Title, attendee, exact date/time, duration, and custom description.
    """
    goal = "Schedule a project review with Priya next Monday at 2 PM for 1 hour. Add 'Review ZEYN progress and next milestones' to the description."
    res = CalendarExecutor.execute_goal(goal, now=fixed_now, simulate=True)

    assert res.success is True
    assert res.status == "TRUE_COMPLETION"
    contract = res.contract
    assert contract.validation_status == CalendarValidationStatus.VALID
    assert contract.title == "Project Review"
    assert contract.start_iso == "2026-10-12T14:00:00+05:30"
    assert contract.end_iso == "2026-10-12T15:00:00+05:30"
    assert contract.duration_minutes == 60
    assert len(contract.attendees) == 1
    assert contract.attendees[0].email == "priya.sharma@svce.edu.in"
    assert "Review ZEYN progress and next milestones" in contract.description
    assert res.verification_result.verified is True
    assert res.verification_result.status == "PROVEN"


def test_scenario_3_multiple_attendees(fixed_now):
    """
    Scenario 3: Multiple attendees
    'Schedule a ZEYN team meeting with Rahul, Priya and Arjun this Friday at 4 PM for 45 minutes.'
    Expectation: Resolve all 3 contacts -> create one event with all attendees.
    """
    goal = "Schedule a ZEYN team meeting with Rahul, Priya and Arjun this Friday at 4 PM for 45 minutes."
    res = CalendarExecutor.execute_goal(goal, now=fixed_now, simulate=True)

    assert res.success is True
    assert res.status == "TRUE_COMPLETION"
    contract = res.contract
    assert contract.validation_status == CalendarValidationStatus.VALID
    assert contract.title == "Zeyn Team Meeting"
    assert contract.start_iso == "2026-10-09T16:00:00+05:30"
    assert contract.end_iso == "2026-10-09T16:45:00+05:30"
    assert contract.duration_minutes == 45
    assert len(contract.attendees) == 3
    emails = {a.email for a in contract.attendees}
    assert "2024cse.r270@svce.edu.in" in emails
    assert "priya.sharma@svce.edu.in" in emails
    assert "arjun.patel@svce.edu.in" in emails
    assert res.verification_result.verified is True
    assert res.verification_result.status == "PROVEN"


def test_scenario_4_natural_language_date_and_reminder(fixed_now):
    """
    Scenario 4: Natural-language date + reminder
    'Schedule my GATE study session two days from now at 7 PM for 2 hours and remind me 30 minutes before.'
    Expectation: Resolve relative date -> duration 120m -> reminder 30m -> Level T2 verify.
    """
    goal = "Schedule my GATE study session two days from now at 7 PM for 2 hours and remind me 30 minutes before."
    res = CalendarExecutor.execute_goal(goal, now=fixed_now, simulate=True)

    assert res.success is True
    assert res.status == "TRUE_COMPLETION"
    contract = res.contract
    assert contract.validation_status == CalendarValidationStatus.VALID
    assert contract.title == "Gate Study Session"
    assert contract.start_iso == "2026-10-06T19:00:00+05:30"
    assert contract.end_iso == "2026-10-06T21:00:00+05:30"
    assert contract.duration_minutes == 120
    assert contract.reminders_minutes == [30]
    assert len(contract.attendees) == 0
    assert res.verification_result.verified is True
    assert res.verification_result.status == "PROVEN"


def test_scenario_5_compound_multi_action_goal(fixed_now):
    """
    Scenario 5: Multi-action goal
    'Schedule a meeting with Rahul tomorrow at 10 AM for 30 minutes about ZEYN and send him an email confirming the meeting.'
    Expectation: Compound decomposition -> Calendar creation & T2 verify -> Grounded email composition -> Email dispatch & T2 verify -> TRUE_COMPLETION.
    """
    goal = "Schedule a meeting with Rahul tomorrow at 10 AM for 30 minutes about ZEYN and send him an email confirming the meeting."
    
    assert CompoundGoalOrchestrator.is_compound_goal(goal) is True
    cal_subgoal, email_subgoal = CompoundGoalOrchestrator.decompose(goal)
    assert "Schedule a meeting with Rahul" in cal_subgoal
    assert "send him an email confirming" in email_subgoal

    res = CompoundGoalOrchestrator.execute(goal, now=fixed_now, simulate=True)

    assert res.success is True
    assert res.verdict == "TRUE_COMPLETION"
    assert res.stages_completed == [
        "CALENDAR_COMPILATION",
        "CALENDAR_VERIFIED_T2",
        "EMAIL_GROUNDED_COMPOSITION",
        "EMAIL_DISPATCH",
        "EMAIL_VERIFIED_T2"
    ]
    # Verify Calendar Result
    assert res.calendar_result is not None
    assert res.calendar_result.success is True
    assert res.calendar_result.verification_result.verified is True
    assert res.calendar_result.contract.start_iso == "2026-10-05T10:00:00+05:30"
    
    # Verify Email Result
    assert res.email_draft is not None
    assert res.email_draft.recipient_email == "2024cse.r270@svce.edu.in"
    assert "Meeting Confirmation" in res.email_draft.subject
    assert res.calendar_result.event_id in res.email_draft.body
    assert "Monday, October 05, 2026 at 10:00 AM" in res.email_draft.body
    
    # Verify Email Dispatch & Mailbox Verification
    assert res.email_dispatch is not None
    assert res.email_dispatch.success is True
    assert res.email_verification is not None
    assert res.email_verification.is_verified is True
