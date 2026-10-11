"""
ZEYN_AI — Complex Multi-Workflow Composition & Conflict Resolution Test Suite
Validates the 4 progressive levels:
Level 1: Sequential Execution (Calendar -> Verified Outcome -> Gmail Confirmation -> Verified Mailbox)
Level 2: Dependency-Aware Execution (Email body strictly uses verified Calendar result, zero model assumption)
Level 3: Conflict Resolution (Availability checked; busy slot detected and resolved to next available free slot)
Level 4: Compound Task with Local Files (Discovers latest report, schedules review, attaches file, sends invitation)
Level Failure Isolation: If calendar or email verification fails, the system refuses to mark goal as completed.
"""

from datetime import datetime, timezone
import os
from pathlib import Path
import pytest
from zoneinfo import ZoneInfo

from src.zeyn.core.temporal.calendar_rules import format_rfc3339
from src.zeyn.core.temporal.resolver import get_current_now
from src.zeyn.runtime.compound_orchestrator import CompoundExecutionResult, CompoundGoalOrchestrator
from src.zeyn.workflows.calendar.conflict_resolver import CalendarConflictResolver
from src.zeyn.workflows.calendar.control_plane import CalendarControlPlane
from src.zeyn.workflows.calendar.transport import CalendarTransport


@pytest.fixture(autouse=True)
def clean_environment():
    CalendarTransport.reset_mock_store()
    CalendarControlPlane.reset_ledger()
    yield
    CalendarTransport.reset_mock_store()
    CalendarControlPlane.reset_ledger()


def test_level_1_sequential_flagship_goal():
    """
    Level 1 — Sequential Execution:
    Flagship goal: 'Schedule a meeting with Rahul tomorrow at 10 AM and send him a confirmation email.'
    Verifies that Calendar is created and verified, followed by grounded Email dispatch and mailbox verification.
    """
    fixed_now = datetime(2026, 10, 5, 9, 0, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    goal = "Schedule a meeting with Rahul tomorrow at 10 AM and send him a confirmation email."

    res = CompoundGoalOrchestrator.execute(
        goal=goal,
        now=fixed_now,
        user_tz="Asia/Kolkata",
        simulate=True,
    )

    assert res.success is True
    assert res.verdict == "TRUE_COMPLETION"
    assert "CALENDAR_VERIFIED_T2" in res.stages_completed
    assert "EMAIL_VERIFIED_T2" in res.stages_completed

    # Check Calendar details
    assert res.calendar_result is not None
    assert res.calendar_result.event_id is not None
    assert "2026-10-06T10:00:00" in res.calendar_result.contract.start_iso

    # Check Email details
    assert res.email_draft is not None
    assert res.email_draft.recipient_email == "2024cse.r270@svce.edu.in"
    assert res.email_verification is not None
    assert res.email_verification.is_verified is True


def test_level_2_dependency_aware_grounding():
    """
    Level 2 — Dependency-Aware Execution:
    The confirmation email must use the actual verified Calendar result (Event ID, confirmed times),
    never ungrounded model assumptions.
    """
    fixed_now = datetime(2026, 10, 5, 9, 0, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    goal = "Schedule a meeting with Rahul tomorrow at 10 AM for 45 minutes about ZEYN Architecture and send him a confirmation email."

    res = CompoundGoalOrchestrator.execute(
        goal=goal,
        now=fixed_now,
        user_tz="Asia/Kolkata",
        simulate=True,
    )

    assert res.success is True
    cal_contract = res.calendar_result.contract
    event_id = res.calendar_result.event_id
    email_body = res.email_draft.body

    # The email MUST contain the verified event ID from Phase 1
    assert event_id in email_body
    # The email MUST contain the exact duration and confirmed status
    assert "45 minutes" in email_body
    assert "Confirmed (Verified on Google Calendar)" in email_body
    assert "Tuesday, October 06, 2026 at 10:00 AM" in email_body


def test_level_3_conflict_resolution_and_next_slot():
    """
    Level 3 — Schedule Conflict Resolution:
    If the requested slot (e.g. tomorrow at 10 AM) is unavailable:
    ZEYN detects conflict and automatically schedules for the next free slot (e.g. 10:30 AM).
    """
    fixed_now = datetime(2026, 10, 5, 9, 0, 0, tzinfo=ZoneInfo("Asia/Kolkata"))

    # Seed a conflicting existing event on tomorrow at 10:00 AM - 10:30 AM
    conflict_start = "2026-10-06T10:00:00+05:30"
    conflict_end = "2026-10-06T10:30:00+05:30"
    CalendarTransport._MOCK_CALENDAR_STORE["conflicting_standup"] = {
        "id": "conflicting_standup",
        "summary": "Engineering Standup",
        "start": {"dateTime": conflict_start, "timeZone": "Asia/Kolkata"},
        "end": {"dateTime": conflict_end, "timeZone": "Asia/Kolkata"},
        "status": "confirmed",
    }

    goal = "Schedule a meeting with Rahul tomorrow at 10 AM for 30 minutes and send him a confirmation email."

    res = CompoundGoalOrchestrator.execute(
        goal=goal,
        now=fixed_now,
        user_tz="Asia/Kolkata",
        simulate=True,
        enable_conflict_resolution=True,
    )

    assert res.success is True
    assert res.verdict == "TRUE_COMPLETION"
    assert res.conflict_detected is True
    assert res.conflict_resolved is True
    assert "Engineering Standup" in (res.conflict_details or "")

    # The meeting should be moved to the next free slot: 10:30 AM
    assert "2026-10-06T10:30:00" in res.calendar_result.contract.start_iso

    # The email confirmation MUST inform Rahul about the slot adjustment
    assert "Requested time was unavailable; booked for next available slot" in res.email_draft.body
    assert "10:30 AM" in res.email_draft.body


def test_level_4_compound_task_with_local_report_attachment():
    """
    Level 4 — Compound Task with Local File Discovery & Attachment:
    'Find the latest ZEYN project report, schedule a review meeting with Rahul tomorrow at 2 PM, attach the report, and send the invitation.'
    """
    fixed_now = datetime(2026, 10, 5, 9, 0, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    goal = "Find the latest ZEYN project report, schedule a review meeting with Rahul tomorrow at 2 PM, attach the report, and send the invitation."

    res = CompoundGoalOrchestrator.execute(
        goal=goal,
        now=fixed_now,
        user_tz="Asia/Kolkata",
        simulate=True,
    )

    assert res.success is True
    assert res.verdict == "TRUE_COMPLETION"
    assert "FILE_GROUNDED_VERIFIED" in res.stages_completed
    assert res.attached_file is not None
    assert "TASKPILOT_ZEYN_AI_MASTER_PROJECT_REPORT.md" in res.attached_file

    # Verify attachment is attached in EmailDraft
    assert len(res.email_draft.attachments) == 1
    assert "TASKPILOT_ZEYN_AI_MASTER_PROJECT_REPORT.md" in res.email_draft.attachments[0]

    # Verify Email body references attached file
    assert "TASKPILOT_ZEYN_AI_MASTER_PROJECT_REPORT.md" in res.email_draft.body
    assert "Please review the attached project document ahead of our session" in res.email_draft.body

    # Verify Level T2 Mailbox Verification with attachment hash
    assert res.email_verification is not None
    assert res.email_verification.is_verified is True


def test_failure_isolation_calendar_failure_halts_email():
    """
    Safety & Invariant: If Calendar execution fails (e.g. simulated internal error),
    Phase 2 (Email) must NEVER execute or falsely claim confirmation.
    """
    fixed_now = datetime(2026, 10, 5, 9, 0, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    CalendarTransport.set_fault_injection("HTTP_500")

    goal = "Schedule a meeting with Rahul tomorrow at 10 AM and send him a confirmation email."

    res = CompoundGoalOrchestrator.execute(
        goal=goal,
        now=fixed_now,
        user_tz="Asia/Kolkata",
        simulate=True,
    )

    assert res.success is False
    assert res.verdict == "CALENDAR_FAILED"
    # Email draft and dispatch MUST NOT exist
    assert res.email_draft is None
    assert res.email_dispatch is None
    assert "EMAIL_DISPATCH" not in res.stages_completed
