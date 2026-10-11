"""
ZEYN_AI â€” User Reported Regression & Scenario Audit Suite
Verifies all 5 core scenarios reported in the hardening draft:
1. Cross-Goal State Isolation: A waiting goal followed by a new Drive goal creates a new goal ID and executes cleanly without contamination.
2. Drive Inquiry & Mutation: Folder creation and existence checks route to Drive without recipient/time errors.
3. Multi-Workflow Strict Routing: Calendar + Email contains strictly 2 stages (0 Drive operations, 0 hallucinated report.pdf).
4. Goal Continuation Clean Body: Providing body to a waiting email creates clean email without stale text from prior tasks.
5. Clarification Resolution: Answering a missing email clarification completes the active goal cleanly.
"""

import pytest
from src.zeyn.contracts.execution_state import ExecutionStatus, WorkflowType
from src.zeyn.core.conversation_context import ConversationStore
from src.zeyn.core.goal_router import UnifiedGoalRouter


@pytest.fixture(autouse=True)
def clean_conversation_store():
    ConversationStore.reset()
    yield
    ConversationStore.reset()


def test_scenario_1_cross_goal_isolation_calendar_then_drive():
    conv_id = "test_conv_isolation_1"

    # 1. Calendar goal without email asks for clarification
    r1 = UnifiedGoalRouter.execute_goal(
        "schedule a meeting with Manjunath tomorrow at 12 PM",
        conversation_id=conv_id,
        simulate=True,
    )
    assert r1.status == ExecutionStatus.CLARIFICATION_REQUIRED
    assert "Manjunath" in r1.summary
    g1_id = r1.goal_id

    # 2. Independent Drive command in the same session MUST NOT be contaminated
    r2 = UnifiedGoalRouter.execute_goal(
        "create a folder in drive named ZEYN Project Reports",
        conversation_id=conv_id,
        simulate=True,
    )
    assert r2.status == ExecutionStatus.COMPLETED
    assert r2.workflow == WorkflowType.DRIVE
    assert "ZEYN Project Reports" in r2.summary
    assert r2.goal_id != g1_id, "New independent command must receive a fresh goal ID"


def test_scenario_2_drive_check_folder_inquiry():
    conv_id = "test_conv_drive_check"

    # 1. First create the folder
    UnifiedGoalRouter.execute_goal(
        "create a folder in drive named ZEYN Project Reports",
        conversation_id=conv_id,
        simulate=True,
    )

    # 2. Check if folder exists
    r_check = UnifiedGoalRouter.execute_goal(
        "is there a folder named ZEYN Project Reports in my drive",
        conversation_id=conv_id,
        simulate=True,
    )
    assert r_check.status == ExecutionStatus.COMPLETED
    assert r_check.workflow == WorkflowType.DRIVE
    assert "is available" in r_check.summary


def test_scenario_3_multi_workflow_calendar_and_email_strictly_2_stages():
    conv_id = "test_conv_multi_2stages"

    goal = "schedule a meeting with 2024cse.r270@svce.edu.in tomorrow at 10 AM and send an email from manju.papasani@gmail.com to 2024cse.r270@svce.edu.in with the meeting details"
    r = UnifiedGoalRouter.execute_goal(
        goal,
        user_email="manju.papasani@gmail.com",
        conversation_id=conv_id,
        simulate=True,
    )
    assert r.status == ExecutionStatus.COMPLETED
    assert r.workflow == WorkflowType.MULTI_WORKFLOW

    # Stages must be strictly CALENDAR and GMAIL
    workflows_executed = [s.workflow for s in r.steps]
    assert workflows_executed == ["CALENDAR", "GMAIL"], f"Expected ['CALENDAR', 'GMAIL'], got {workflows_executed}"
    assert len(r.steps) == 2, f"Expected 2 steps, got {len(r.steps)}"

    # Check that Drive was NOT executed and report.pdf is NOT mentioned
    email_step = next(s for s in r.steps if s.workflow == "GMAIL")
    body = email_step.details.get("body", "")
    assert "report.pdf" not in body, "Email body must not hallucinate report.pdf"
    assert "attached" not in body.lower(), "Email body must not claim attachments when none were uploaded"
    assert "Meeting Link:" in body, "Email body must include meeting details link"


def test_scenario_4_email_clarification_no_stale_contamination():
    conv_id = "test_conv_email_continuation"

    # Step 1: Goal lacking body content asks for clarification
    r1 = UnifiedGoalRouter.execute_goal(
        "send an email from manju.papasani@gmail.com to 2024cse.r270@svce.edu.in about my project",
        conversation_id=conv_id,
        simulate=True,
    )
    assert r1.status == ExecutionStatus.CLARIFICATION_REQUIRED
    assert "Rahul" in r1.summary or "project" in r1.summary

    # Step 2: Continuation provides body
    r2 = UnifiedGoalRouter.execute_goal(
        "tell him I completed the DBMS module",
        conversation_id=conv_id,
        simulate=True,
    )
    assert r2.status == ExecutionStatus.COMPLETED
    assert r2.workflow == WorkflowType.GMAIL

    # Email body must contain the DBMS module statement and ZERO meeting or prior task text
    email_step = next(s for s in r2.steps if s.workflow == "GMAIL")
    body = email_step.details.get("body", "")
    assert "I completed the DBMS module" in body
    assert "meeting is tomorrow" not in body.lower()


def test_scenario_5_calendar_clarification_with_email_response():
    conv_id = "test_conv_calendar_continuation"

    # Step 1: Meeting with unknown person asks for email
    r1 = UnifiedGoalRouter.execute_goal(
        "schedule a meeting with Manjunath tomorrow at 12 PM",
        conversation_id=conv_id,
        simulate=True,
    )
    assert r1.status == ExecutionStatus.CLARIFICATION_REQUIRED
    g1_id = r1.goal_id

    # Step 2: User provides email address
    r2 = UnifiedGoalRouter.execute_goal(
        "2024cse.r270@svce.edu.in",
        conversation_id=conv_id,
        simulate=True,
    )
    assert r2.status == ExecutionStatus.COMPLETED
    assert r2.workflow == WorkflowType.CALENDAR
    assert r2.goal_id == g1_id, "Continuation must complete active goal"
    assert "Meeting with Manjunath" in r2.summary
