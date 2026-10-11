"""
ZEYN_AI Gmail Intelligence v1.1 — Context Composition Regression Suite
Verifies:
1. Controlled Context Composition between Intent Parsing and Email Generation.
2. Fact preservation (WHO, WHY, WHAT, DETAILS, NEXT STEP, REQUEST, DATES/TIMES, TONE).
3. Contextual narrative elaboration (Greeting -> Opening -> Main Info -> Details -> Next Step -> Sign-off).
4. Zero hallucination: no unsupplied metrics, dates, architecture claims, or results.
5. Casual conciseness invariant: casual emails stay concise and conversational.
"""

from datetime import datetime, timezone
import re
import pytest

from src.zeyn.workflows.gmail.compiler import GmailGoalCompiler
from src.zeyn.workflows.gmail.context_composer import ContextComposer, EmailFactContext
from src.zeyn.workflows.gmail.schema import CanonicalEmailContract, EmailTone


def test_context_composer_user_follow_up_example():
    """
    Test the exact user benchmark prompt:
    'Send Rahul a follow-up regarding the ZEYN_AI project. Mention that the Gmail integration,
    OAuth authentication, and verification tests have been completed successfully,
    and the next step is Calendar integration.'
    """
    raw_goal = (
        "Send Rahul a follow-up regarding the ZEYN_AI project. "
        "Mention that the Gmail integration, OAuth authentication, and verification tests "
        "have been completed successfully, and the next step is Calendar integration."
    )
    contract: CanonicalEmailContract = GmailGoalCompiler.compile_canonical(raw_goal)
    ctx: EmailFactContext = contract.composed_context

    # 1. Fact Extraction Checks
    assert ctx is not None
    assert ctx.who_name == "Rahul"
    assert "zeyn_ai" in ctx.project_topic.lower()
    assert ctx.why_purpose == "project_follow_up"
    assert "Gmail integration" in ctx.completed_work
    assert "OAuth authentication" in ctx.completed_work
    assert "verification tests" in ctx.completed_work
    assert "Calendar integration" in ctx.next_steps

    # 2. Subject Check
    assert contract.subject == "ZEYN_AI Project Follow-Up"

    # 3. Contextual Elaboration Narrative Structure
    body = contract.body.content

    # Stage 1: Greeting
    assert body.startswith("Hi Rahul,")

    # Stage 2: Context / Opening
    assert "I am following up regarding the ZEYN_AI project." in body

    # Stage 3: Main Information & Relevant Technical Details
    assert (
        "Gmail integration, OAuth authentication, and verification tests have been completed successfully."
        in body
    )
    assert "establishes the Gmail workflow as our completed integration" in body

    # Stage 4: Next Step
    assert "The next step is the Calendar integration." in body

    # Stage 5: Expected Response / Courtesy
    assert "Please let me know if you have any questions or feedback." in body

    # Stage 6: Sign-off
    assert "Best," in body or "Best regards," in body
    assert "Manju Papasani" in body

    # 4. Zero Hallucination Invariant
    # No unstated dates, metrics, or server details
    assert "98." not in body
    assert "latency" not in body.lower()
    assert "benchmark" not in body.lower()
    assert "monday" not in body.lower()


def test_context_composer_project_progress_update():
    """
    Verifies College/Project Update prompt:
    'Send an email to 2024cse.r270@svce.edu.in with the subject "Project Progress Update"
    saying that the latest ZEYN_AI testing is complete and the Gmail integration is working successfully.
    Keep it professional.'
    """
    raw_goal = (
        'Send an email to 2024cse.r270@svce.edu.in with the subject "Project Progress Update" '
        'saying that the latest ZEYN_AI testing is complete and the Gmail integration is working successfully. '
        'Keep it professional.'
    )
    contract = GmailGoalCompiler.compile_canonical(raw_goal)
    ctx = contract.composed_context

    assert ctx is not None
    assert ctx.who_name == "Rahul"
    assert contract.subject == "Project Progress Update"

    # Meta-directive stripping: 'Keep it professional' must NOT be in completed work or body
    assert not any("keep it professional" in cw.lower() for cw in ctx.completed_work)
    assert "keep it professional" not in contract.body.content.lower()

    # Narrative elaboration
    body = contract.body.content
    assert "Hi Rahul," in body
    assert "Latest ZEYN_AI testing is complete" in body
    assert "Gmail integration is working successfully" in body
    assert "Please let me know if you have any questions or feedback." in body


def test_context_composer_meeting_coordination():
    """
    Verifies Meeting Coordination prompt:
    'Email 2024cse.r270@svce.edu.in and ask whether they are available for a project discussion
    tomorrow afternoon. Keep the email short and friendly.'
    """
    raw_goal = (
        "Email 2024cse.r270@svce.edu.in and ask whether they are available for a project discussion "
        "tomorrow afternoon. Keep the email short and friendly."
    )
    contract = GmailGoalCompiler.compile_canonical(raw_goal)
    ctx = contract.composed_context

    assert ctx.why_purpose == "meeting_coordination"
    assert "tomorrow afternoon" in ctx.dates_and_times
    assert contract.subject == "Project Discussion Availability"

    body = contract.body.content
    assert "Hi Rahul," in body
    assert "Are you available for a project discussion tomorrow afternoon?" in body
    assert "Please let me know what time works best for you." in body
    assert "Best," in body


def test_context_composer_formal_review_request():
    """
    Verifies Formal Request prompt:
    'Send a formal email to 2024cse.r270@svce.edu.in requesting them to review the latest project
    implementation and share their feedback when they have time.'
    """
    raw_goal = (
        "Send a formal email to 2024cse.r270@svce.edu.in requesting them to review the latest project "
        "implementation and share their feedback when they have time."
    )
    contract = GmailGoalCompiler.compile_canonical(raw_goal)
    ctx = contract.composed_context

    assert ctx.why_purpose == "review_request"
    assert contract.tone == EmailTone.FORMAL
    assert contract.subject == "Request for Project Implementation Review"

    body = contract.body.content
    assert "Dear Rahul," in body
    assert "I hope this email finds you well." in body
    assert "review the latest project implementation when you have time" in body
    assert "share your feedback at your convenience" in body
    assert "Thank you for your time and consideration." in body
    assert "Best regards," in body


def test_context_composer_scheduled_test_with_next_step():
    """
    Verifies Scheduled Real-World Test prompt:
    'Send 2024cse.r270@svce.edu.in an email tomorrow at 10 AM saying that the ZEYN_AI Gmail
    integration has been successfully tested and that the next step is Calendar integration.
    Use a concise professional subject.'
    """
    raw_goal = (
        "Send 2024cse.r270@svce.edu.in an email tomorrow at 10 AM saying that the ZEYN_AI Gmail "
        "integration has been successfully tested and that the next step is Calendar integration. "
        "Use a concise professional subject."
    )
    contract = GmailGoalCompiler.compile_canonical(raw_goal)
    ctx = contract.composed_context

    assert ctx.why_purpose == "integration_progress_update"
    assert "Calendar integration" in ctx.next_steps
    assert "tomorrow at 10 AM" in ctx.dates_and_times
    assert contract.subject == "ZEYN_AI Integration: Next Steps"

    body = contract.body.content
    assert "Hi Rahul," in body
    assert "ZEYN_AI Gmail integration has been successfully tested." in body
    assert "The next step is the Calendar integration." in body


def test_context_composer_casual_preservation():
    """
    Verifies Casual Conciseness Invariant:
    Casual emails must remain concise and conversational without unwanted multi-paragraph expansion.
    """
    raw_goal = 'Send a casual email to 2024cse.r270@svce.edu.in saying "Hey, just testing ZEYN_AI. Everything is working."'
    contract = GmailGoalCompiler.compile_canonical(raw_goal)

    assert contract.tone == EmailTone.CASUAL
    body = contract.body.content

    # Must stay short and punchy
    assert "Hey, just testing ZEYN_AI. Everything is working." in body
    assert "Thanks," in body
    # Must NOT have corporate opening or multi-paragraph fluff
    assert "I am writing to follow up" not in body
    assert "I hope this email finds you well" not in body
    assert len(body.split("\n\n")) <= 3


def test_context_composer_dynamic_role_binding_sick_leave():
    """
    Verifies Dynamic Role Binding and Sick Leave Composition:
    'send a mail to hr to get leave tomorrow for sick from manju iis employee and 2024 is hr'
    - '2024 is hr' dynamically overrides recipient query to '2024' (2024cse.r270@svce.edu.in)
    - 'from manju iis employee' extracts sender as Manju Papasani
    - 'to get leave tomorrow for sick' extracts formal leave request for tomorrow
    - Zero raw prompt leakage in body
    - Zero unverified hallucinations
    """
    raw_goal = "send a mail to hr to get leave tomorrow for sick from manju iis employee and 2024 is hr"
    contract = GmailGoalCompiler.compile_canonical(raw_goal)
    ctx = contract.composed_context

    # 1. Recipient Binding
    assert contract.recipient.email == "2024cse.r270@svce.edu.in"
    assert contract.recipient.display_name == "Rahul"

    # 2. Sender Identification
    assert contract.sender.email == "manju.papasani@gmail.com"
    assert contract.sender.display_name == "Manju Papasani"

    # 3. Purpose & Context Extraction
    assert ctx.why_purpose == "leave_request"
    assert "tomorrow" in ctx.dates_and_times
    assert "feeling unwell" in ctx.reasons

    # 4. Subject
    assert contract.subject == "Leave Request - Sick Leave"

    # 5. Body Structure & Polished Narrative
    body = contract.body.content
    assert "Dear Rahul," in body
    assert "formally request sick leave for tomorrow" in body
    assert "feeling unwell and will be unable to attend work" in body
    assert "urgent responsibilities are handed over" in body
    assert "Best regards," in body
    assert "Manju Papasani" in body

    # 6. No Prompt Leakage
    assert "iis employee" not in body
    assert "2024 is hr" not in body
    assert "Hr to get leave" not in body
