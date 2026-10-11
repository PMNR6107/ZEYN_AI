"""
ZEYN_AI V1.0 Global Hardening & Failure-Discovery Test Suite
Covers the Master Prompt Failure Taxonomy:
- Category 1: Language Errors / Typos Normalization
- Category 2 & 33: Intent Classification & Search vs Mutation
- Category 3 & 4: Semantic Parameter Extraction & Canonical Consistency Gate
- Category 5 & 6: Conversation Context & Context Preservation
- Category 9: Entity Resolution
- Category 10: Temporal Intelligence
- Category 11, 12, 13: Content Quality & Fact Preservation
- Category 14, 15: Approval Nonce Binding
- Category 17: Idempotency & Duplicate Prevention
- Category 28: Mandatory Drive Regression ("create a folder in Drive named pmnr3", "folder name pmnr is it available")
- Category 26: Mandatory Gmail Regression ("send mail to Rahul regading the offer letter")
- Category 27: Mandatory Calendar Regression ("schedule meeting with Rahul tommorow at 10")
- Category 34: Natural Language Variations
"""

import pytest
from datetime import datetime
from src.zeyn.contracts.execution_state import ExecutionStatus, FinalVerdict, WorkflowType
from src.zeyn.core.consistency_gate import GoalContractConsistencyGate
from src.zeyn.core.goal_router import UnifiedGoalRouter
from src.zeyn.core.conversation_context import (
    ConversationContextResolver,
    ConversationMessageType,
    ConversationStore,
    ContextLifecycleState,
)
from src.zeyn.workflows.drive.intent_parser import DriveIntentParser, DriveIntentType
from src.zeyn.workflows.drive.transport import DriveTransport
from src.zeyn.workflows.calendar.compiler import CalendarGoalCompiler
from src.zeyn.workflows.gmail.compiler import GmailGoalCompiler
from src.zeyn.verification.semantic_verifier import SemanticVerifier


# ==============================================================================
# CATEGORY 28 & 34: MANDATORY DRIVE REGRESSION & LANGUAGE VARIATIONS
# ==============================================================================

def test_drive_mandatory_regression_folder_creation():
    """
    CRITICAL REGRESSION:
    'create a folder in Drive named pmnr3'
    Must extract folder_name = 'pmnr3', NEVER folder_name = 'in'.
    """
    DriveTransport._MOCK_DRIVE_STORE.clear()
    goal = "create a folder in Drive named pmnr3"

    # 1. Intent & Parameter parsing check
    d_intent = DriveIntentParser.parse(goal)
    assert d_intent.intent_type == DriveIntentType.CREATE_FOLDER
    assert d_intent.target_folder == "pmnr3"
    assert d_intent.target_folder != "in"

    # 2. End-to-end execution check
    res = UnifiedGoalRouter.execute_goal(goal, simulate=True)
    assert res.status == ExecutionStatus.COMPLETED
    assert res.final_verdict == FinalVerdict.TRUE_COMPLETION
    assert res.steps[0].details.get("folder_name") == "pmnr3"
    assert "pmnr3" in res.summary


def test_drive_mandatory_regression_folder_inquiry():
    """
    CRITICAL REGRESSION:
    'folder name pmnr is it available'
    Must map to CHECK_FOLDER_EXISTS with folder_name = 'pmnr',
    NEVER CREATE_FOLDER, and NEVER folder_name = 'name'.
    """
    DriveTransport._MOCK_DRIVE_STORE.clear()
    goal = "folder name pmnr is it available"

    # 1. Intent & Parameter parsing check
    d_intent = DriveIntentParser.parse(goal)
    assert d_intent.intent_type == DriveIntentType.CHECK_FOLDER_EXISTS
    assert d_intent.target_folder == "pmnr"
    assert d_intent.target_folder != "name"

    # 2. Execution check: Zero mutation created
    res = UnifiedGoalRouter.execute_goal(goal, simulate=True)
    assert res.status == ExecutionStatus.COMPLETED
    assert res.final_verdict == FinalVerdict.TRUE_COMPLETION
    assert res.plan[0]["action"] == "CHECK_FOLDER_EXISTS"
    assert len(DriveTransport._MOCK_DRIVE_STORE) == 0  # No folder mutated!


def test_drive_natural_language_variations():
    """
    All semantically equivalent folder creation phrases must map to pmnr3.
    """
    variations = [
        "create a folder in Drive named pmnr3",
        "create a Drive folder called pmnr3",
        "make a folder named pmnr3",
        "make a new folder called pmnr3 in Drive",
        "create pmnr3 in my Drive",
        "can you please create a folder called pmnr3",
    ]
    for v in variations:
        d_intent = DriveIntentParser.parse(v)
        assert d_intent.intent_type == DriveIntentType.CREATE_FOLDER, f"Failed for '{v}'"
        assert d_intent.target_folder == "pmnr3", f"Target folder mismatch for '{v}': got '{d_intent.target_folder}'"


# ==============================================================================
# CATEGORY 2 & 33: INQUIRY VS MUTATION & SEARCH VS MUTATION
# ==============================================================================

def test_negative_cases_inquiry_not_mutations():
    """
    Tests the 5 critical negative tests from Master Prompt Category 2 & 33:
    - 'Is the folder pmnr available?' -> CHECK_FOLDER_EXISTS (not CREATE_FOLDER)
    - 'Did I receive Rahul's email?' -> CHECK_INBOX (not SEND_EMAIL)
    - 'Is Rahul free tomorrow?' -> CHECK_AVAILABILITY (not CREATE_EVENT)
    - 'Where is my report?' -> SEARCH_FILES (not UPLOAD_FILE)
    - 'Can you delete the folder?' -> CLARIFICATION_REQUIRED (not immediate deletion)
    """
    DriveTransport._MOCK_DRIVE_STORE.clear()

    # 1. Folder inquiry
    res1 = UnifiedGoalRouter.execute_goal("Is the folder pmnr available?", simulate=True)
    assert res1.plan[0]["action"] == "CHECK_FOLDER_EXISTS"
    assert len(DriveTransport._MOCK_DRIVE_STORE) == 0

    # 2. Gmail inquiry
    res2 = UnifiedGoalRouter.execute_goal("Did I receive Rahul's email?", simulate=True)
    assert res2.plan[0]["action"] == "CHECK_INBOX"
    assert res2.status == ExecutionStatus.COMPLETED

    # 3. Calendar inquiry
    res3 = UnifiedGoalRouter.execute_goal("Is Rahul free tomorrow?", simulate=True)
    assert res3.plan[0]["action"] == "CHECK_AVAILABILITY"
    assert res3.status == ExecutionStatus.COMPLETED

    # 4. Drive search inquiry
    res4 = UnifiedGoalRouter.execute_goal("Where is my report?", simulate=True)
    assert res4.plan[0]["action"] == "SEARCH_FILES"
    assert res4.status == ExecutionStatus.COMPLETED

    # 5. Destructive action protection
    res5 = UnifiedGoalRouter.execute_goal("Can you delete the folder?", simulate=True)
    assert res5.status == ExecutionStatus.CLARIFICATION_REQUIRED
    assert res5.final_verdict == FinalVerdict.CLARIFICATION_NEEDED


# ==============================================================================
# CATEGORY 4: CANONICAL GOAL CONTRACT CONSISTENCY GATE
# ==============================================================================

def test_consistency_gate_blocks_stopword_parameters():
    """
    Consistency gate must block any execution where parameters are prepositions or stopwords.
    """
    # Drive with stopword folder_name = 'in'
    c1 = GoalContractConsistencyGate.validate(
        raw_goal="create a folder in Drive named pmnr3",
        workflow=WorkflowType.DRIVE,
        action="CREATE_FOLDER",
        extracted_params={"folder_name": "in"},
    )
    assert not c1.is_consistent
    assert "Illegal folder name" in c1.reason

    # Gmail with stopword recipient = 'to'
    c2 = GoalContractConsistencyGate.validate(
        raw_goal="send email to rahul@example.com",
        workflow=WorkflowType.GMAIL,
        action="SEND_EMAIL",
        extracted_params={"recipient": "to"},
    )
    assert not c2.is_consistent
    assert "Illegal recipient parameter" in c2.reason


def test_consistency_gate_blocks_mutation_for_inquiry():
    """
    Consistency gate must block mutating action if raw goal is an inquiry.
    """
    c = GoalContractConsistencyGate.validate(
        raw_goal="Is the folder pmnr available?",
        workflow=WorkflowType.DRIVE,
        action="CREATE_FOLDER",
        extracted_params={"folder_name": "pmnr"},
    )
    assert not c.is_consistent
    assert "Mutations are strictly prohibited for inquiry goals" in c.reason


def test_phase_8_semantic_execution_gate_stops_before_drive():
    """
    PHASE 8: If User Intent: CREATE_FOLDER('pmnr3'), but proposed contract: CREATE_FOLDER('in')
    STOP BEFORE DRIVE. Zero mutation executed on Drive.
    """
    DriveTransport._MOCK_DRIVE_STORE.clear()
    res = UnifiedGoalRouter._execute_drive_single(
        goal_id="test_gate_01",
        raw_goal="create a folder in Drive named pmnr3",
        user_email="manju.papasani@gmail.com",
        meta={"action": "CREATE_FOLDER", "target_folder": "in"},
        force_fail=False,
    )
    assert res.status == ExecutionStatus.FAILED
    assert res.final_verdict == FinalVerdict.SEMANTIC_MISMATCH
    assert "Consistency check failed" in res.summary
    assert len(DriveTransport._MOCK_DRIVE_STORE) == 0  # Drive mutation was BLOCKED!


def test_phase_9_final_verification_requires_intended_state():
    """
    PHASE 9: Even if Drive creates folder 'in', final result must NEVER be TRUE_COMPLETION
    for a goal requesting 'pmnr3'. Semantic verification blocks false completion.
    """
    DriveTransport._MOCK_DRIVE_STORE.clear()
    # Pre-seed folder 'in' to simulate Drive creating the wrong object
    DriveTransport._create_folder({"folder_name": "in"}, credentials=None, simulate=True)

    # Attempt goal to create 'pmnr3' with a corrupted execution metadata pointing to 'in'
    res = UnifiedGoalRouter._execute_drive_single(
        goal_id="test_gate_02",
        raw_goal="create a folder in Drive named pmnr3",
        user_email="manju.papasani@gmail.com",
        meta={"action": "CREATE_FOLDER", "target_folder": "in"},
        force_fail=False,
    )
    # Must NEVER be TRUE_COMPLETION
    assert res.final_verdict != FinalVerdict.TRUE_COMPLETION
    assert res.status == ExecutionStatus.FAILED


# ==============================================================================
# CATEGORY 26: MANDATORY GMAIL REGRESSION
# ==============================================================================

def test_gmail_mandatory_regression_typo_and_semantic_truth():
    """
    CRITICAL REGRESSION:
    'send mail to 2024cse.r270@svce.edu.in from manju.papasani@gmail.com regading getting an offer letter from microsoft company'
    Must:
    1. Correct harmless spelling ('regading' -> 'regarding')
    2. Preserve factual meaning without hallucinating false commitments
    3. Generate non-fragmented professional sentences
    4. Pass semantic verification
    """
    goal = "send mail to 2024cse.r270@svce.edu.in from manju.papasani@gmail.com regading getting an offer letter from microsoft company"

    draft = GmailGoalCompiler.compile_draft(goal)
    assert "regading" not in draft.body.lower()
    assert "regading" not in draft.subject.lower()
    assert draft.recipient_email == "2024cse.r270@svce.edu.in"
    assert draft.sender_email == "manju.papasani@gmail.com"

    # Verify no raw sentence fragments like 'From.' or 'To.'
    assert "at from." not in draft.body.lower()
    assert "from." not in draft.body

    # Verify semantic verifier passes
    sem = SemanticVerifier.verify_gmail_semantics(
        raw_goal=goal,
        recipient=draft.recipient_email,
        sender=draft.sender_email,
        subject=draft.subject,
        body=draft.body,
    )
    assert sem.is_verified, f"Semantic verification failed: {sem.issues}"


# ==============================================================================
# CATEGORY 27: MANDATORY CALENDAR REGRESSION
# ==============================================================================

def test_calendar_mandatory_regression_typo_and_temporal():
    """
    CRITICAL REGRESSION:
    'schedule meeting with Rahul tommorow at 10'
    Must resolve 'tommorow' to tomorrow, 10 to 10:00 AM, and link attendee.
    """
    contract = CalendarGoalCompiler.compile("schedule meeting with Rahul tommorow at 10")
    assert contract.temporal_anchor is not None
    assert contract.start_iso is not None
    assert "10:00" in contract.start_iso
    assert len(contract.attendees) > 0
    assert contract.attendees[0].display_name.lower() == "rahul"


# ==============================================================================
# CATEGORY 5, 6 & 14: CONVERSATION CONTEXT & MULTI-TURN APPROVAL
# ==============================================================================

def test_conversation_context_preservation_and_approval():
    """
    Context must not be replaced by latest user message.
    'approved' must resolve to the active goal rather than becoming a new goal.
    """
    cid = "test_conv_hardening_01"

    # Turn 1: User initiates email draft (requiring approval)
    res1 = UnifiedGoalRouter.execute_goal(
        user_goal="draft an email to rahul@example.com about project update",
        conversation_id=cid,
        simulate=True,
    )
    assert res1.status == ExecutionStatus.AWAITING_APPROVAL
    token = res1.approval_token
    assert token is not None

    # Turn 2: User responds with conversational approval 'approved'
    resolution = ConversationContextResolver.resolve_message(cid, "approved")
    assert resolution.message_type == ConversationMessageType.APPROVAL
    assert resolution.context.original_goal == "draft an email to rahul@example.com about project update"

    # Turn 3: Execute approval continuation
    res2 = UnifiedGoalRouter.execute_goal(
        user_goal="approved",
        conversation_id=cid,
        token=token,
        simulate=True,
    )
    assert res2.status == ExecutionStatus.COMPLETED
    assert res2.final_verdict == FinalVerdict.TRUE_COMPLETION


# ==============================================================================
# STRICT INTENT RULE: ONE USER ACTION = ONE WORKFLOW
# ==============================================================================

def test_strict_intent_single_action_rule():
    """
    CRITICAL ARCHITECTURAL PRINCIPLE:
    - If user clearly says schedule, do Calendar ONLY.
    - If user clearly says send/mail/email, do Gmail ONLY.
    - Do not automatically combine workflows just because both could be useful.
    - Combine ONLY when the user explicitly requests multiple actions.
    - Never infer an additional action (e.g., schedule does NOT email; folder creation does NOT share).
    """
    # 1. Schedule only -> Calendar only
    wf1, meta1 = UnifiedGoalRouter.classify_goal("Schedule a meeting with Manjunath tomorrow at 12 PM.")
    assert wf1 == WorkflowType.CALENDAR
    res1 = UnifiedGoalRouter.execute_goal("Schedule a meeting with Rahul tomorrow at 12 PM.", simulate=True)
    assert res1.workflow == WorkflowType.CALENDAR
    assert len(res1.steps) == 1
    assert res1.steps[0].workflow == "CALENDAR"

    # 2. Email only -> Gmail only
    wf2, meta2 = UnifiedGoalRouter.classify_goal("Send Manjunath an email about my leave.")
    assert wf2 == WorkflowType.GMAIL
    res2_clarify = UnifiedGoalRouter.execute_goal("Send Manjunath an email about my leave.", simulate=True)
    assert res2_clarify.workflow == WorkflowType.GMAIL
    assert res2_clarify.status == ExecutionStatus.CLARIFICATION_REQUIRED

    res2 = UnifiedGoalRouter.execute_goal("Send rahul@example.com an email saying I will be on leave tomorrow", simulate=True)
    assert res2.workflow == WorkflowType.GMAIL
    assert len(res2.steps) == 1
    assert res2.steps[0].workflow == "GMAIL"

    # 3. Explicit Multi-Action -> Multi-Workflow
    wf3, meta3 = UnifiedGoalRouter.classify_goal("Schedule a meeting with Manjunath tomorrow at 12 PM and email him the details.")
    assert wf3 == WorkflowType.MULTI_WORKFLOW
    res3 = UnifiedGoalRouter.execute_goal("Schedule a meeting with Rahul tomorrow at 12 PM and email him the details.", simulate=True)
    assert res3.workflow == WorkflowType.MULTI_WORKFLOW
    assert len(res3.steps) == 2
    assert res3.steps[0].workflow == "CALENDAR"
    assert res3.steps[1].workflow == "GMAIL"

    # 4. Schedule with Rahul -> Calendar only (NEVER schedule + email)
    wf4, _ = UnifiedGoalRouter.classify_goal("Schedule a meeting with Rahul.")
    assert wf4 == WorkflowType.CALENDAR

    # 5. Send Rahul an email -> Gmail only (NEVER send email + create calendar event)
    wf5, _ = UnifiedGoalRouter.classify_goal("Send Rahul an email.")
    assert wf5 == WorkflowType.GMAIL

    # 6. Create folder in Drive -> Drive only (NEVER share automatically)
    wf6, _ = UnifiedGoalRouter.classify_goal("Create a folder in Drive.")
    assert wf6 == WorkflowType.DRIVE

    # 7. Topic noun in prepositional phrase does NOT hijack workflow:
    # "Send Rahul an email about our meeting" -> GMAIL only
    wf7, _ = UnifiedGoalRouter.classify_goal("Send Rahul an email about our meeting")
    assert wf7 == WorkflowType.GMAIL

    # "Schedule a meeting with Rahul to discuss the email" -> CALENDAR only
    wf8, _ = UnifiedGoalRouter.classify_goal("Schedule a meeting with Rahul to discuss the email")
    assert wf8 == WorkflowType.CALENDAR

    # 8. Unsupported domain (e.g. restaurant) -> UNSUPPORTED, never fakes external action
    wf9, _ = UnifiedGoalRouter.classify_goal("Book a restaurant.")
    assert wf9 == WorkflowType.UNSUPPORTED


def test_gmail_meeting_notice_structure_and_semantic_verification():
    """
    CRITICAL ACCEPTANCE TEST:
    'send an email to 2024cse.r270@svce.edu.in saying the meeting is tomorrow at 10'

    Intended structure:
    From: manju.papasani@gmail.com
    To: 2024cse.r270@svce.edu.in
    Subject: Meeting Tomorrow at 10 AM
    Body:
    Hi,
    The meeting is tomorrow at 10 AM.
    Best regards,
    Manju

    Invariants verified:
    - Gmail only (No Calendar event created)
    - 'meeting tomorrow at 10' is email content, NOT a Calendar command
    - Zero false attachments (no 'attached/enclosed' phrasing)
    - Semantic verifier checks From + To + Subject + Body meaning
    """
    goal = "send an email to 2024cse.r270@svce.edu.in saying the meeting is tomorrow at 10"

    # 1. Routing invariant: Strictly Gmail only
    wf, meta = UnifiedGoalRouter.classify_goal(goal)
    assert wf == WorkflowType.GMAIL

    # 2. End-to-end execution
    res = UnifiedGoalRouter.execute_goal(goal, user_email="manju.papasani@gmail.com", simulate=True)
    assert res.workflow == WorkflowType.GMAIL
    assert res.status == ExecutionStatus.COMPLETED
    assert res.final_verdict == FinalVerdict.TRUE_COMPLETION
    assert len(res.steps) == 1
    assert res.steps[0].workflow == "GMAIL"

    # 3. Structural fields
    details = res.steps[0].details
    assert details.get("sender") == "manju.papasani@gmail.com"
    assert details.get("recipient") == "2024cse.r270@svce.edu.in"
    assert details.get("subject") == "Meeting Tomorrow at 10 AM"

    body_text = details.get("body", "")
    assert "Hi," in body_text
    assert "The meeting is tomorrow at 10 AM." in body_text
    assert "Best regards,\nManju" in body_text

    # 4. Zero False Attachment invariant
    assert "attached" not in body_text.lower()
    assert "enclosed" not in body_text.lower()

    # 5. Semantic verifier proof
    assert res.verification.get("semantic_verified") is True
    assert res.verification.get("semantic_issues") == []
