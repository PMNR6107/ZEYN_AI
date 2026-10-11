"""
ZEYN_AI — Integrated Product Cross-Service Acceptance Suite
Validates the interconnected Gmail, Calendar, and Drive application:
1. Calendar Full Lifecycle: Create -> Verify -> Lookup -> Update/Reschedule -> Verify -> Cancel -> Verify
2. Drive File Selection & Link Emailing via Gmail
3. Calendar Event Creation & Verified Meeting Link Emailing via Gmail
4. Cross-Service Dependency Enforcement & Partial Failure Propagation
5. Ambiguity Detection & Truthful Clarification Invariants
6. Control Plane Security & Mutation Boundary Protection
"""

import pytest
import uuid
from datetime import datetime, timezone

from src.zeyn.contracts.execution_state import ExecutionStatus, FinalVerdict
from src.zeyn.core.contracts.calendar_contract import (
    CalendarActionType,
    CalendarValidationStatus,
    CanonicalCalendarContract,
)
from src.zeyn.security.drive_security import DriveTenantStore
from src.zeyn.workflows.calendar.compiler import CalendarGoalCompiler
from src.zeyn.workflows.calendar.executor import CalendarExecutor
from src.zeyn.workflows.calendar.transport import CalendarTransport
from src.zeyn.workflows.calendar.verifier import CalendarVerifier
from src.zeyn.workflows.composition.composer import MultiWorkflowComposer
from src.zeyn.workflows.composition.intent_parser import CompoundIntentParser
from src.zeyn.workflows.composition.safety import CrossWorkflowSafetyGuard
from src.zeyn.workflows.composition.schema import (
    CompoundApprovalToken,
    CompoundIntent,
    CompoundWorkflowType,
)
from src.zeyn.workflows.drive.compiler import DriveOperation
from src.zeyn.workflows.drive.control_plane import DriveControlPlane, DriveAuthorizationStatus
from src.zeyn.workflows.drive.transport import DriveTransport
from src.zeyn.workflows.drive.verifier import DriveVerifier
from src.zeyn.workflows.gmail.transport import GmailTransportAdapter


@pytest.fixture(autouse=True)
def clean_environment():
    """Resets mock stores and safety ledgers before each test."""
    CalendarTransport.reset_mock_store()
    DriveTransport.reset_mock()
    CrossWorkflowSafetyGuard.reset_idempotency_ledger()
    DriveTenantStore._TENANT_FILES.clear()
    yield
    CalendarTransport.reset_mock_store()
    DriveTransport.reset_mock()
    CrossWorkflowSafetyGuard.reset_idempotency_ledger()
    DriveTenantStore._TENANT_FILES.clear()


# =========================================================================
# 1. CALENDAR EVENT LIFECYCLE (CREATE, LOOKUP, RESCHEDULE, CANCEL)
# =========================================================================

def test_calendar_event_creation_and_independent_readback():
    """Validates calendar event creation and independent T2 readback verification."""
    result = CalendarExecutor.execute_goal(
        raw_goal="Schedule a strategy review with rahul@example.com tomorrow at 3 PM for 45 minutes",
        simulate=True,
    )
    assert result.success is True
    assert result.status == "TRUE_COMPLETION"
    assert result.event_id is not None
    assert result.verification_result is not None
    assert result.verification_result.verified is True
    assert result.verification_result.status == "PROVEN"

    # Verify event exists in mock store
    store_record = CalendarTransport._MOCK_CALENDAR_STORE.get(result.event_id)
    assert store_record is not None
    assert store_record["summary"] == "Strategy Review" or "Strategy" in store_record["summary"]
    assert store_record["status"] == "confirmed"


def test_calendar_event_lookup_and_availability():
    """Validates event lookup without demanding scheduling dates."""
    # Pre-populate an event
    contract = CalendarGoalCompiler.compile("Schedule sprint planning tomorrow at 10 AM")
    disp = CalendarTransport.dispatch_create_event(contract, simulate=True)
    assert disp.success is True

    # Now ask to look up meetings
    lookup_contract = CalendarGoalCompiler.compile("What meetings do I have tomorrow?")
    assert lookup_contract.action in (CalendarActionType.LOOKUP_EVENT, CalendarActionType.CHECK_AVAILABILITY)
    assert len(lookup_contract.clarification_questions) == 0

    exec_res = CalendarExecutor.execute_contract(lookup_contract, simulate=True)
    assert exec_res.success is True
    assert exec_res.status == "TRUE_COMPLETION"
    assert len(exec_res.conflicts_detected) >= 1


def test_calendar_event_rescheduling_lifecycle():
    """Validates rescheduling an existing meeting to a new time with independent readback."""
    # Step 1: Create initial event
    create_res = CalendarExecutor.execute_goal(
        raw_goal="Schedule client demo tomorrow at 11 AM",
        simulate=True,
    )
    assert create_res.success is True
    evt_id = create_res.event_id

    # Step 2: Reschedule event to 4 PM
    resched_contract = CalendarGoalCompiler.compile(f"Reschedule event id {evt_id} to tomorrow at 4 PM")
    assert resched_contract.action == CalendarActionType.RESCHEDULE_EVENT
    assert resched_contract.target_event_id == evt_id

    resched_res = CalendarExecutor.execute_contract(resched_contract, simulate=True)
    assert resched_res.success is True
    assert resched_res.status == "TRUE_COMPLETION"

    # Step 3: Verify updated time in backend store
    updated_rec = CalendarTransport._MOCK_CALENDAR_STORE.get(evt_id)
    assert updated_rec is not None
    assert "16:00:00" in updated_rec["start"]["dateTime"]


def test_calendar_event_cancellation_lifecycle():
    """Validates event cancellation and verification that event is cancelled."""
    # Step 1: Create initial event
    create_res = CalendarExecutor.execute_goal(
        raw_goal="Schedule 1-on-1 with priya@example.com tomorrow at 2 PM",
        simulate=True,
    )
    assert create_res.success is True
    evt_id = create_res.event_id

    # Step 2: Cancel the event
    cancel_contract = CalendarGoalCompiler.compile(f"Cancel event {evt_id}")
    assert cancel_contract.action == CalendarActionType.CANCEL_EVENT
    assert cancel_contract.target_event_id == evt_id

    cancel_res = CalendarExecutor.execute_contract(cancel_contract, simulate=True)
    assert cancel_res.success is True
    assert cancel_res.status == "TRUE_COMPLETION"

    # Step 3: Independent verification of cancellation
    v_cancel = CalendarVerifier.verify_event_cancelled(evt_id, cancel_contract, simulate=True)
    assert v_cancel.verified is True
    assert v_cancel.status == "PROVEN"

    # In store, status must be cancelled
    assert CalendarTransport._MOCK_CALENDAR_STORE[evt_id]["status"] == "cancelled"


# =========================================================================
# 2. DRIVE FILE SELECTION AND EMAIL LINK SHARING WORKFLOW
# =========================================================================

def test_drive_file_selection_and_email_link_chain():
    """
    Selects a specific Drive file -> extracts its verified webViewLink ->
    drafts email containing link -> sends email -> independently verifies sent message.
    """
    user_email = "test.user@company.com"
    # Seed Drive with target document
    file_record = DriveTenantStore.register_file(
        owner_email=user_email,
        file_id="doc_q3_report_99",
        file_name="Q3_Financial_Report.pdf",
        mime_type="application/pdf",
        content=b"Sample quarterly financial statements",
    )

    goal = "Select the file Q3_Financial_Report.pdf in Drive and email its link to partner@external.com"
    intent = CompoundIntentParser.parse(goal)
    assert intent.workflow_type == CompoundWorkflowType.DRIVE_DOWNLOAD_AND_EMAIL
    assert intent.recipient_email == "partner@external.com"
    assert "Q3_Financial_Report.pdf" in intent.file_name

    approval_token = CompoundApprovalToken(
        token_id="tok_123",
        task_id="task_123",
        user_email=user_email,
        decision="APPROVED",
        workflow_type=intent.workflow_type.value,
        idempotency_key="key_share_1",
        signature="sig_mock",
    )

    result = MultiWorkflowComposer.execute_compound(
        intent=intent,
        user_email=user_email,
        token=approval_token,
        simulate=True,
    )

    assert result.status == ExecutionStatus.COMPLETED
    assert result.final_verdict == FinalVerdict.TRUE_COMPLETION
    assert len(result.steps) == 2

    # Step 1: Drive file resolution
    drive_step = result.steps[0]
    assert drive_step.workflow == "DRIVE"
    assert drive_step.verified is True
    assert drive_step.details["file_id"] == "doc_q3_report_99"

    # Step 2: Gmail dispatch with verified link
    gmail_step = result.steps[1]
    assert gmail_step.workflow == "GMAIL"
    assert gmail_step.verified is True
    assert "https://drive.google.com/file/d/doc_q3_report_99/view" in gmail_step.details["body"]


# =========================================================================
# 3. CALENDAR EVENT CREATION AND EMAIL CONFIRMATION WORKFLOW
# =========================================================================

def test_calendar_creation_and_email_confirmation_chain():
    """
    Creates a Calendar event -> verifies event state ->
    prepares email with verified meeting details -> sends email -> verifies sent email.
    """
    user_email = "organizer@example.com"
    goal = "Schedule a meeting with Rahul at 2024cse.r270@svce.edu.in tomorrow at 10 AM and email him the details"
    intent = CompoundIntentParser.parse(goal)
    assert intent.workflow_type == CompoundWorkflowType.CALENDAR_AND_EMAIL
    assert intent.recipient_email == "2024cse.r270@svce.edu.in"

    approval_token = CompoundApprovalToken(
        token_id="tok_456",
        task_id="task_456",
        user_email=user_email,
        decision="APPROVED",
        workflow_type=intent.workflow_type.value,
        idempotency_key="key_cal_mail_1",
        signature="sig_mock",
    )

    result = MultiWorkflowComposer.execute_compound(
        intent=intent,
        user_email=user_email,
        token=approval_token,
        simulate=True,
    )

    assert result.status == ExecutionStatus.COMPLETED
    assert result.final_verdict == FinalVerdict.TRUE_COMPLETION
    assert len(result.steps) == 2

    # Step 1: Calendar verified
    assert result.steps[0].workflow == "CALENDAR"
    assert result.steps[0].verified is True
    cal_event_id = result.steps[0].details["event_id"]

    # Step 2: Gmail verified with meeting link
    assert result.steps[1].workflow == "GMAIL"
    assert result.steps[1].verified is True
    assert cal_event_id in result.steps[1].details["body"]


# =========================================================================
# 4. CROSS-SERVICE DEPENDENCY & PARTIAL FAILURE PROPAGATION
# =========================================================================

def test_cross_service_partial_failure_propagation():
    """
    When Calendar succeeds but Gmail fails:
    Overall status MUST be PARTIAL_FAILURE, NEVER false completion.
    """
    user_email = "user@example.com"
    goal = "Schedule sync with bob@example.com tomorrow at 11 AM and email him confirmation"
    intent = CompoundIntentParser.parse(goal)

    token = CompoundApprovalToken(
        token_id="tok_fail",
        task_id="task_fail",
        user_email=user_email,
        decision="APPROVED",
        workflow_type=intent.workflow_type.value,
        idempotency_key="key_partial_fail",
        signature="sig_mock",
    )

    # Force failure on GMAIL stage
    result = MultiWorkflowComposer.execute_compound(
        intent=intent,
        user_email=user_email,
        token=token,
        simulate=True,
        fail_stage="GMAIL",
    )

    assert result.status == ExecutionStatus.PARTIAL_FAILURE
    assert result.final_verdict == FinalVerdict.PARTIAL_FAILURE
    assert result.verification["verified"] is False
    assert len(result.steps) == 2
    assert result.steps[0].status == "COMPLETED"
    assert result.steps[0].verified is True
    assert result.steps[1].status == "FAILED"
    assert result.steps[1].verified is False


def test_cross_service_replay_defense_and_idempotency():
    """Ensures duplicate replays of cross-service actions are blocked by idempotency guards."""
    user_email = "user@example.com"
    goal = "Schedule sync with charlie@example.com tomorrow at 2 PM and email him"
    intent = CompoundIntentParser.parse(goal)

    token1 = CompoundApprovalToken(
        token_id="tok_idem_1",
        task_id="task_idem_1",
        user_email=user_email,
        decision="APPROVED",
        workflow_type=intent.workflow_type.value,
        idempotency_key="key_idem_test",
        signature="sig_mock",
    )

    # First run succeeds
    res1 = MultiWorkflowComposer.execute_compound(intent, user_email, token1, simulate=True)
    assert res1.status == ExecutionStatus.COMPLETED

    # Second run with exact same parameters raises Idempotency guard and halts
    res2 = MultiWorkflowComposer.execute_compound(intent, user_email, token1, simulate=True)
    assert res2.status == ExecutionStatus.FAILED
    assert "Duplicate execution rejected" in (res2.error or "")


# =========================================================================
# 5. AMBIGUITY REJECTION AND TRUTHFUL CLARIFICATION INVARIANTS
# =========================================================================

def test_missing_recipient_triggers_clarification():
    """Ambiguous recipient without email or contact match halts with clarification required."""
    goal = "Send the proposal.pdf to the mystery person"
    intent = CompoundIntentParser.parse(goal)
    assert intent.ambiguous is True

    result = MultiWorkflowComposer.execute_compound(intent, "user@example.com", simulate=True)
    assert result.status == ExecutionStatus.CLARIFICATION_REQUIRED
    assert result.final_verdict == FinalVerdict.CLARIFICATION_NEEDED


def test_contradictory_intent_triggers_clarification():
    """Contradictory directives (e.g. haven't finished and completed) must not guess."""
    goal = "Schedule meeting with bob@example.com because we haven't completed the report that is completed"
    intent = CompoundIntentParser.parse(goal)
    assert intent.ambiguous is True

    result = MultiWorkflowComposer.execute_compound(intent, "user@example.com", simulate=True)
    assert result.status == ExecutionStatus.CLARIFICATION_REQUIRED
    assert result.final_verdict == FinalVerdict.CLARIFICATION_NEEDED


def test_calendar_cancel_missing_event_triggers_clarification():
    """Cancelling with no meeting topic, attendee, or ID asks which meeting to cancel."""
    contract = CalendarGoalCompiler.compile("Cancel the meeting")
    assert contract.action == CalendarActionType.CANCEL_EVENT
    assert contract.validation_status == CalendarValidationStatus.WAITING_FOR_USER
    assert any("Which meeting would you like to cancel?" in q for q in contract.clarification_questions)


# =========================================================================
# 6. DRIVE SECURITY & MUTATION BOUNDARY PROTECTION
# =========================================================================

def test_unsupported_drive_mutation_rejected_by_control_plane():
    """Mutating Drive permissions or arbitrary mutations remain held/disabled."""
    # Direct DRIVE_SHARE_FILE requires allowed domains and approval token
    op = DriveOperation(
        step_index=1,
        action_type="DRIVE_SHARE_FILE",
        idempotency_key="share_idem_1",
        parameters={"file_id": "file_123", "share_email": "attacker@unauthorized-domain.xyz"},
        description="Share file with unauthorized domain",
    )
    from src.zeyn.workflows.drive.compiler import DriveOperationContract
    contract = DriveOperationContract(
        contract_id="TEST-CONTRACT-01",
        seal_id="SEAL-01",
        sealed_at="2026-10-10T00:00:00Z",
        goal_sha256="abc",
        authorized_user="legit.user@company.com",
        raw_goal="Share file",
        operations=[op],
    )

    auth_res = DriveControlPlane.authorize(contract, op, approval_token=None)
    assert auth_res.status == DriveAuthorizationStatus.DENIED
    assert any("UNAUTHORIZED_ATTEMPT" in r or "DATA_EXFILTRATION_RISK" in r for r in auth_res.rejection_reasons)


# =========================================================================
# 7. FINAL RELEASE GAPS: FOLDER SHARING, DUPLICATE DISAMBIGUATION & FULL BODY
# =========================================================================

def test_drive_folder_selection_and_email_link_chain():
    """
    Selects a specific Drive folder -> extracts its verified webViewLink (folders URL) ->
    drafts email containing folder link -> sends email without binary attachment -> independently verifies.
    """
    user_email = "test.folder@company.com"
    folder_id = "fld_assets_canary_88"
    folder_name = "project_v1_assets"

    # Seed Drive with target folder (application/vnd.google-apps.folder)
    DriveTenantStore.register_file(
        owner_email=user_email,
        file_id=folder_id,
        file_name=folder_name,
        mime_type="application/vnd.google-apps.folder",
        description="Canary test folder",
    )

    goal = f"Select the folder {folder_name} in Drive and email its link to partner@external.com"
    intent = CompoundIntentParser.parse(goal)
    assert intent.workflow_type == CompoundWorkflowType.DRIVE_DOWNLOAD_AND_EMAIL
    assert intent.recipient_email == "partner@external.com"
    assert intent.file_name == folder_name
    assert intent.resource_type == "folder"

    approval_token = CompoundApprovalToken(
        token_id="tok_fld_123",
        task_id="task_fld_123",
        user_email=user_email,
        decision="APPROVED",
        workflow_type=CompoundWorkflowType.DRIVE_DOWNLOAD_AND_EMAIL.value,
        file_name=folder_name,
        recipient_email="partner@external.com",
        idempotency_key="idemp_fld_123",
        signature="sig_fld_valid",
    )

    res = MultiWorkflowComposer.execute_compound(
        intent=intent,
        token=approval_token,
        user_email=user_email,
        simulate=True,
    )

    assert res.status == ExecutionStatus.COMPLETED
    assert res.final_verdict == FinalVerdict.TRUE_COMPLETION
    assert len(res.steps) == 2

    # Step 1: Drive stage resolved folder and generated /drive/folders/ link
    drive_step = res.steps[0]
    assert drive_step.workflow == "DRIVE"
    assert drive_step.status == "COMPLETED"
    assert drive_step.verified is True
    assert drive_step.details["file_id"] == folder_id
    assert drive_step.details["resource_type"] == "folder"
    assert f"/drive/folders/{folder_id}" in drive_step.details["file_url"]

    # Step 2: Gmail stage sent email embedding folder link, NO file attachment
    gmail_step = res.steps[1]
    assert gmail_step.workflow == "GMAIL"
    assert gmail_step.status == "COMPLETED"
    assert gmail_step.verified is True
    assert f"/drive/folders/{folder_id}" in gmail_step.details["body"]
    assert "Google Drive link for folder" in gmail_step.details["body"]
    assert len(gmail_step.details["attachments"]) == 0  # Folders are not attached as files


def test_drive_duplicate_filenames_asks_focused_clarification():
    """
    When duplicate files exist with the identical name, ZEYN refuses to silently guess
    and asks a focused clarification listing candidates.
    """
    user_email = "test.disambig@company.com"
    fname = "financial_summary_2026.pdf"

    # Seed two files with identical name but different IDs
    DriveTenantStore.register_file(
        owner_email=user_email,
        file_id="fid_dup_001",
        file_name=fname,
        mime_type="application/pdf",
    )
    DriveTenantStore.register_file(
        owner_email=user_email,
        file_id="fid_dup_002",
        file_name=fname,
        mime_type="application/pdf",
    )

    goal = f"Select the file {fname} in Drive and email its link to auditor@firm.com"
    intent = CompoundIntentParser.parse(goal)

    approval_token = CompoundApprovalToken(
        token_id="tok_dup_123",
        task_id="task_dup_123",
        user_email=user_email,
        decision="APPROVED",
        workflow_type=CompoundWorkflowType.DRIVE_DOWNLOAD_AND_EMAIL.value,
        file_name=fname,
        recipient_email="auditor@firm.com",
        idempotency_key="idemp_dup_123",
        signature="sig_dup_valid",
    )

    res = MultiWorkflowComposer.execute_compound(
        intent=intent,
        token=approval_token,
        user_email=user_email,
        simulate=True,
    )

    assert res.status == ExecutionStatus.CLARIFICATION_REQUIRED
    assert res.final_verdict == FinalVerdict.CLARIFICATION_NEEDED
    assert "Found 2 identical files" in res.summary
    assert "fid_dup_001" in res.summary
    assert "fid_dup_002" in res.summary


def test_full_message_body_content_identity_verification():
    """
    Verifies that the entire dispatched email body matches the approved intent verbatim,
    not merely checking a 60-character snippet.
    """
    from mock_env.database import get_mock_session, AuditMailboxRecord
    from src.zeyn.workflows.gmail.compiler import EmailDraft
    from src.zeyn.workflows.gmail.transport import GmailTransportAdapter

    sender = "sender@company.com"
    recipient = "recipient@company.com"
    subject = "Confidential Q4 Strategy Briefing"
    body = (
        "Dear Executive Committee,\n\n"
        "Here is the approved strategic briefing document for Q4:\n"
        "- Objective A: Revenue Growth (+25%)\n"
        "- Objective B: Operational Efficiency (+15%)\n"
        "- Objective C: Zero Security Vulnerabilities\n\n"
        "Verified Link: https://drive.google.com/file/d/test_doc_full_body/view\n\n"
        "Sincerely,\nLeadership Team"
    )

    draft = EmailDraft(
        proposal_id="prop_full_body_01",
        message_id="msg_full_body_01",
        sender_email=sender,
        sender_name="Leadership",
        recipient_email=recipient,
        recipient_name="Executive",
        subject=subject,
        body=body,
        raw_goal="Send strategic briefing",
    )

    dispatch_res = GmailTransportAdapter.dispatch(draft=draft, force_mock=True)
    assert dispatch_res.success is True

    # Retrieve from authoritative storage
    mock_sess = get_mock_session()
    try:
        rec = mock_sess.query(AuditMailboxRecord).filter_by(message_id="msg_full_body_01").first()
        assert rec is not None
        # Full verbatim body comparison
        assert rec.body == body
        assert rec.subject == subject
        assert rec.recipient == recipient
        assert "Verified Link: https://drive.google.com/file/d/test_doc_full_body/view" in rec.body
        # Exact SHA-256 payload checksum matches
        assert rec.payload_checksum == draft.compute_payload_hash()
    finally:
        mock_sess.close()


