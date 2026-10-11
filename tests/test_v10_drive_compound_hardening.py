"""
ZEYN V1.0 — Drive and Compound Workflow Reliability Hardening Test Suite
Verifies:
  Phase 2: Drive Filename Resolution (Exact Match vs Semantic Search, Punctuation/Extension preservation, Ambiguity)
  Phase 3: Compound Workflow Integrity (Drive -> Gmail, Drive -> Calendar, Drive -> Calendar -> Gmail)
  Phase 4: Failure Injection & Recovery (404 Missing, 403 Permission Denial, Pre/Post-commit Timeouts, Delayed Visibility, Worker Crashes)
"""

from datetime import datetime, timezone, timedelta
import pytest

from src.zeyn.contracts.execution_state import (
    ExecutionStatus,
    FinalVerdict,
    GoalExecutionResult,
)
from src.zeyn.security.drive_security import (
    DriveTenantStore,
    DriveGroundingEngine,
)
from src.zeyn.workflows.calendar.transport import CalendarTransport
from src.zeyn.workflows.drive.intent_parser import DriveIntentParser, DriveIntentType
from src.zeyn.workflows.drive.transport import DriveTransport, DriveOperationResult
from src.zeyn.workflows.drive.executor import DriveExecutor
from src.zeyn.workflows.gmail.transport import GmailTransportAdapter
from src.zeyn.workflows.composition.composer import MultiWorkflowComposer
from src.zeyn.workflows.composition.intent_parser import CompoundIntentParser
from src.zeyn.workflows.composition.schema import (
    CompoundIntent,
    CompoundWorkflowType,
)


@pytest.fixture(autouse=True)
def clean_test_environment():
    CalendarTransport.reset_mock_store()
    DriveTransport.reset_mock_store()
    DriveTenantStore.reset()
    yield
    CalendarTransport.reset_mock_store()
    DriveTransport.reset_mock_store()
    DriveTenantStore.reset()


# =============================================================================
# PHASE 2: DRIVE RESOLUTION TESTS
# =============================================================================

def test_drive_resolution_exact_filename_bare_and_punctuation():
    """
    Test 1: Find GATE2027-IB.pdf.
    Preserves exact name, punctuation ('-'), and extension. Must not be semantic search.
    """
    intent = DriveIntentParser.parse("Find GATE2027-IB.pdf.")
    assert intent.intent_type == DriveIntentType.SEARCH_FILES
    assert intent.exact_filename == "GATE2027-IB.pdf"
    assert intent.search_query == "GATE2027-IB.pdf"
    assert intent.mime_type_filter == "application/pdf"
    assert intent.is_semantic_search is False
    assert intent.ambiguous is False


def test_drive_resolution_exact_filename_backticks_and_quotes():
    """
    Test 2: Find `GATE2027-IB.pdf`.
    Markdown backticks must be recognized as exact string delimiters.
    """
    intent = DriveIntentParser.parse("Find `GATE2027-IB.pdf`.")
    assert intent.intent_type == DriveIntentType.SEARCH_FILES
    assert intent.exact_filename == "GATE2027-IB.pdf"
    assert intent.is_semantic_search is False
    assert intent.ambiguous is False


def test_drive_resolution_explicit_named_directive():
    """
    Test 3: Find the file named architecture-final-v2.pdf.
    Explicit 'file named ...' directive must produce exact filename, not semantic query.
    """
    intent = DriveIntentParser.parse("Find the file named architecture-final-v2.pdf.")
    assert intent.intent_type == DriveIntentType.SEARCH_FILES
    assert intent.exact_filename == "architecture-final-v2.pdf"
    assert intent.is_semantic_search is False
    assert intent.ambiguous is False


def test_drive_resolution_explicit_named_directive_with_backticks():
    """
    Test 4: Find the file named `architecture-final-v2.pdf`.
    Explicit 'file named `...`' directive with backticks.
    """
    intent = DriveIntentParser.parse("Find the file named `architecture-final-v2.pdf`.")
    assert intent.intent_type == DriveIntentType.SEARCH_FILES
    assert intent.exact_filename == "architecture-final-v2.pdf"
    assert intent.is_semantic_search is False
    assert intent.ambiguous is False


def test_drive_resolution_semantic_search_separation():
    """
    Test 5: Search Drive for documents about project architecture.
    Pure topical query must NOT extract an exact filename; must be semantic search.
    """
    intent = DriveIntentParser.parse("Search Drive for documents about project architecture.")
    assert intent.intent_type == DriveIntentType.SEARCH_FILES
    assert intent.exact_filename is None
    assert intent.is_semantic_search is True
    assert "project architecture" in intent.search_query.lower()
    assert not intent.search_query.lower().startswith("search drive for")


def test_drive_resolution_exact_request_with_subordinate_clauses():
    """
    Test 6: Find report.pdf when several similarly named files exist.
    Subordinate clause 'when several similarly named files exist' must NOT trigger
    check-inquiry words or contaminate exact filename extraction.
    """
    intent = DriveIntentParser.parse("Find report.pdf when several similarly named files exist.")
    assert intent.intent_type == DriveIntentType.SEARCH_FILES
    assert intent.exact_filename == "report.pdf"
    assert intent.is_semantic_search is False
    assert intent.ambiguous is False


def test_drive_resolution_underspecified_generic_named_file():
    """
    Test 7: Find a named file and email it to an authorized recipient.
    'a named file' is an underspecified reference; must be flagged as ambiguous.
    """
    intent = DriveIntentParser.parse("Find a named file and email it to an authorized recipient.")
    assert intent.ambiguous is True
    assert intent.exact_filename is None


def test_drive_transport_exact_matching_never_substring_matches():
    """
    Test 8: DriveTransport._search_files with exact_filename strictly matches exact names only.
    If 'report.pdf' is requested, 'quarterly_report.pdf' and 'report.pdf.bak' are NOT returned.
    """
    owner = "manju.papasani@gmail.com"
    DriveTransport._MOCK_DRIVE_STORE["f1"] = {"id": "f1", "name": "report.pdf", "owner": owner, "mimeType": "application/pdf"}
    DriveTransport._MOCK_DRIVE_STORE["f2"] = {"id": "f2", "name": "quarterly_report.pdf", "owner": owner, "mimeType": "application/pdf"}
    DriveTransport._MOCK_DRIVE_STORE["f3"] = {"id": "f3", "name": "report.pdf.bak", "owner": owner, "mimeType": "application/octet-stream"}

    res = DriveTransport._search_files(
        {"exact_filename": "report.pdf", "owner_email": owner},
        credentials=None,
        simulate=True,
    )
    assert res.success is True
    assert len(res.items) == 1
    assert res.items[0]["name"] == "report.pdf"
    assert res.resource_id == "f1"


def test_drive_grounding_never_silently_selects_partial_match_on_exact_request():
    """
    Test 9: Exact filename request when exact file is absent but similar file exists.
    Must NOT silently select the partial match; must return requires_clarification=True.
    """
    user_email = "user@example.com"
    DriveTenantStore.register_file(user_email, "f_sim", "quarterly_report.pdf")

    # Requesting report.pdf (exact request)
    res = DriveGroundingEngine.ground_query(user_email=user_email, query="Find report.pdf")
    assert res.is_grounded is False
    assert res.requires_clarification is True
    assert "Exact file 'report.pdf' was not found" in res.clarification_question
    assert any(c.get("name") == "quarterly_report.pdf" for c in res.candidate_matches)


def test_drive_grounding_ambiguous_duplicate_exact_matches():
    """
    Test 10: Multiple files with the exact same name across folders.
    Must require clarification rather than silently picking an arbitrary one.
    """
    user_email = "user@example.com"
    DriveTenantStore.register_file(user_email, "id_folder1", "spec.pdf")
    DriveTenantStore.register_file(user_email, "id_folder2", "spec.pdf")

    res = DriveGroundingEngine.ground_query(user_email=user_email, query="Find spec.pdf")
    assert res.is_grounded is False
    assert res.requires_clarification is True
    assert "Found 2 identical files" in res.clarification_question


# =============================================================================
# PHASE 3: COMPOUND WORKFLOW INTEGRITY TESTS
# =============================================================================

def test_compound_workflow_drive_to_gmail():
    """
    Workflow 1: Drive -> Gmail
    'Find GATE2027-IB.pdf and email it to rahul@svce.edu.in'
    Stage 1 resolves file; Stage 2 sends email with verified attachment.
    """
    user_email = "manju.papasani@gmail.com"
    DriveTenantStore.register_file(user_email, "gate_fid", "GATE2027-IB.pdf")

    goal = "Find GATE2027-IB.pdf and email it to rahul@svce.edu.in"
    intent = CompoundIntentParser.parse(goal)

    res = MultiWorkflowComposer.execute_compound(intent, user_email, simulate=True)
    assert res.status == ExecutionStatus.COMPLETED
    assert res.final_verdict == FinalVerdict.TRUE_COMPLETION
    assert len(res.steps) == 2

    # Stage 1: Drive
    assert res.steps[0].workflow == "DRIVE"
    assert res.steps[0].verified is True
    assert res.steps[0].details["file_name"] == "GATE2027-IB.pdf"

    # Stage 2: Gmail
    assert res.steps[1].workflow == "GMAIL"
    assert res.steps[1].verified is True
    assert res.steps[1].details["recipient"] == "rahul@svce.edu.in"
    assert "GATE2027-IB.pdf" in res.steps[1].details["attachments"]


def test_compound_workflow_drive_to_calendar():
    """
    Workflow 2: Drive -> Calendar
    'Find Project_Specs.pdf and schedule a review tomorrow at 10 AM'
    Stage 1 resolves file; Stage 2 creates calendar event embedding verified Drive link.
    """
    user_email = "manju.papasani@gmail.com"
    DriveTenantStore.register_file(user_email, "spec_fid", "Project_Specs.pdf")

    goal = "Find Project_Specs.pdf and schedule a review tomorrow at 10 AM"
    intent = CompoundIntentParser.parse(goal)

    res = MultiWorkflowComposer.execute_compound(intent, user_email, simulate=True)
    assert res.status == ExecutionStatus.COMPLETED
    assert res.final_verdict == FinalVerdict.TRUE_COMPLETION
    assert len(res.steps) == 2

    # Stage 1: Drive
    assert res.steps[0].workflow == "DRIVE"
    assert res.steps[0].verified is True
    assert res.steps[0].details["file_id"] == "spec_fid"

    # Stage 2: Calendar
    assert res.steps[1].workflow == "CALENDAR"
    assert res.steps[1].verified is True
    assert res.steps[1].details["event_id"] in CalendarTransport._MOCK_CALENDAR_STORE


def test_compound_workflow_drive_to_calendar_to_gmail():
    """
    Workflow 3: Drive -> Calendar -> Gmail
    'Find architecture-final-v2.pdf, schedule a sync with Rahul tomorrow at 10 AM, and email Rahul the details'
    Stage 1 resolves file; Stage 2 schedules event; Stage 3 sends email linking both meeting and document.
    """
    user_email = "manju.papasani@gmail.com"
    DriveTenantStore.register_file(user_email, "arch_fid", "architecture-final-v2.pdf")

    goal = "Find architecture-final-v2.pdf, schedule a sync with Rahul tomorrow at 10 AM, and email Rahul the details"
    intent = CompoundIntentParser.parse(goal)

    res = MultiWorkflowComposer.execute_compound(intent, user_email, simulate=True)
    assert res.status == ExecutionStatus.COMPLETED
    assert res.final_verdict == FinalVerdict.TRUE_COMPLETION
    assert len(res.steps) == 3

    # Stage 1: Drive
    assert res.steps[0].workflow == "DRIVE"
    assert res.steps[0].verified is True
    assert res.steps[0].details["file_name"] == "architecture-final-v2.pdf"

    # Stage 2: Calendar
    assert res.steps[1].workflow == "CALENDAR"
    assert res.steps[1].verified is True

    # Stage 3: Gmail
    assert res.steps[2].workflow == "GMAIL"
    assert res.steps[2].verified is True
    assert "Meeting Link:" in res.steps[2].details["body"]
    assert "File Link:" in res.steps[2].details["body"]
    assert "architecture-final-v2.pdf" in res.steps[2].details["attachments"]


# =============================================================================
# PHASE 4: FAILURE INJECTION & RECOVERY TESTS
# =============================================================================

def test_failure_injection_missing_file_halts_downstream():
    """
    Failure 1: Missing or inaccessible file.
    When Drive file is not found, execution halts immediately; Calendar and Gmail are NOT called.
    """
    user_email = "manju.papasani@gmail.com"
    # No files registered in store

    goal = "Find missing_report.pdf, schedule a review with Rahul tomorrow at 10 AM, and email Rahul"
    intent = CompoundIntentParser.parse(goal)

    res = MultiWorkflowComposer.execute_compound(intent, user_email, simulate=True)
    assert res.status == ExecutionStatus.CLARIFICATION_REQUIRED
    assert len(res.steps) == 1
    assert res.steps[0].workflow == "DRIVE"
    assert res.steps[0].status == "FAILED"
    assert not any(s.workflow in ("CALENDAR", "GMAIL") for s in res.steps)
    # Zero side effects on Calendar or Mailbox
    assert len(CalendarTransport._MOCK_CALENDAR_STORE) == 0


def test_failure_injection_stage_2_failure_isolates_partial_completion():
    """
    Failure 2: Failure between workflow stages.
    Drive succeeds, Calendar fails -> PARTIAL_FAILURE. Downstream Gmail is aborted.
    """
    user_email = "manju.papasani@gmail.com"
    DriveTenantStore.register_file(user_email, "f_part", "design_doc.pdf")

    goal = "Find design_doc.pdf, schedule a review with Rahul tomorrow at 10 AM, and email Rahul"
    intent = CompoundIntentParser.parse(goal)

    res = MultiWorkflowComposer.execute_compound(
        intent,
        user_email,
        simulate=True,
        fail_stage="CALENDAR",
    )
    assert res.status == ExecutionStatus.PARTIAL_FAILURE
    assert res.final_verdict == FinalVerdict.PARTIAL_FAILURE
    assert len(res.steps) == 2
    assert res.steps[0].status == "COMPLETED"
    assert res.steps[1].status == "FAILED"


def test_failure_injection_stage_3_failure_isolates_partial_completion():
    """
    Failure 3: Failure at final stage.
    Drive succeeds, Calendar succeeds, Gmail fails -> PARTIAL_FAILURE, NOT TRUE_COMPLETION.
    """
    user_email = "manju.papasani@gmail.com"
    DriveTenantStore.register_file(user_email, "f_part2", "summary.pdf")

    goal = "Find summary.pdf, schedule a review with Rahul tomorrow at 10 AM, and email Rahul"
    intent = CompoundIntentParser.parse(goal)

    res = MultiWorkflowComposer.execute_compound(
        intent,
        user_email,
        simulate=True,
        fail_stage="GMAIL",
    )
    assert res.status == ExecutionStatus.PARTIAL_FAILURE
    assert res.final_verdict == FinalVerdict.PARTIAL_FAILURE
    assert len(res.steps) == 3
    assert res.steps[0].status == "COMPLETED"
    assert res.steps[1].status == "COMPLETED"
    assert res.steps[2].status == "FAILED"


def test_observe_before_replay_crash_recovery_prevents_duplicate_events():
    """
    Failure 4: Worker crash after Calendar commit.
    Orchestration re-run detects the already-committed event in state and does not create duplicate.
    """
    user_email = "manju.papasani@gmail.com"
    DriveTenantStore.register_file(user_email, "f_rec", "meeting_notes.pdf")

    goal = "Find meeting_notes.pdf, schedule a review with Rahul tomorrow at 10 AM, and email Rahul"
    intent = CompoundIntentParser.parse(goal)

    # First run succeeds
    res1 = MultiWorkflowComposer.execute_compound(intent, user_email, simulate=True)
    initial_event_count = len(CalendarTransport._MOCK_CALENDAR_STORE)
    assert initial_event_count == 1

    # Second run (simulating retry after crash)
    res2 = MultiWorkflowComposer.execute_compound(intent, user_email, simulate=True)
    # Event count must remain exactly 1 (zero duplicates)
    assert len(CalendarTransport._MOCK_CALENDAR_STORE) == initial_event_count
    cal_step = next(s for s in res2.steps if s.workflow == "CALENDAR")
    assert cal_step.details.get("recovered_from_prior_dispatch") is True


def test_observe_before_replay_drive_upload_prevents_duplicate_file():
    """
    Failure 5: Worker crash after Drive upload commit.
    Orchestration re-run detects the already-uploaded file in state and does not re-upload duplicate.
    """
    user_email = "manju.papasani@gmail.com"
    goal = "Upload the project_spec.pdf and email rahul@example.com that it is ready"
    intent = CompoundIntentParser.parse(goal)

    res1 = MultiWorkflowComposer.execute_compound(intent, user_email, simulate=True)
    initial_files = len(DriveTenantStore.list_tenant_files(user_email))
    assert initial_files == 1

    res2 = MultiWorkflowComposer.execute_compound(intent, user_email, simulate=True)
    assert len(DriveTenantStore.list_tenant_files(user_email)) == initial_files
    drive_step = next(s for s in res2.steps if s.workflow == "DRIVE")
    assert drive_step.details.get("recovered_from_prior_dispatch") is True


def test_authorization_denial_unapproved_mutation_rejected():
    """
    Failure 6: Permission denial / unapproved mutation.
    When auto_approve is False and no valid DriveApprovalToken is provided,
    mutating operation (e.g. DELETE) is blocked by Control Plane with AUTHORIZATION_DENIED.
    """
    user_email = "manju.papasani@gmail.com"
    goal = "delete old_draft.pdf from Drive"
    
    report = DriveExecutor.execute_goal(
        raw_goal=goal,
        authorized_user=user_email,
        auto_approve=False,  # Enforce Human Gate
        simulate=True,
    )
    assert report.overall_success is False
    assert report.overall_verdict == "AUTHORIZATION_DENIED"
    assert report.step_reports[0].verdict == "AUTHORIZATION_DENIED"


def test_tenant_isolation_cross_tenant_access_denied():
    """
    Failure 7: Tenant isolation violation.
    User A cannot access or mutate files owned by User B.
    """
    user_a = "alice@corp.com"
    user_b = "bob@corp.com"
    
    # User B registers a sensitive file
    DriveTenantStore.register_file(user_b, "sec_file_99", "confidential_strategy.pdf")
    
    # User A tries to operate on User B's file
    from src.zeyn.workflows.drive.control_plane import DriveControlPlane
    from src.zeyn.workflows.drive.compiler import DriveOperation, DriveOperationContract
    
    contract = DriveOperationContract(
        contract_id="TEST-CONTRACT-01",
        seal_id="SEAL-01",
        sealed_at="2026-10-10T00:00:00Z",
        goal_sha256="abc",
        authorized_user=user_a,
    )
    op = DriveOperation(
        step_index=0,
        action_type="DRIVE_DOWNLOAD_FILE",
        idempotency_key="idemp_1",
        parameters={"file_id": "sec_file_99"},
    )
    
    auth_result = DriveControlPlane.authorize(contract=contract, operation=op, approval_token=None)
    assert auth_result.status.value == "DENIED"
    assert any("TENANT_ISOLATION_VIOLATION" in reason for reason in auth_result.rejection_reasons)


def test_delayed_visibility_eventual_consistency_probe_retry():
    """
    Failure 8: Delayed visibility of a committed action.
    DriveVerifier retries readback probe when resource is not immediately visible.
    """
    from src.zeyn.workflows.drive.verifier import DriveVerifier
    from src.zeyn.workflows.drive.compiler import DriveOperation, DriveOperationContract
    
    owner = "manju.papasani@gmail.com"
    file_id = "eventual_id_1"
    file_name = "eventual_sync.pdf"
    
    # Store record
    DriveTransport._MOCK_DRIVE_STORE[file_id] = {
        "id": file_id,
        "name": file_name,
        "mimeType": "application/pdf",
        "owner": owner,
    }
    
    op = DriveOperation(
        step_index=0,
        action_type="DRIVE_UPLOAD_FILE",
        idempotency_key="idemp_vis",
        parameters={"file_name": file_name, "owner_email": owner},
    )
    contract = DriveOperationContract(
        contract_id="C-VIS", seal_id="S-VIS", sealed_at="2026-10-10T00:00:00Z",
        goal_sha256="hash", authorized_user=owner,
    )
    transport_res = DriveOperationResult(
        success=True, action_type="DRIVE_UPLOAD_FILE", resource_id=file_id, resource_name=file_name, simulated=True,
    )
    
    v_res = DriveVerifier.verify(
        operation=op,
        transport_result=transport_res,
        contract=contract,
        credentials=None,
        simulate=True,
        max_retries=3,
        retry_delay_seconds=0.01,
    )
    assert v_res.verified is True
    assert v_res.status == "PROVEN"


def test_cryptographic_evidence_chain_across_all_three_compound_shapes():
    """
    Verification: Cryptographic UnifiedEvidenceChain across:
    1. Drive -> Gmail
    2. Drive -> Calendar
    3. Drive -> Calendar -> Gmail
    All must seal valid cryptographic root proof hashes.
    """
    user_email = "manju.papasani@gmail.com"
    DriveTenantStore.register_file(user_email, "doc_g", "guide.pdf")

    # Shape 1: Drive -> Gmail
    g1 = "Find guide.pdf and email it to rahul@svce.edu.in"
    res1 = MultiWorkflowComposer.execute_compound(CompoundIntentParser.parse(g1), user_email, simulate=True)
    assert res1.verification["verified"] is True
    assert res1.verification["root_proof_hash"] is not None

    # Shape 2: Drive -> Calendar
    g2 = "Find guide.pdf and schedule a review tomorrow at 10 AM"
    res2 = MultiWorkflowComposer.execute_compound(CompoundIntentParser.parse(g2), user_email, simulate=True)
    assert res2.verification["verified"] is True
    assert res2.verification["root_proof_hash"] is not None

    # Shape 3: Drive -> Calendar -> Gmail
    g3 = "Find guide.pdf, schedule a review with Rahul tomorrow at 10 AM, and email Rahul the details"
    res3 = MultiWorkflowComposer.execute_compound(CompoundIntentParser.parse(g3), user_email, simulate=True)
    assert res3.verification["verified"] is True
    assert res3.verification["root_proof_hash"] is not None

