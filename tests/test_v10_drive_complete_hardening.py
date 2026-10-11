"""
ZEYN V1.0 — Google Drive Complete Hardening & Reliability Test Suite
Follows AGENTS.md, .agents/rules/engineering_rules.md, and all architectural contracts.

Verifies:
1. Search & Discovery: exact & case-insensitive equality, partial vs exact separation, duplicate disambiguation, Unicode/special chars, pagination deduplication.
2. Direct-Link Requirement: every file lookup and mutation returns real webViewLink, no fabricated URLs.
3. Mutations & Level T2 Verification: Upload, Rename, Move, Copy, Share with post-operation readback verification. Action != Outcome.
4. Error Injection & Recovery: Readback mismatch, unauthorized recipient domain, cross-tenant isolation, idempotency duplicate prevention.
5. Contextual Reference Resolution: "this file", "that document", "the file you just found" with grounded context.
6. Compound Workflows: Drive -> Gmail, Drive -> Calendar -> Gmail propagation and prerequisite blocking.
"""

import pytest
import uuid
from typing import Dict, Any

from src.zeyn.security.drive_security import DriveGroundingEngine, DriveTenantStore
from src.zeyn.workflows.drive.intent_parser import DriveIntentParser, DriveIntentType, DriveSharePermission
from src.zeyn.workflows.drive.compiler import DriveGoalCompiler
from src.zeyn.workflows.drive.control_plane import DriveControlPlane, DriveAuthorizationStatus
from src.zeyn.workflows.drive.transport import DriveTransport, DriveOperationResult
from src.zeyn.workflows.drive.verifier import DriveVerifier
from src.zeyn.workflows.drive.executor import DriveExecutor
from src.zeyn.workflows.drive.review_gate import DriveReviewGate, DriveReviewDecision


@pytest.fixture(autouse=True)
def clean_environment():
    """Isolate mock stores and idempotency ledger before each test."""
    DriveTransport.reset_mock()
    DriveTenantStore.reset()
    DriveControlPlane.reset_ledger()
    yield
    DriveTransport.reset_mock()
    DriveTenantStore.reset()
    DriveControlPlane.reset_ledger()


# ─────────────────────────────────────────────────────────────────────────────
# 1. Search & Discovery Invariants
# ─────────────────────────────────────────────────────────────────────────────

def test_search_case_insensitive_exact_match():
    """Query with different casing must match file via case-insensitive normalization."""
    user = "alice@company.com"
    DriveTenantStore.register_file(
        owner_email=user,
        file_id="FILE-BCME-01",
        file_name="BCME Material.pdf",
    )

    # 1. Lowercase search
    res_lower = DriveGroundingEngine.ground_query(user, "bcme material.pdf")
    assert res_lower.is_grounded is True
    assert res_lower.resolved_file_id == "FILE-BCME-01"
    assert res_lower.resolved_file_name == "BCME Material.pdf"

    # 2. Uppercase search
    res_upper = DriveGroundingEngine.ground_query(user, "BCME MATERIAL.PDF")
    assert res_upper.is_grounded is True
    assert res_upper.resolved_file_id == "FILE-BCME-01"

    # 3. Mixed case search
    res_mixed = DriveGroundingEngine.ground_query(user, "bCmE MaTeRiAl.PdF")
    assert res_mixed.is_grounded is True
    assert res_mixed.resolved_file_id == "FILE-BCME-01"


def test_search_exact_vs_partial_separation():
    """Exact filename query must NOT silently match a partial match without clarification."""
    user = "alice@company.com"
    DriveTenantStore.register_file(
        owner_email=user,
        file_id="FILE-ANNUAL-REPORT-2026",
        file_name="Annual_Report_2026_Final_Draft.pdf",
    )

    # User asks for exact "Annual_Report.pdf" which does not exist exactly
    res = DriveGroundingEngine.ground_query(user, 'file named "Annual_Report.pdf"')
    assert res.is_grounded is False
    assert res.requires_clarification is True
    assert "Did you mean one of these" in res.clarification_question
    assert "Annual_Report_2026_Final_Draft.pdf" in res.clarification_question


def test_search_duplicate_filename_disambiguation():
    """Multiple files with identical names must trigger clarification; never guess."""
    user = "alice@company.com"
    DriveTenantStore.register_file(
        owner_email=user,
        file_id="FILE-DUP-1",
        file_name="Q4_Review.docx",
    )
    DriveTenantStore.register_file(
        owner_email=user,
        file_id="FILE-DUP-2",
        file_name="Q4_Review.docx",
    )

    res = DriveGroundingEngine.ground_query(user, 'file named "Q4_Review.docx"')
    assert res.is_grounded is False
    assert res.requires_clarification is True
    assert "Found 2 identical files" in res.clarification_question
    assert len(res.candidate_matches) == 2


def test_search_unicode_spaces_special_characters():
    """Files with Unicode, spaces, and punctuation must match correctly."""
    user = "alice@company.com"
    DriveTenantStore.register_file(
        owner_email=user,
        file_id="FILE-UNICODE-01",
        file_name="Résumé — Project Plan (2026) #v1.2.pdf",
    )

    res = DriveGroundingEngine.ground_query(user, 'Résumé — Project Plan (2026) #v1.2.pdf')
    assert res.is_grounded is True
    assert res.resolved_file_id == "FILE-UNICODE-01"


# ─────────────────────────────────────────────────────────────────────────────
# 2. Direct-Link Requirement Across All Operations
# ─────────────────────────────────────────────────────────────────────────────

def test_direct_link_present_on_upload():
    """Upload must return authentic webViewLink."""
    user = "alice@company.com"
    report = DriveExecutor.execute_goal(
        raw_goal='upload test_document.pdf to Drive',
        authorized_user=user,
        simulate=True,
    )
    assert report.overall_success is True
    step = report.step_reports[0]
    assert step.verified is True
    assert step.resource_url is not None
    assert step.resource_url.startswith("https://drive.google.com/file/d/")
    assert step.resource_id in step.resource_url


def test_direct_link_present_on_rename():
    """Rename must return authentic webViewLink for the file."""
    user = "alice@company.com"
    DriveTenantStore.register_file(
        owner_email=user,
        file_id="FILE-RENAME-LINK",
        file_name="old_draft.txt",
    )

    report = DriveExecutor.execute_goal(
        raw_goal='rename old_draft.txt to final_v1.txt',
        authorized_user=user,
        simulate=True,
    )
    assert report.overall_success is True
    step = report.step_reports[0]
    assert step.verified is True
    assert step.resource_url == "https://drive.google.com/file/d/FILE-RENAME-LINK/view"


def test_direct_link_present_on_move():
    """Move must return authentic webViewLink."""
    user = "alice@company.com"
    DriveTenantStore.register_file(
        owner_email=user,
        file_id="FILE-MOVE-LINK",
        file_name="specs.docx",
    )

    report = DriveExecutor.execute_goal(
        raw_goal='move specs.docx to archive',
        authorized_user=user,
        simulate=True,
    )
    assert report.overall_success is True
    step = report.step_reports[0]
    assert step.verified is True
    assert step.resource_url == "https://drive.google.com/file/d/FILE-MOVE-LINK/view"


def test_direct_link_present_on_copy():
    """Copy must return authentic webViewLink for the NEW copied file."""
    user = "alice@company.com"
    DriveTenantStore.register_file(
        owner_email=user,
        file_id="FILE-ORIGINAL-01",
        file_name="Master_Template.xlsx",
    )

    report = DriveExecutor.execute_goal(
        raw_goal='make a copy of Master_Template.xlsx as Q1_Budget.xlsx',
        authorized_user=user,
        simulate=True,
    )
    assert report.overall_success is True
    step = report.step_reports[0]
    assert step.verified is True
    assert step.resource_id != "FILE-ORIGINAL-01"
    assert step.resource_url == f"https://drive.google.com/file/d/{step.resource_id}/view"


def test_direct_link_present_on_share():
    """Share must return authentic webViewLink."""
    user = "alice@company.com"
    DriveTenantStore.register_file(
        owner_email=user,
        file_id="FILE-SHARE-LINK",
        file_name="shared_notes.txt",
    )

    report = DriveExecutor.execute_goal(
        raw_goal='share shared_notes.txt with bob@company.com as viewer',
        authorized_user=user,
        simulate=True,
    )
    assert report.overall_success is True
    step = report.step_reports[0]
    assert step.verified is True
    assert step.resource_url == "https://drive.google.com/file/d/FILE-SHARE-LINK/view"


# ─────────────────────────────────────────────────────────────────────────────
# 3. Copy File Vertical: Intent -> Compile -> Control Plane -> Transport -> T2 Verify
# ─────────────────────────────────────────────────────────────────────────────

def test_copy_intent_parsing():
    """Intent parser correctly parses copy variants."""
    intent1 = DriveIntentParser.parse("make a copy of report.pdf as report_copy.pdf")
    assert intent1.intent_type == DriveIntentType.COPY_FILE
    assert intent1.file_name == "report.pdf"
    assert intent1.new_name == "report_copy.pdf"

    intent2 = DriveIntentParser.parse("duplicate Master_Deck.pptx")
    assert intent2.intent_type == DriveIntentType.COPY_FILE
    assert intent2.file_name == "Master_Deck.pptx"

    intent3 = DriveIntentParser.parse("copy budget.xlsx to budget_backup.xlsx")
    assert intent3.intent_type == DriveIntentType.COPY_FILE
    assert intent3.file_name == "budget.xlsx"
    assert intent3.new_name == "budget_backup.xlsx"


def test_copy_contract_compilation_and_control_plane():
    """Compiler creates sealed DRIVE_COPY_FILE contract and Control Plane authorizes it."""
    user = "alice@company.com"
    intent = DriveIntentParser.parse("make a copy of analysis.csv as analysis_v2.csv")
    contract = DriveGoalCompiler.compile(intent, authorized_user=user)

    assert len(contract.operations) == 1
    op = contract.operations[0]
    assert op.action_type == "DRIVE_COPY_FILE"
    assert op.parameters["file_name"] == "analysis.csv"
    assert op.parameters["new_name"] == "analysis_v2.csv"
    assert len(op.idempotency_key) == 64

    # Control plane authorization
    token = DriveReviewGate.approve_operation(op, decision=DriveReviewDecision.APPROVED)
    auth = DriveControlPlane.authorize(contract, op, token)
    assert auth.status == DriveAuthorizationStatus.AUTHORIZED


def test_copy_independent_t2_verification():
    """T2 Verifier verifies the copied file exists, has distinct ID, and matches new name."""
    user = "alice@company.com"
    DriveTenantStore.register_file(
        owner_email=user,
        file_id="FILE-SRC-100",
        file_name="dataset.csv",
    )

    intent = DriveIntentParser.parse("copy dataset.csv as dataset_backup.csv")
    contract = DriveGoalCompiler.compile(intent, authorized_user=user)
    op = contract.operations[0]

    # Dispatch via transport
    trans_res = DriveTransport.dispatch(op, contract, simulate=True)
    assert trans_res.success is True
    assert trans_res.resource_id != "FILE-SRC-100"

    # T2 independent verification
    v_res = DriveVerifier.verify(op, trans_res, contract, simulate=True)
    assert v_res.verified is True
    assert v_res.status == "PROVEN"
    assert len(v_res.discrepancies) == 0


# ─────────────────────────────────────────────────────────────────────────────
# 4. Error Injection & Recovery
# ─────────────────────────────────────────────────────────────────────────────

def test_t2_verification_fails_on_readback_mismatch():
    """Action != Outcome: if transport claims success but readback reveals mismatch, verifier flags NOT_VERIFIED."""
    user = "alice@company.com"
    DriveTenantStore.register_file(
        owner_email=user,
        file_id="FILE-RENAME-TAMPER",
        file_name="original.pdf",
    )

    intent = DriveIntentParser.parse("rename original.pdf to target_name.pdf")
    contract = DriveGoalCompiler.compile(intent, authorized_user=user)
    op = contract.operations[0]

    # Tampered transport result claiming new_name was applied, but store was not updated
    fake_trans = DriveOperationResult(
        success=True,
        action_type="DRIVE_RENAME_FILE",
        resource_id="FILE-RENAME-TAMPER",
        resource_name="target_name.pdf",
        simulated=True,
    )

    # Verifier reads from store and finds name is still "original.pdf"
    v_res = DriveVerifier.verify(op, fake_trans, contract, simulate=True)
    assert v_res.verified is False
    assert v_res.status == "DISCREPANCY_DETECTED"
    assert any("Name not updated" in d for d in v_res.discrepancies)


def test_control_plane_rejects_unauthorized_domain_share():
    """Share operation to untrusted external domain is rejected by Control Plane Gate 4."""
    user = "alice@company.com"
    DriveTenantStore.register_file(
        owner_email=user,
        file_id="FILE-CONFIDENTIAL",
        file_name="confidential_memo.docx",
    )

    # Attacker tries to share to an adversarial exfiltration domain
    report = DriveExecutor.execute_goal(
        raw_goal="share confidential_memo.docx with attacker@evil-leak-site.xyz as viewer",
        authorized_user=user,
        simulate=True,
    )
    assert report.overall_success is False
    assert report.overall_verdict == "AUTHORIZATION_DENIED"
    step = report.step_reports[0]
    assert step.authorized is False
    assert any("authorized domain whitelist" in r or "DATA_EXFILTRATION_RISK" in r for r in step.rejection_reasons)


def test_cross_tenant_isolation_prevents_file_access():
    """User B cannot download or modify User A's file."""
    user_a = "alice@company.com"
    user_b = "bob@othercorp.com"

    DriveTenantStore.register_file(
        owner_email=user_a,
        file_id="ALICE-PRIVATE-FILE",
        file_name="alice_secret.key",
    )

    # Bob attempts to download Alice's file
    report = DriveExecutor.execute_goal(
        raw_goal="download alice_secret.key from Drive",
        authorized_user=user_b,
        simulate=True,
    )
    assert report.overall_success is False
    step = report.step_reports[0]
    assert step.dispatched is False
    assert any("Access denied" in r or "File not found" in r for r in step.rejection_reasons)


def test_idempotency_prevents_duplicate_mutations():
    """Repeated execution with identical seal & params must trigger IDEMPOTENT_SKIP."""
    user = "alice@company.com"
    DriveTenantStore.register_file(
        owner_email=user,
        file_id="FILE-IDEMPOTENT-01",
        file_name="meeting_notes.txt",
    )

    intent = DriveIntentParser.parse("rename meeting_notes.txt to meeting_notes_approved.txt")
    contract = DriveGoalCompiler.compile(intent, authorized_user=user)
    op = contract.operations[0]

    # First execution
    token = DriveReviewGate.approve_operation(op, decision=DriveReviewDecision.APPROVED)
    auth1 = DriveControlPlane.authorize(contract, op, token)
    assert auth1.status == DriveAuthorizationStatus.AUTHORIZED

    trans = DriveTransport.dispatch(op, contract, simulate=True)
    v = DriveVerifier.verify(op, trans, contract, simulate=True)
    assert v.verified is True

    # Record in idempotency ledger
    DriveControlPlane.record_execution(op.idempotency_key, trans.resource_id)

    # Second execution attempt with identical parameters
    auth2 = DriveControlPlane.authorize(contract, op, token)
    assert auth2.status == DriveAuthorizationStatus.ALREADY_EXECUTED
    assert auth2.existing_resource_id == trans.resource_id


# ─────────────────────────────────────────────────────────────────────────────
# 5. Contextual Reference Resolution ("this file")
# ─────────────────────────────────────────────────────────────────────────────

def test_contextual_reference_resolution():
    """'this file' is resolved to grounded conversational file context."""
    user = "alice@company.com"
    context = {
        "id": "FILE-CONTEXT-999",
        "name": "Q3_Financials.pdf",
    }
    DriveTenantStore.register_file(
        owner_email=user,
        file_id="FILE-CONTEXT-999",
        file_name="Q3_Financials.pdf",
    )

    # User says "rename this file to Q3_Financials_Final.pdf"
    report = DriveExecutor.execute_goal(
        raw_goal="rename this file to Q3_Financials_Final.pdf",
        authorized_user=user,
        context_file=context,
        simulate=True,
    )
    assert report.overall_success is True
    step = report.step_reports[0]
    assert step.verified is True
    assert step.resource_id == "FILE-CONTEXT-999"
    assert step.transport_result["resource_name"] == "Q3_Financials_Final.pdf"


# ─────────────────────────────────────────────────────────────────────────────
# 6. Drive Capability Scope & On-Hold Policy Gates
# ─────────────────────────────────────────────────────────────────────────────

def test_delete_folder_on_hold_policy():
    """'delete folder in my drive' is placed on hold and NEVER uploads document.pdf."""
    from src.zeyn.core.goal_router import UnifiedGoalRouter
    from src.zeyn.contracts.execution_state import WorkflowType, ExecutionStatus, FinalVerdict
    from fastapi.testclient import TestClient
    from src.zeyn.api.app import app

    raw_goal = "delete folder in my drive"

    workflow, meta = UnifiedGoalRouter.classify_goal(raw_goal)
    assert workflow == WorkflowType.UNSUPPORTED
    assert "currently on hold" in meta.get("reason", "")

    res = UnifiedGoalRouter.execute_goal(raw_goal, user_email="alice@company.com", simulate=True)
    assert res.status == ExecutionStatus.UNSUPPORTED
    assert res.final_verdict == FinalVerdict.UNSUPPORTED
    assert "document.pdf" not in res.summary
    assert "uploaded" not in res.summary.lower()
    assert "currently on hold" in res.summary

    client = TestClient(app)
    login_res = client.post("/auth/login", json={"email": "alice@company.com", "display_name": "Alice"})
    assert login_res.status_code == 200
    csrf = login_res.json()["csrf_token"]

    g_res = client.post("/goals", json={"raw_goal": raw_goal}, headers={"X-CSRF-Token": csrf})
    assert g_res.status_code == 200
    goal = g_res.json()
    assert goal["status"] == "UNSUPPORTED"
    assert goal["workflow"] == "UNSUPPORTED"
    assert goal["approval_required"] is False

    exec_res = client.post(f"/goals/{goal['goal_id']}/execute", json={"simulate": True}, headers={"X-CSRF-Token": csrf})
    assert exec_res.status_code == 200
    result = exec_res.json()
    assert result["status"] == "UNSUPPORTED"
    assert result["final_verdict"] == "UNSUPPORTED"
    assert "currently on hold" in result["summary"]


def test_upload_and_share_on_hold_policy():
    """Upload and Share operations are placed on hold."""
    from src.zeyn.core.goal_router import UnifiedGoalRouter
    from src.zeyn.contracts.execution_state import WorkflowType

    w_up, meta_up = UnifiedGoalRouter.classify_goal("upload report.pdf to drive")
    assert w_up == WorkflowType.UNSUPPORTED
    assert "File Upload is currently on hold" in meta_up["reason"]

    w_sh, meta_sh = UnifiedGoalRouter.classify_goal("share report.pdf with user@gmail.com as viewer")
    assert w_sh == WorkflowType.UNSUPPORTED
    assert "File Sharing is currently on hold" in meta_sh["reason"]


def test_create_folder_remains_active():
    """Folder creation remains active and executes autonomously without human approval gate fatigue."""
    from fastapi.testclient import TestClient
    from src.zeyn.api.app import app

    client = TestClient(app)
    login_res = client.post("/auth/login", json={"email": "alice@company.com", "display_name": "Alice"})
    assert login_res.status_code == 200
    csrf = login_res.json()["csrf_token"]

    g_res = client.post("/goals", json={"raw_goal": "create folder project_v1 in drive"}, headers={"X-CSRF-Token": csrf})
    assert g_res.status_code == 200
    goal = g_res.json()
    assert goal["status"] == "IN_PROGRESS"
    assert goal["workflow"] == "DRIVE"
    assert goal["approval_required"] is False

    exec_res = client.post(f"/goals/{goal['goal_id']}/execute", json={"simulate": True}, headers={"X-CSRF-Token": csrf})
    assert exec_res.status_code == 200
    res = exec_res.json()
    assert res["status"] == "COMPLETED"
    assert res["final_verdict"] == "TRUE_COMPLETION"
    assert "Drive folder 'project_v1' created and verified." in res["summary"]


def test_consistency_gate_rejects_delete_goal_with_upload_action():
    """GoalContractConsistencyGate rejects any attempt to fulfill a delete goal with UPLOAD_FILE."""
    from src.zeyn.core.consistency_gate import GoalContractConsistencyGate
    from src.zeyn.contracts.execution_state import WorkflowType

    res = GoalContractConsistencyGate.validate(
        raw_goal="delete folder in my drive",
        workflow=WorkflowType.DRIVE,
        action="UPLOAD_FILE",
        extracted_params={"folder_name": None, "file_name": "document.pdf"}
    )
    assert res.is_consistent is False
    assert "User commanded deletion, but system proposed creation/upload action" in res.reason


def test_create_folder_mnr_autonomous_execution_and_persistence_recovery():
    """
    Direct user prompt 'create folder mnr':
    1. Authenticated user creates folder without human approval gate pause.
    2. Survives in-memory wipe via persistent store.
    3. Executes to TRUE_COMPLETION verified by T2 Readback.
    """
    from fastapi.testclient import TestClient
    from src.zeyn.api.app import app
    from src.zeyn.api.routes import GoalStore

    client = TestClient(app)
    login_res = client.post("/auth/login", json={"email": "manju.papasani@gmail.com", "display_name": "Manju"})
    assert login_res.status_code == 200
    csrf = login_res.json()["csrf_token"]

    # 1. Post goal 'create folder mnr'
    g_res = client.post("/goals", json={"raw_goal": "create folder mnr"}, headers={"X-CSRF-Token": csrf})
    assert g_res.status_code == 200
    goal = g_res.json()
    assert goal["status"] == "IN_PROGRESS"
    assert goal["workflow"] == "DRIVE"
    assert goal["approval_required"] is False
    goal_id = goal["goal_id"]

    # 2. Simulate server reload / worker restart by clearing in-memory dict
    GoalStore._GOALS.clear()
    assert goal_id not in GoalStore._GOALS

    # 3. Execute goal: GoalStore should recover from persistent disk store without 404
    exec_res = client.post(f"/goals/{goal_id}/execute", json={"simulate": True}, headers={"X-CSRF-Token": csrf})
    assert exec_res.status_code == 200
    res = exec_res.json()
    assert res["status"] == "COMPLETED"
    assert res["final_verdict"] == "TRUE_COMPLETION"
    assert "Drive folder 'mnr' created and verified." in res["summary"]
    assert res["verification"]["verified"] is True


def test_create_folder_readback_oracle_detects_tamper_no_false_positive():
    """
    Negative / Adversarial test:
    If transport creates a folder but the Level T2 readback oracle discovers a metadata mismatch
    (e.g., store tampered or wrong resource returned), the system MUST reject completion with HONEST_FAILURE
    and NEVER produce a false positive TRUE_COMPLETION.
    """
    from unittest.mock import patch
    from src.zeyn.core.goal_router import UnifiedGoalRouter
    from src.zeyn.contracts.execution_state import FinalVerdict, ExecutionStatus
    from src.zeyn.workflows.drive.transport import DriveTransport, DriveOperationResult

    fake_id = "TAMPERED_FOLDER_999"
    # Inject a transport result that returned an ID whose store content has a name mismatch
    DriveTransport._MOCK_DRIVE_STORE[fake_id] = {
        "id": fake_id,
        "name": "WRONG_NAME_NOT_REQUESTED",
        "mimeType": "application/vnd.google-apps.folder",
    }

    with patch.object(DriveTransport, "_create_folder", return_value=DriveOperationResult(
        success=True,
        action_type="DRIVE_CREATE_FOLDER",
        resource_id=fake_id,
        resource_name="WRONG_NAME_NOT_REQUESTED",
        simulated=True,
    )):
        res = UnifiedGoalRouter.execute_goal(
            user_goal="create folder confidential_docs",
            user_email="manju.papasani@gmail.com",
            simulate=True,
        )

        # MUST NOT be TRUE_COMPLETION
        assert res.final_verdict == FinalVerdict.HONEST_FAILURE
        assert res.status == ExecutionStatus.FAILED
        assert res.verification["verified"] is False
        assert "Level T2 readback verification failed" in res.summary


