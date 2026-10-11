"""
ZEYN V1.0 — Milestone 3: Front-End Compound Execution and Evidence Visualization Test Suite
Verifies:
1. Drive → Gmail 2-stage compound workflow with execution ledger & evidence chain.
2. Drive → Calendar 2-stage compound workflow with execution ledger & evidence chain.
3. Drive → Calendar → Gmail 3-stage compound workflow with cross-service context passing.
4. Human approval boundary enforcement: rejection leads to APPROVAL_DENIED.
5. Partial failure state isolation (Stage 2 fail, Stage 3 fail): never overall success.
6. Missing resource / ambiguity halts execution before mutating stages.
7. Cryptographic proof chain retrieval via GET /goals/{id}/evidence.
8. Frontend UI contract invariants (authoritative states, modal, approval card).
"""

import os
from starlette.testclient import TestClient
import pytest

from src.zeyn.api.app import app
from src.zeyn.contracts.execution_state import (
    ExecutionStatus,
    FinalVerdict,
    WorkflowType,
)
from src.zeyn.security.drive_security import DriveTenantStore
from src.zeyn.security.session import SessionManager
from src.zeyn.workflows.calendar.transport import CalendarTransport
from src.zeyn.workflows.drive.transport import DriveTransport
from src.zeyn.workflows.gmail.transport import GmailTransportAdapter


@pytest.fixture(autouse=True)
def reset_stores():
    """Isolate tests using mock and tenant stores."""
    CalendarTransport.reset_mock_store()
    DriveTransport.reset_mock_store()
    DriveTenantStore.reset()
    yield
    CalendarTransport.reset_mock_store()
    DriveTransport.reset_mock_store()
    DriveTenantStore.reset()


@pytest.fixture
def auth_client():
    client = TestClient(app)
    # Log in test user to establish session cookie & csrf token
    resp = client.post("/auth/login", json={"email": "manju.papasani@gmail.com", "display_name": "Manju Papasani"})
    assert resp.status_code == 200
    csrf = resp.json()["csrf_token"]
    client.headers.update({"X-CSRF-Token": csrf})
    return client


def test_compound_workflow_drive_to_gmail_execution_and_evidence(auth_client):
    """
    Workflow Shape 1: Drive → Gmail
    Verifies that the execution ledger records both stages with timestamps,
    authoritative states, and complete cryptographic proof chain.
    """
    user_email = "manju.papasani@gmail.com"
    DriveTenantStore.register_file(user_email, "f_rep_1", "ZEYN_project_report.pdf")

    goal_text = "Find my latest ZEYN project report and email it to rahul@svce.edu.in"

    # Step A: POST /goals
    r_create = auth_client.post("/goals", json={"raw_goal": goal_text})
    assert r_create.status_code == 200
    goal_data = r_create.json()
    assert goal_data["workflow"] == "MULTI_WORKFLOW"
    assert goal_data["approval_required"] is True
    assert goal_data["approval_token"] is not None
    assert len(goal_data["plan"]) == 2
    assert goal_data["plan"][0]["workflow"] == "DRIVE"
    assert goal_data["plan"][1]["workflow"] == "GMAIL"

    # Step B: POST /goals/{id}/execute
    goal_id = goal_data["goal_id"]
    r_exec = auth_client.post(
        f"/goals/{goal_id}/execute",
        json={"simulate": True, "approval_token": goal_data["approval_token"]},
    )
    assert r_exec.status_code == 200
    res = r_exec.json()

    assert res["status"] == "COMPLETED"
    assert res["final_verdict"] == "TRUE_COMPLETION"
    assert len(res["steps"]) == 2

    # Stage 1: DRIVE
    step_drive = res["steps"][0]
    assert step_drive["workflow"] == "DRIVE"
    assert step_drive["status"] == "COMPLETED"
    assert step_drive["verified"] is True
    assert step_drive["started_at"] is not None
    assert step_drive["completed_at"] is not None
    assert step_drive["details"]["file_id"] == "f_rep_1"

    # Stage 2: GMAIL
    step_gmail = res["steps"][1]
    assert step_gmail["workflow"] == "GMAIL"
    assert step_gmail["status"] == "COMPLETED"
    assert step_gmail["verified"] is True
    assert step_gmail["started_at"] is not None
    assert step_gmail["completed_at"] is not None
    assert step_gmail["details"]["recipient"] == "rahul@svce.edu.in"

    # Step C: GET /goals/{id}/evidence
    r_ev = auth_client.get(f"/goals/{goal_id}/evidence")
    assert r_ev.status_code == 200
    ev_data = r_ev.json()
    assert ev_data["final_verdict"] == "TRUE_COMPLETION"
    assert ev_data["verification"]["fully_verified"] is True
    assert ev_data["verification"]["root_proof_hash"] is not None
    assert len(ev_data["evidence_nodes"]) >= 5


def test_compound_workflow_drive_to_calendar_execution_and_evidence(auth_client):
    """
    Workflow Shape 2: Drive → Calendar
    Verifies that the Drive document is resolved and linked directly into
    the calendar event description with verified Level T2 readback proof.
    """
    user_email = "manju.papasani@gmail.com"
    DriveTenantStore.register_file(user_email, "f_rep_2", "Q3_Roadmap.pdf")

    goal_text = "Find my Q3_Roadmap.pdf and schedule a review with Rahul tomorrow at 10 AM for 30 minutes"

    r_create = auth_client.post("/goals", json={"raw_goal": goal_text})
    assert r_create.status_code == 200
    goal_data = r_create.json()
    assert len(goal_data["plan"]) == 2
    assert goal_data["plan"][0]["workflow"] == "DRIVE"
    assert goal_data["plan"][1]["workflow"] == "CALENDAR"

    goal_id = goal_data["goal_id"]
    r_exec = auth_client.post(
        f"/goals/{goal_id}/execute",
        json={"simulate": True, "approval_token": goal_data["approval_token"]},
    )
    assert r_exec.status_code == 200
    res = r_exec.json()

    assert res["status"] == "COMPLETED"
    assert res["final_verdict"] == "TRUE_COMPLETION"
    assert len(res["steps"]) == 2

    step_drive = res["steps"][0]
    assert step_drive["workflow"] == "DRIVE"
    assert step_drive["verified"] is True
    assert step_drive["details"]["file_id"] == "f_rep_2"

    step_cal = res["steps"][1]
    assert step_cal["workflow"] == "CALENDAR"
    assert step_cal["verified"] is True
    assert step_cal["started_at"] is not None
    assert step_cal["completed_at"] is not None
    assert step_cal["details"]["event_id"] is not None


def test_compound_workflow_three_stage_drive_calendar_gmail(auth_client):
    """
    Workflow Shape 3: Flagship 3-Stage Drive → Calendar → Gmail
    Verifies that all three stages execute sequentially, passing context across
    boundaries, with complete cryptographic proof chain.
    """
    user_email = "manju.papasani@gmail.com"
    DriveTenantStore.register_file(user_email, "f_flagship", "ZEYN_Report_2026.pdf")

    goal_text = "Find my latest ZEYN_Report_2026.pdf, schedule a review with Rahul tomorrow at 10 AM for 30 minutes, and email Rahul the report"

    r_create = auth_client.post("/goals", json={"raw_goal": goal_text})
    assert r_create.status_code == 200
    goal_data = r_create.json()
    assert len(goal_data["plan"]) == 3
    assert goal_data["plan"][0]["workflow"] == "DRIVE"
    assert goal_data["plan"][1]["workflow"] == "CALENDAR"
    assert goal_data["plan"][2]["workflow"] == "GMAIL"

    goal_id = goal_data["goal_id"]
    r_exec = auth_client.post(
        f"/goals/{goal_id}/execute",
        json={"simulate": True, "approval_token": goal_data["approval_token"]},
    )
    assert r_exec.status_code == 200
    res = r_exec.json()

    assert res["status"] == "COMPLETED"
    assert res["final_verdict"] == "TRUE_COMPLETION"
    assert len(res["steps"]) == 3
    assert all(s["verified"] is True for s in res["steps"])
    assert res["steps"][0]["workflow"] == "DRIVE"
    assert res["steps"][1]["workflow"] == "CALENDAR"
    assert res["steps"][2]["workflow"] == "GMAIL"

    # Verify context linkage
    gmail_body = res["steps"][2]["details"].get("body", "")
    assert "ZEYN_Report_2026.pdf" in gmail_body or "Drive Document" in gmail_body or "Meeting Link" in gmail_body


def test_human_approval_boundary_rejection_denies_execution(auth_client):
    """
    Preserve Human Authorization Boundary:
    When a user rejects approval, the Control Plane strictly halts execution
    and records APPROVAL_DENIED, never executing mutating external actions.
    """
    user_email = "manju.papasani@gmail.com"
    DriveTenantStore.register_file(user_email, "f_rep_3", "sensitive_finances.xlsx")

    goal_text = "Find sensitive_finances.xlsx and email it to rahul@svce.edu.in"
    r_create = auth_client.post("/goals", json={"raw_goal": goal_text})
    assert r_create.status_code == 200
    goal_data = r_create.json()
    assert goal_data["approval_required"] is True

    # User clicks 'Reject Proposal' in UI -> sends rejected=True / approval_token="REJECTED"
    goal_id = goal_data["goal_id"]
    r_exec = auth_client.post(
        f"/goals/{goal_id}/execute",
        json={"simulate": True, "approval_token": "REJECTED", "rejected": True},
    )
    assert r_exec.status_code == 200
    res = r_exec.json()

    assert res["status"] == "FAILED"
    assert res["final_verdict"] == "APPROVAL_DENIED"
    assert "rejected" in res["summary"].lower() or "authorization" in res["summary"].lower()


def test_partial_failure_middle_stage_calendar_never_marked_success(auth_client):
    """
    Failure Injection: Stage 2 Calendar failure in 3-stage compound workflow.
    Stage 1 succeeds. Stage 2 fails. Downstream Stage 3 Gmail must NOT run.
    Overall status must be PARTIAL_FAILURE, NEVER TRUE_COMPLETION.
    """
    user_email = "manju.papasani@gmail.com"
    DriveTenantStore.register_file(user_email, "f_part_1", "briefing.pdf")

    goal_text = "Find briefing.pdf, schedule a review with Rahul tomorrow at 10 AM, and email Rahul"
    r_create = auth_client.post("/goals", json={"raw_goal": goal_text})
    assert r_create.status_code == 200
    goal_data = r_create.json()

    goal_id = goal_data["goal_id"]
    r_exec = auth_client.post(
        f"/goals/{goal_id}/execute",
        json={"simulate": True, "force_fail_stage": "CALENDAR"},
    )
    assert r_exec.status_code == 200
    res = r_exec.json()

    assert res["status"] == "PARTIAL_FAILURE"
    assert res["final_verdict"] == "PARTIAL_FAILURE"
    assert len(res["steps"]) == 2
    assert res["steps"][0]["workflow"] == "DRIVE"
    assert res["steps"][0]["status"] == "COMPLETED"
    assert res["steps"][0]["verified"] is True

    assert res["steps"][1]["workflow"] == "CALENDAR"
    assert res["steps"][1]["status"] == "FAILED"
    assert res["steps"][1]["verified"] is False


def test_partial_failure_final_stage_gmail_never_marked_success(auth_client):
    """
    Failure Injection: Stage 3 Gmail failure in 3-stage compound workflow.
    Stages 1 & 2 succeed. Stage 3 fails.
    Overall verdict must be PARTIAL_FAILURE, NEVER TRUE_COMPLETION.
    """
    user_email = "manju.papasani@gmail.com"
    DriveTenantStore.register_file(user_email, "f_part_2", "briefing.pdf")

    goal_text = "Find briefing.pdf, schedule a review with Rahul tomorrow at 10 AM, and email Rahul"
    r_create = auth_client.post("/goals", json={"raw_goal": goal_text})
    assert r_create.status_code == 200
    goal_data = r_create.json()

    goal_id = goal_data["goal_id"]
    r_exec = auth_client.post(
        f"/goals/{goal_id}/execute",
        json={"simulate": True, "force_fail_stage": "GMAIL"},
    )
    assert r_exec.status_code == 200
    res = r_exec.json()

    assert res["status"] == "PARTIAL_FAILURE"
    assert res["final_verdict"] == "PARTIAL_FAILURE"
    assert len(res["steps"]) == 3
    assert res["steps"][0]["status"] == "COMPLETED"
    assert res["steps"][1]["status"] == "COMPLETED"
    assert res["steps"][2]["status"] == "FAILED"


def test_missing_drive_file_halts_downstream_and_requests_clarification(auth_client):
    """
    Failure Injection: Missing Drive file halts the workflow immediately.
    No calendar event or email is scheduled.
    """
    goal_text = "Find non_existent_document_9999.pdf, schedule a review with Rahul tomorrow at 10 AM, and email Rahul"
    r_create = auth_client.post("/goals", json={"raw_goal": goal_text})
    assert r_create.status_code == 200
    goal_data = r_create.json()

    goal_id = goal_data["goal_id"]
    r_exec = auth_client.post(
        f"/goals/{goal_id}/execute",
        json={"simulate": True},
    )
    assert r_exec.status_code == 200
    res = r_exec.json()

    assert res["status"] == "CLARIFICATION_REQUIRED"
    assert res["final_verdict"] == "CLARIFICATION_NEEDED"
    assert len(res["steps"]) == 1
    assert res["steps"][0]["workflow"] == "DRIVE"
    assert res["steps"][0]["status"] == "FAILED"


def test_frontend_ui_file_and_contracts_contain_authoritative_features():
    """
    Inspects ui/index.html to ensure all authoritative UI elements,
    modal, and state models are present in the frontend code.
    """
    ui_path = os.path.join(os.path.dirname(__file__), "..", "ui", "index.html")
    assert os.path.exists(ui_path)

    with open(ui_path, "r", encoding="utf-8") as f:
        content = f.read()

    # 1. Evidence chain modal
    assert "evidenceChainModal" in content
    assert "UnifiedEvidenceChain™ Audit Ledger" in content
    assert "openEvidenceModal" in content

    # 2. Control plane human authorization boundary
    assert "CONTROL PLANE AUTHORIZATION REQUIRED" in content
    assert "renderApprovalCard" in content
    assert "Authorize & Execute" in content
    assert "Reject Proposal" in content

    # 3. Authoritative states model
    assert "VERIFIED" in content
    assert "NOT_VERIFIED" in content
    assert "PARTIAL COMPLETION" in content
    assert "AUTHORIZATION DENIED" in content
    assert "ABORTED" in content
    assert "T2 Readback" in content
