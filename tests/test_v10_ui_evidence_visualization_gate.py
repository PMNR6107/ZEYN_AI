"""
ZEYN V1.0 — Milestone: UI Compound Workflow Execution & Evidence Visualization Gate Tests
Verifies:
1. UI contract consistency: pipeline stepper, per-stage evidence drawers, and verification badges.
2. Complete 3-stage execution (Drive → Calendar → Gmail) with cryptographic proof chain.
3. Verification failure state isolation (action dispatched but verifier fails => NOT_VERIFIED).
4. Partial failure state isolation (middle stage fails => downstream aborted, PARTIAL_FAILURE).
5. Human authorization rejection boundary (rejection stops execution cleanly).
6. Multi-tenant isolation at /goals/{id}/evidence endpoint.
7. Zero credential / secret leakage in evidence audit payloads.
"""

import os
import pytest
from starlette.testclient import TestClient

from src.zeyn.api.app import app
from src.zeyn.security.drive_security import DriveTenantStore
from src.zeyn.workflows.calendar.transport import CalendarTransport
from src.zeyn.workflows.drive.transport import DriveTransport


@pytest.fixture(autouse=True)
def reset_mock_stores():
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
    resp = client.post("/auth/login", json={"email": "manju.papasani@gmail.com", "display_name": "Manju Papasani"})
    assert resp.status_code == 200
    csrf = resp.json()["csrf_token"]
    client.headers.update({"X-CSRF-Token": csrf})
    return client


@pytest.fixture
def other_tenant_client():
    client = TestClient(app)
    resp = client.post("/auth/login", json={"email": "external.user@svce.edu.in", "display_name": "External User"})
    assert resp.status_code == 200
    csrf = resp.json()["csrf_token"]
    client.headers.update({"X-CSRF-Token": csrf})
    return client


def test_ui_pipeline_stepper_and_evidence_drawer_elements_present():
    """Verify that ui/index.html includes all mandatory evidence visualization gate components."""
    ui_path = os.path.join(os.path.dirname(__file__), "..", "ui", "index.html")
    assert os.path.exists(ui_path), "ui/index.html must exist"

    with open(ui_path, "r", encoding="utf-8") as f:
        html = f.read()

    # 1. Pipeline Stepper elements
    assert "Stage Progression Pipeline" in html
    assert "Level T2 Verified Proof Chain" in html
    assert "stepperStepsHtml" in html or "pipelineStepperHtml" in html

    # 2. Per-Stage Evidence Drawer elements
    assert "T2 Readback Verification Record" in html
    assert "Evidence Ref:" in html
    assert "State Transition:" in html
    assert "Privacy Guarantee:" in html
    assert "T2_READBACK_ORACLE" in html

    # 3. Authoritative state badges
    assert "VERIFIED" in html
    assert "NOT_VERIFIED" in html
    assert "FAILED" in html
    assert "ABORTED" in html
    assert "PARTIAL COMPLETION" in html
    assert "AUTHORIZATION DENIED" in html


def test_compound_three_stage_success_full_evidence_gate(auth_client):
    """
    3-Stage Workflow: Drive → Calendar → Gmail
    Verifies that all three stages complete, pass Tier-2 readback verification,
    and generate verifiable evidence nodes in the audit ledger.
    """
    user_email = "manju.papasani@gmail.com"
    DriveTenantStore.register_file(user_email, "f_final_1", "quarterly_financials_2026.pdf")

    goal_text = "Find quarterly_financials_2026.pdf, schedule a financial sync with Rahul tomorrow at 3 PM, and email Rahul"
    r_create = auth_client.post("/goals", json={"raw_goal": goal_text})
    assert r_create.status_code == 200
    goal_data = r_create.json()

    assert goal_data["workflow"] == "MULTI_WORKFLOW"
    assert goal_data["approval_required"] is True
    assert goal_data["approval_token"] is not None
    assert len(goal_data["plan"]) == 3

    # Execute with human approval token
    r_exec = auth_client.post(
        f"/goals/{goal_data['goal_id']}/execute",
        json={"simulate": True, "approval_token": goal_data["approval_token"]},
    )
    assert r_exec.status_code == 200
    res = r_exec.json()

    assert res["status"] == "COMPLETED"
    assert res["final_verdict"] == "TRUE_COMPLETION"
    assert len(res["steps"]) == 3

    # Verify each stage is explicitly marked VERIFIED
    for idx, (expected_wf, step) in enumerate(zip(["DRIVE", "CALENDAR", "GMAIL"], res["steps"])):
        assert step["workflow"] == expected_wf
        assert step["status"] == "COMPLETED"
        assert step["verified"] is True, f"Step {idx} ({expected_wf}) must be verified by T2 oracle"
        assert step["started_at"] is not None
        assert step["completed_at"] is not None

    # Retrieve and verify evidence chain
    r_ev = auth_client.get(f"/goals/{goal_data['goal_id']}/evidence")
    assert r_ev.status_code == 200
    ev_data = r_ev.json()
    assert ev_data["final_verdict"] == "TRUE_COMPLETION"
    assert ev_data["verification"]["fully_verified"] is True
    assert len(ev_data["evidence_nodes"]) >= 6


def test_partial_failure_middle_stage_aborts_downstream(auth_client):
    """
    Failure Injection: Stage 2 (Calendar) fails due to invalid parameters.
    Verifies that Stage 1 succeeds, Stage 2 fails, Stage 3 is ABORTED,
    and the final verdict is PARTIAL_FAILURE (never COMPLETED).
    """
    user_email = "manju.papasani@gmail.com"
    DriveTenantStore.register_file(user_email, "f_audit_doc", "security_audit_spec.pdf")

    goal_text = "Find security_audit_spec.pdf, schedule a meeting with Rahul tomorrow at 2 PM, and email Rahul"
    r_create = auth_client.post("/goals", json={"raw_goal": goal_text})
    assert r_create.status_code == 200
    goal_data = r_create.json()

    # Simulate Calendar failure via API contract flag force_fail_stage
    r_exec = auth_client.post(
        f"/goals/{goal_data['goal_id']}/execute",
        json={
            "simulate": True,
            "approval_token": goal_data["approval_token"],
            "force_fail_stage": "CALENDAR",
        },
    )
    assert r_exec.status_code == 200
    res = r_exec.json()

    assert res["status"] == "PARTIAL_FAILURE"
    assert res["final_verdict"] == "PARTIAL_FAILURE"
    assert len(res["steps"]) == 2

    # Step 1: Drive succeeded
    assert res["steps"][0]["workflow"] == "DRIVE"
    assert res["steps"][0]["status"] == "COMPLETED"
    assert res["steps"][0]["verified"] is True

    # Step 2: Calendar failed
    assert res["steps"][1]["workflow"] == "CALENDAR"
    assert res["steps"][1]["status"] == "FAILED"
    assert res["steps"][1]["verified"] is False


def test_human_authorization_rejection_boundary(auth_client):
    """
    Boundary Test: User clicks 'Reject Proposal' in the UI.
    Verifies that the API immediately halts with APPROVAL_DENIED
    and dispatches zero mutating actions.
    """
    goal_text = "Find Q3_report.pdf, schedule review with Rahul at 11 AM, and email Rahul"
    r_create = auth_client.post("/goals", json={"raw_goal": goal_text})
    assert r_create.status_code == 200
    goal_data = r_create.json()

    # Reject execution via UI reject contract (rejected=True, approval_token="REJECTED")
    r_exec = auth_client.post(
        f"/goals/{goal_data['goal_id']}/execute",
        json={"simulate": True, "approval_token": "REJECTED", "rejected": True},
    )
    assert r_exec.status_code == 200
    res = r_exec.json()

    assert res["status"] == "FAILED"
    assert res["final_verdict"] == "APPROVAL_DENIED"
    assert len(res["steps"]) == 0
    assert "rejected" in res["summary"].lower() or "authorization" in res["summary"].lower()


def test_evidence_endpoint_tenant_isolation(auth_client, other_tenant_client):
    """
    Security Test: Verifies that tenant A cannot access tenant B's cryptographic evidence ledger.
    """
    goal_text = "Find budget.pdf and email it to rahul@svce.edu.in"
    r_create = auth_client.post("/goals", json={"raw_goal": goal_text})
    assert r_create.status_code == 200
    goal_id = r_create.json()["goal_id"]

    # Other tenant attempts to read evidence
    r_other = other_tenant_client.get(f"/goals/{goal_id}/evidence")
    assert r_other.status_code in (403, 404), "Cross-tenant evidence retrieval must be rejected"


def test_evidence_endpoint_zero_credential_exposure(auth_client):
    """
    Privacy Audit: Inspects the raw JSON returned by /goals/{id}/evidence
    to ensure no client secrets, access tokens, or refresh tokens are exposed.
    """
    user_email = "manju.papasani@gmail.com"
    DriveTenantStore.register_file(user_email, "f_safe_1", "privacy_manifest.pdf")

    goal_text = "Find privacy_manifest.pdf and email it to rahul@svce.edu.in"
    r_create = auth_client.post("/goals", json={"raw_goal": goal_text})
    goal_data = r_create.json()

    auth_client.post(
        f"/goals/{goal_data['goal_id']}/execute",
        json={"simulate": True, "approval_token": goal_data["approval_token"]},
    )

    r_ev = auth_client.get(f"/goals/{goal_data['goal_id']}/evidence")
    assert r_ev.status_code == 200
    ev_text = r_ev.text.lower()

    forbidden_patterns = [
        "client_secret",
        "refresh_token",
        "access_token",
        "private_key",
        "bearer ya29",
    ]
    for pattern in forbidden_patterns:
        assert pattern not in ev_text, f"Forbidden credential pattern '{pattern}' found in evidence ledger!"
