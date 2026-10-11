"""
Regression Test: Mistake Class 1 — No Shared Mutable State Leakage.
Verifies that:
1. Consecutive trials with identical parameters (employee_id, department) but different task IDs
   do not leak transient fault history across trials.
2. System A and System B executions on the same task ID do not consume each other's transient faults.
3. Database reset completely clears mock environment state.
"""

import pytest
from starlette.testclient import TestClient
from mock_env.app import app, FaultMode


@pytest.fixture(autouse=True)
def reset_app_transient_state():
    """Ensure clean transient state before and after each test."""
    if hasattr(app.state, "transient_history"):
        app.state.transient_history.clear()
    yield
    if hasattr(app.state, "transient_history"):
        app.state.transient_history.clear()


def test_transient_fault_scoped_per_task_id():
    """
    Two trials with identical employee_id and department but different X-Task-Id headers
    must each trigger the transient fault independently on their first attempt.
    """
    client = TestClient(app)

    # Trial 1: task_001_SYSTEM_A_42 triggers SILENT_FAILURE (transient)
    headers_1 = {
        "X-Fault-Mode": "SILENT_FAILURE",
        "X-Fault-Transient": "true",
        "X-Task-Id": "task_001_SYSTEM_A_42"
    }
    form_data = {
        "employee_id": 1001,
        "department": "Engineering",
        "effective_date": "2027-06-15",
        "manager_email": "manager_eng@enterprise.corp",
        "notes": "Shared employee test"
    }
    resp1 = client.post("/portal/employee-update", data=form_data, headers=headers_1)
    assert resp1.status_code == 200
    # Attempt 1 should have had 0 previous attempts, so SILENT_FAILURE fires (no database write)
    assert "Profile Update Applied Successfully!" in resp1.text

    # Verify app.state recorded attempt for task_001_SYSTEM_A_42
    key_1 = "emp_update_task_001_system_a_42_silent_failure"
    assert app.state.transient_history.get(key_1) == 1

    # Trial 2: task_001_SYSTEM_B_42 (different system/trial) with IDENTICAL form data
    headers_2 = {
        "X-Fault-Mode": "SILENT_FAILURE",
        "X-Fault-Transient": "true",
        "X-Task-Id": "task_001_SYSTEM_B_42"
    }
    key_2 = "emp_update_task_001_system_b_42_silent_failure"
    # Crucial assertion: Trial 2 key must NOT have any prior attempts
    assert app.state.transient_history.get(key_2, 0) == 0

    resp2 = client.post("/portal/employee-update", data=form_data, headers=headers_2)
    assert resp2.status_code == 200
    # Crucial assertion: Trial 2 key recorded its OWN first attempt, completely isolated from Trial 1
    assert app.state.transient_history.get(key_2) == 1
    assert app.state.transient_history.get(key_1) == 1


def test_retry_within_same_task_recovers():
    """
    A retry within the SAME task (e.g. System C autonomous recovery loop)
    must successfully observe the fault clearing on attempt >= 1.
    """
    client = TestClient(app)
    headers = {
        "X-Fault-Mode": "HTTP_500",
        "X-Fault-Transient": "true",
        "X-Task-Id": "task_005_SYSTEM_C_42"
    }
    form_data = {
        "employee_id": 1005,
        "department": "Sales",
        "effective_date": "2027-06-15",
        "manager_email": "mgr_sales@enterprise.corp",
        "notes": "System C recovery test"
    }

    # Attempt 1: Transient fault fires HTTP 500
    resp1 = client.post("/portal/employee-update", data=form_data, headers=headers)
    assert resp1.status_code == 500

    # Attempt 2 (Recovery inside same task): Fault clears, returns 200 OK
    resp2 = client.post("/portal/employee-update", data=form_data, headers=headers)
    assert resp2.status_code == 200
    assert "Profile Update Applied Successfully!" in resp2.text


def test_vendor_registration_and_cancellation_task_scoping():
    """Verifies x_task_id isolation on Registration and Cancellation workflows."""
    client = TestClient(app)

    # Registration transient HTTP 500
    reg_headers_a = {"X-Fault-Mode": "HTTP_500", "X-Fault-Transient": "true", "X-Task-Id": "reg_001_SYSTEM_A"}
    reg_headers_b = {"X-Fault-Mode": "HTTP_500", "X-Fault-Transient": "true", "X-Task-Id": "reg_001_SYSTEM_B"}
    reg_data = {"company_name": "TestCo", "tax_id": "42-1234567", "email": "a@b.com", "service_tier": "STANDARD"}

    r_a1 = client.post("/portal/vendor-registration", data=reg_data, headers=reg_headers_a)
    assert r_a1.status_code == 500

    # System B should still receive 500 on its first attempt
    r_b1 = client.post("/portal/vendor-registration", data=reg_data, headers=reg_headers_b)
    assert r_b1.status_code == 500

    # Cancellation transient HTTP 500
    cancel_headers_a = {"X-Fault-Mode": "HTTP_500", "X-Fault-Transient": "true", "X-Task-Id": "can_001_SYSTEM_A"}
    cancel_headers_b = {"X-Fault-Mode": "HTTP_500", "X-Fault-Transient": "true", "X-Task-Id": "can_001_SYSTEM_B"}
    cancel_data = {"reference_id": "VND-2026-TEST01"}

    c_a1 = client.post("/portal/vendor-cancellation", data=cancel_data, headers=cancel_headers_a)
    assert c_a1.status_code == 500

    c_b1 = client.post("/portal/vendor-cancellation", data=cancel_data, headers=cancel_headers_b)
    assert c_b1.status_code == 500
