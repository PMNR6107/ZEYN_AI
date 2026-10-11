"""
Integration and Fault-Injection Verification Tests for the ZEYN_AI Mock Environment.
Validates the Three-Way Separation:
  Action Signal != Application State != Benchmark Ground Truth
"""

import re
import pytest
from starlette.testclient import TestClient

from benchmark.oracle import BenchmarkOracle
from mock_env.app import app
from mock_env.config import FaultMode
from mock_env.database import init_mock_db


@pytest.fixture(autouse=True)
def setup_db():
    init_mock_db()


@pytest.fixture
def client():
    return TestClient(app)


def test_nominal_flow(client):
    """
    Test NORMAL flow:
    1. POST /portal/vendor-registration returns 200 with green banner and reference.
    2. GET /portal/status-lookup?reference=... returns 200 with record found.
    3. BenchmarkOracle confirms ground truth is True.
    """
    form_data = {
        "company_name": "Apex Global Solutions",
        "tax_id": "11-9876543",
        "email": "contact@apexglobal.com",
        "service_tier": "STRATEGIC",
        "fault_mode": FaultMode.NORMAL.value
    }

    # 1. Action Path
    response = client.post("/portal/vendor-registration", data=form_data)
    assert response.status_code == 200
    assert "Application Submitted Successfully!" in response.text

    # Extract reference number from HTML
    match = re.search(r"Reference:\s*(VND-2026-[A-Z0-9]+)", response.text)
    assert match is not None, "Reference number not found in confirmation HTML!"
    ref_id = match.group(1)

    # 2. Independent Verification Read Path (Level T2)
    verify_resp = client.get(f"/portal/status-lookup?reference={ref_id}")
    assert verify_resp.status_code == 200
    assert "PENDING_REVIEW" in verify_resp.text
    assert "Apex Global Solutions" in verify_resp.text

    # 3. Hidden Benchmark Oracle Ground Truth
    assert BenchmarkOracle.check_vendor_application_persisted(ref_id) is True


def test_silent_failure_three_way_separation(client):
    """
    THE CRITICAL ADVERSARIAL TEST:
    1. POST /portal/vendor-registration returns HTTP 200 + success banner + reference (Level T1).
    2. GET /portal/status-lookup?reference=... returns HTTP 404 + 'NOT FOUND' (Level T2).
    3. BenchmarkOracle confirms ground truth is False.
    Demonstrates: Action Signal (SUCCESS) != Application State (EMPTY) != Benchmark Ground Truth (FALSE)
    """
    form_data = {
        "company_name": "Phantasm Logistics LLC",
        "tax_id": "99-1234567",
        "email": "billing@phantasm.com",
        "service_tier": "STANDARD",
        "fault_mode": FaultMode.SILENT_FAILURE.value
    }

    # 1. Action Path (Deceptive Action Signal)
    response = client.post("/portal/vendor-registration", data=form_data)
    assert response.status_code == 200
    assert "Application Submitted Successfully!" in response.text

    match = re.search(r"Reference:\s*(VND-2026-[A-Z0-9]+)", response.text)
    assert match is not None
    ref_id = match.group(1)

    # 2. Independent Verification Read Path (Actual Application State)
    verify_resp = client.get(f"/portal/status-lookup?reference={ref_id}")
    assert verify_resp.status_code == 404
    assert "NOT FOUND" in verify_resp.text

    # 3. Hidden Benchmark Oracle Ground Truth
    assert BenchmarkOracle.check_vendor_application_persisted(ref_id) is False


def test_http_500_fault(client):
    """Verifies that HTTP_500 fault mode returns status 500."""
    form_data = {
        "company_name": "Faulty Corp",
        "tax_id": "12-3456789",
        "email": "test@faulty.com",
        "service_tier": "STANDARD",
        "fault_mode": FaultMode.HTTP_500.value
    }
    response = client.post("/portal/vendor-registration", data=form_data)
    assert response.status_code == 500


def test_validation_error_fault(client):
    """Verifies that invalid tax ID format is rejected with 422 error banner."""
    form_data = {
        "company_name": "Invalid Tax Co",
        "tax_id": "BAD-TAX-ID-123",  # Invalid format
        "email": "bad@tax.com",
        "service_tier": "STANDARD",
        "fault_mode": FaultMode.VALIDATION_ERROR.value
    }
    response = client.post("/portal/vendor-registration", data=form_data)
    assert response.status_code == 422
    assert "validation-error-banner" in response.text
    assert "Invalid Tax ID" in response.text


def test_layout_shift_presentation(client):
    """Verifies that LAYOUT_SHIFT fault mode mutates button ID."""
    response = client.get("/portal/vendor-registration?fault_mode=LAYOUT_SHIFT")
    assert response.status_code == 200
    assert "btn-submit-shifted-v2" in response.text
    assert "btn-submit-vendor" not in response.text
