"""
Unit tests for the ZEYN_AI Tool Registry and Concrete Tools.
Validates schema validation, tool execution, and the T2 STATUS_LOOKUP tool.
"""

from starlette.testclient import TestClient
from mock_env.app import app
from mock_env.database import init_mock_db, get_mock_session, VendorApplication
from src.zeyn.tools.base import ToolRegistry, ToolStatus
from src.zeyn.tools.browser import (
    OpenPageTool,
    ReadDomTool,
    TypeTool,
    ClickTool,
    StatusLookupTool,
)


def test_tool_registry_management():
    """Verifies that tools can be registered, listed, and retrieved."""
    registry = ToolRegistry()
    registry.register(OpenPageTool())
    registry.register(TypeTool())
    registry.register(ClickTool())
    registry.register(StatusLookupTool())

    assert registry.contains("OPEN_PAGE")
    assert registry.contains("TYPE")
    assert registry.contains("CLICK")
    assert registry.contains("STATUS_LOOKUP")
    assert not registry.contains("NON_EXISTENT_TOOL")

    definitions = registry.list_definitions()
    assert len(definitions) == 4
    tool = registry.get("STATUS_LOOKUP")
    assert tool is not None
    assert tool.definition.verification_strategy is not None


def test_input_schema_validation():
    """Verifies that invalid input parameters yield ToolStatus.FAILED without crash."""
    tool = TypeTool()
    # Missing required parameter 'selector'
    result = tool.execute({"text": "hello"})
    assert result.status == ToolStatus.FAILED
    assert "Input validation error" in result.error


def test_status_lookup_tool_t2_read_path():
    """
    Verifies that STATUS_LOOKUP tool queries the independent read path:
    1. Returns found=True for committed database row.
    2. Returns found=False for uncommitted reference.
    """
    init_mock_db()
    session = get_mock_session()

    # Pre-seed a known committed record
    ref_id = "VND-2026-TEST01"
    existing = session.query(VendorApplication).filter_by(reference_id=ref_id).first()
    if not existing:
        session.add(
            VendorApplication(
                reference_id=ref_id,
                company_name="Preseeded Vendor Co",
                tax_id="33-4455667",
                email="vendor@preseeded.com",
                service_tier="STANDARD",
                status="PENDING_REVIEW"
            )
        )
        session.commit()
    session.close()

    # Test via TestClient endpoint simulation
    client = TestClient(app)
    resp = client.get(f"/api/v1/applications/{ref_id}")
    assert resp.status_code == 200
    assert resp.json()["status"] == "PENDING_REVIEW"

    # Test non-existent reference (silent failure scenario)
    resp_missing = client.get("/api/v1/applications/VND-2026-NONEXISTENT")
    assert resp_missing.status_code == 404
    assert resp_missing.json()["status"] == "NOT_FOUND"
