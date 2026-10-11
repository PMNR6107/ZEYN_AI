"""
ZEYN V1.0 — Regression Test Suite for Google Drive Read-Only Operations
Covers:
1. Multi-page pagination traversal
2. Manual page_token step progression
3. Empty results handling
4. Duplicate prevention (unique IDs invariant)
5. Expired/Missing OAuth credentials handling
6. API error handling (HTTP 403 / 500) without credential leakage
7. Trashed files exclusion by default vs explicit inclusion
"""

import pytest
from unittest.mock import patch, MagicMock
import httpx

from src.zeyn.auth.google_oauth import GoogleOAuthCredentials
from src.zeyn.workflows.drive.compiler import DriveOperation, DriveOperationContract
from src.zeyn.workflows.drive.transport import DriveTransport, DriveOperationResult


@pytest.fixture(autouse=True)
def clean_mock_store():
    DriveTransport.reset_mock()
    yield
    DriveTransport.reset_mock()


@pytest.fixture
def mock_creds():
    return GoogleOAuthCredentials(
        user_email="test.user@gmail.com",
        access_token="mock_access_token_12345",
        refresh_token="mock_refresh_token_67890",
        scopes=["https://www.googleapis.com/auth/drive.file"],
    )


def test_pagination_multi_page_retrieval(mock_creds):
    """Verifies that requesting up to 25 files with page_size=10 fetches multiple pages."""
    # Seed 30 mock files
    for i in range(30):
        DriveTransport._MOCK_DRIVE_STORE[f"file_{i}"] = {
            "id": f"file_{i}",
            "name": f"Document_{i:02d}.pdf",
            "mimeType": "application/pdf",
            "owner": mock_creds.user_email,
            "parents": ["root"],
            "trashed": False,
        }

    res = DriveTransport._list_files(
        params={"page_size": 10, "max_results": 25},
        credentials=mock_creds,
        simulate=True,
    )
    assert res.success is True
    assert len(res.items) == 25
    assert res.pages_fetched == 3  # 10 + 10 + 5 = 3 pages
    # Check uniqueness
    ids = [item["id"] for item in res.items]
    assert len(set(ids)) == 25


def test_manual_page_token_progression(mock_creds):
    """Verifies manual pageToken stepping across subsequent calls."""
    for i in range(15):
        DriveTransport._MOCK_DRIVE_STORE[f"id_{i}"] = {
            "id": f"id_{i}",
            "name": f"File_{i}.txt",
            "owner": mock_creds.user_email,
            "parents": ["root"],
            "trashed": False,
        }

    # Page 1
    p1 = DriveTransport._list_files(
        params={"page_size": 5, "page_token": "sim_tok_0"},
        credentials=mock_creds,
        simulate=True,
    )
    assert p1.success is True
    assert len(p1.items) == 5
    assert p1.items[0]["id"] == "id_0"
    assert p1.next_page_token == "sim_tok_5"

    # Page 2
    p2 = DriveTransport._list_files(
        params={"page_size": 5, "page_token": p1.next_page_token},
        credentials=mock_creds,
        simulate=True,
    )
    assert p2.success is True
    assert len(p2.items) == 5
    assert p2.items[0]["id"] == "id_5"
    assert p2.next_page_token == "sim_tok_10"

    # Verify no overlap
    p1_ids = {x["id"] for x in p1.items}
    p2_ids = {x["id"] for x in p2.items}
    assert len(p1_ids.intersection(p2_ids)) == 0


def test_empty_results_handling(mock_creds):
    """Verifies querying an empty folder returns success=True with empty items list."""
    res = DriveTransport._list_files(
        params={"folder": "empty_folder_id"},
        credentials=mock_creds,
        simulate=True,
    )
    assert res.success is True
    assert res.items == []
    assert res.pages_fetched == 1


def test_duplicate_prevention_across_pages(mock_creds):
    """Verifies duplicate entries with identical IDs are deduplicated."""
    # Seed duplicate ID in mock store (or multiple references)
    DriveTransport._MOCK_DRIVE_STORE["dup_1"] = {
        "id": "dup_1",
        "name": "Doc1.pdf",
        "owner": mock_creds.user_email,
        "parents": ["root"],
        "trashed": False,
    }
    DriveTransport._MOCK_DRIVE_STORE["dup_2"] = {
        "id": "dup_1",  # duplicate id
        "name": "Doc1_copy.pdf",
        "owner": mock_creds.user_email,
        "parents": ["root"],
        "trashed": False,
    }

    res = DriveTransport._list_files(
        params={"max_results": 10},
        credentials=mock_creds,
        simulate=True,
    )
    assert res.success is True
    ids = [x["id"] for x in res.items]
    assert len(ids) == len(set(ids)), "Found duplicate IDs in result"


def test_expired_authentication_error():
    """Verifies missing credentials returns clear error."""
    res = DriveTransport._list_files(
        params={"max_results": 10},
        credentials=None,
        simulate=False,
    )
    assert res.success is False
    assert "Authentication error" in (res.error_message or "")


def test_api_http_error_handling(mock_creds):
    """Verifies HTTP 403 / 500 error from Google Drive API is safely handled without secret leakage."""
    req = httpx.Request("GET", "https://www.googleapis.com/drive/v3/files")
    err_resp = httpx.Response(status_code=403, request=req, text="The caller does not have permission")

    with patch("httpx.get", return_value=err_resp):
        res = DriveTransport._list_files(
            params={"max_results": 10},
            credentials=mock_creds,
            simulate=False,
        )
        assert res.success is False
        assert "HTTP 403" in (res.error_message or "")
        # Confirm token is NEVER present in error_message
        assert mock_creds.access_token not in (res.error_message or "")


def test_trashed_files_excluded_by_default(mock_creds):
    """Verifies trashed files are excluded by default, but included if explicitly requested."""
    DriveTransport._MOCK_DRIVE_STORE["active_file"] = {
        "id": "active_file",
        "name": "Active.pdf",
        "owner": mock_creds.user_email,
        "parents": ["root"],
        "trashed": False,
    }
    DriveTransport._MOCK_DRIVE_STORE["trashed_file"] = {
        "id": "trashed_file",
        "name": "OldTrashed.pdf",
        "owner": mock_creds.user_email,
        "parents": ["root"],
        "trashed": True,
    }

    # Default: exclude trashed
    res_default = DriveTransport._list_files(
        params={"include_trashed": False},
        credentials=mock_creds,
        simulate=True,
    )
    assert len(res_default.items) == 1
    assert res_default.items[0]["id"] == "active_file"

    # Explicit: include trashed
    res_trashed = DriveTransport._list_files(
        params={"include_trashed": True},
        credentials=mock_creds,
        simulate=True,
    )
    assert len(res_trashed.items) == 2
