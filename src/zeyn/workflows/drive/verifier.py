"""
ZEYN_AI — Google Drive Independent T2 Verifier (Priority #6.1)
Enforces the core architectural invariant:

    ACTION != OUTCOME
    Drive API 200 OK ≠ File/Folder actually exists in Drive

After the Transport dispatches an operation, this verifier independently
queries the Drive API via a SEPARATE read-back path (GET /drive/v3/files/{id})
to confirm the resource actually exists and matches the authorized contract.

Verification invariants checked per operation type:

  UPLOAD   : file_id exists, name matches, NOT in trash
  CREATE   : folder_id exists, mimeType == google-apps.folder, name matches
  MOVE     : file_id exists, parent == destination_folder
  RENAME   : file_id exists, name == new_name
  SHARE    : permission record exists with correct emailAddress and role
  DELETE   : file_id does NOT exist (or is in trash) — absence is the proof
  LIST/SEARCH/DOWNLOAD/METADATA : success-flag verification only (read-only, non-destructive)

Architecture mirrors CalendarVerifier and IndependentMailboxVerifier exactly.
"""

import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx
from pydantic import BaseModel, Field

from src.zeyn.auth.google_oauth import GoogleOAuthCredentials, GoogleOAuthManager
from src.zeyn.workflows.drive.compiler import DriveOperation, DriveOperationContract
from src.zeyn.workflows.drive.transport import DriveTransport


# ──────────────────────────────────────────────── result model ───────────────

class DriveVerificationResult(BaseModel):
    """Full T2 independent verification result for one Drive operation."""
    verified: bool
    status: str  # "PROVEN", "RESOURCE_NOT_FOUND", "DISCREPANCY_DETECTED", "DELETION_CONFIRMED"
    verification_level: str = "T2_INDEPENDENT_READ_BACK"
    action_type: str
    resource_id: Optional[str] = None
    authoritative_record: Optional[Dict[str, Any]] = None
    discrepancies: List[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    retries_used: int = 0
    simulated: bool = False


# ────────────────────────────────────────────────── verifier ─────────────────

class DriveVerifier:
    """
    Level T2 Independent Read-Back Oracle for Google Drive operations.
    Uses a separate API path from the Transport to eliminate correlated failures.
    """

    DRIVE_API_BASE = "https://www.googleapis.com/drive/v3"

    @classmethod
    def verify(
        cls,
        operation: DriveOperation,
        transport_result: Any,  # DriveOperationResult
        contract: Optional[DriveOperationContract] = None,
        credentials: Optional[GoogleOAuthCredentials] = None,
        max_retries: int = 3,
        retry_delay_seconds: float = 0.1,
        simulate: bool = False,
    ) -> DriveVerificationResult:
        """
        Routes verification to the correct invariant-checker based on action_type.
        Falls back to simulation if credentials are absent.
        """
        # Resolve credentials if not provided
        if credentials is None and not simulate:
            if contract and hasattr(contract, "authorized_user"):
                try:
                    credentials = GoogleOAuthManager.get_valid_credentials(contract.authorized_user)
                except Exception:
                    credentials = None

        use_sim = simulate or (credentials is None)

        # Read-only operations: verify success flag only
        read_only = {
            "DRIVE_LIST_FILES",
            "DRIVE_SEARCH_FILES",
            "DRIVE_DOWNLOAD_FILE",
            "DRIVE_GET_METADATA",
        }
        if operation.action_type in read_only:
            return cls._verify_read_only(operation, transport_result, simulated=use_sim)

        # Mutating operations: verify resource state
        verifier_map = {
            "DRIVE_UPLOAD_FILE":   cls._verify_upload,
            "DRIVE_CREATE_FOLDER": cls._verify_create_folder,
            "DRIVE_MOVE_FILE":     cls._verify_move,
            "DRIVE_RENAME_FILE":   cls._verify_rename,
            "DRIVE_COPY_FILE":     cls._verify_copy,
            "DRIVE_SHARE_FILE":    cls._verify_share,
            "DRIVE_DELETE_FILE":   cls._verify_delete,
        }
        handler = verifier_map.get(operation.action_type)
        if not handler:
            return DriveVerificationResult(
                verified=False,
                status="UNKNOWN_ACTION_TYPE",
                action_type=operation.action_type,
                discrepancies=[f"No verifier registered for '{operation.action_type}'"],
                simulated=use_sim,
            )

        for attempt in range(max_retries):
            result = handler(
                operation=operation,
                transport_result=transport_result,
                credentials=credentials,
                simulate=use_sim,
            )
            result.retries_used = attempt
            if result.verified:
                return result
            # Retry on transient NOT_FOUND (eventual consistency)
            if result.status in ("RESOURCE_NOT_FOUND",) and attempt < max_retries - 1:
                time.sleep(retry_delay_seconds)
                continue
            return result

        return result  # exhausted retries

    # ─────────────────────────────────────── read-only verification ──────────

    @classmethod
    def _verify_read_only(
        cls,
        operation: DriveOperation,
        transport_result: Any,
        simulated: bool,
    ) -> DriveVerificationResult:
        """For read-only ops, verification is simply: did Transport succeed?"""
        if transport_result.success:
            return DriveVerificationResult(
                verified=True,
                status="PROVEN",
                action_type=operation.action_type,
                resource_id=transport_result.resource_id,
                authoritative_record={"items_count": len(transport_result.items)},
                simulated=simulated,
            )
        return DriveVerificationResult(
            verified=False,
            status="TRANSPORT_FAILURE",
            action_type=operation.action_type,
            discrepancies=[transport_result.error_message or "Transport returned failure"],
            simulated=simulated,
        )

    # ──────────────────────────────────────── upload verification ────────────

    @classmethod
    def _verify_upload(
        cls,
        operation: DriveOperation,
        transport_result: Any,
        credentials: Optional[GoogleOAuthCredentials],
        simulate: bool,
    ) -> DriveVerificationResult:
        resource_id = transport_result.resource_id
        expected_name = operation.parameters.get("file_name", "")

        if simulate:
            record = DriveTransport._MOCK_DRIVE_STORE.get(resource_id)
            if not record:
                return DriveVerificationResult(
                    verified=False, status="RESOURCE_NOT_FOUND",
                    action_type="DRIVE_UPLOAD_FILE", resource_id=resource_id,
                    discrepancies=[f"File '{resource_id}' not found in mock store after upload"],
                    simulated=True,
                )
            discrepancies = []
            if record.get("name") != expected_name:
                discrepancies.append(f"Name mismatch: expected '{expected_name}' got '{record.get('name')}'")
            return DriveVerificationResult(
                verified=len(discrepancies) == 0,
                status="PROVEN" if not discrepancies else "DISCREPANCY_DETECTED",
                action_type="DRIVE_UPLOAD_FILE",
                resource_id=resource_id,
                authoritative_record=record,
                discrepancies=discrepancies,
                simulated=True,
            )

        # Live verification
        assert credentials is not None
        record = cls._live_get_file(resource_id, credentials)
        if record is None:
            return DriveVerificationResult(
                verified=False, status="RESOURCE_NOT_FOUND",
                action_type="DRIVE_UPLOAD_FILE", resource_id=resource_id,
                discrepancies=["Drive API returned 404 for uploaded file"],
                simulated=False,
            )
        discrepancies = []
        if record.get("name") != expected_name:
            discrepancies.append(f"Name mismatch: expected '{expected_name}' got '{record.get('name')}'")
        if record.get("trashed"):
            discrepancies.append("File is marked as trashed immediately after upload")
        return DriveVerificationResult(
            verified=len(discrepancies) == 0,
            status="PROVEN" if not discrepancies else "DISCREPANCY_DETECTED",
            action_type="DRIVE_UPLOAD_FILE",
            resource_id=resource_id,
            authoritative_record=record,
            discrepancies=discrepancies,
            simulated=False,
        )

    # ──────────────────────────────── create folder verification ─────────────

    @classmethod
    def _verify_create_folder(
        cls,
        operation: DriveOperation,
        transport_result: Any,
        credentials: Optional[GoogleOAuthCredentials],
        simulate: bool,
    ) -> DriveVerificationResult:
        resource_id = transport_result.resource_id
        expected_name = operation.parameters.get("folder_name", "")

        if simulate:
            record = DriveTransport._MOCK_DRIVE_STORE.get(resource_id)
            if not record:
                return DriveVerificationResult(
                    verified=False, status="RESOURCE_NOT_FOUND",
                    action_type="DRIVE_CREATE_FOLDER", resource_id=resource_id,
                    discrepancies=["Folder not found in mock store"],
                    simulated=True,
                )
            discrepancies = []
            if record.get("name") != expected_name:
                discrepancies.append(f"Folder name mismatch: expected '{expected_name}'")
            if record.get("mimeType") != "application/vnd.google-apps.folder":
                discrepancies.append("mimeType is not google-apps.folder")
            return DriveVerificationResult(
                verified=len(discrepancies) == 0,
                status="PROVEN" if not discrepancies else "DISCREPANCY_DETECTED",
                action_type="DRIVE_CREATE_FOLDER",
                resource_id=resource_id,
                authoritative_record=record,
                discrepancies=discrepancies,
                simulated=True,
            )

        assert credentials is not None
        record = cls._live_get_file(resource_id, credentials)
        discrepancies = []
        if record is None:
            return DriveVerificationResult(
                verified=False, status="RESOURCE_NOT_FOUND",
                action_type="DRIVE_CREATE_FOLDER", resource_id=resource_id,
                discrepancies=["Folder 404 after creation"],
                simulated=False,
            )
        if record.get("name") != expected_name:
            discrepancies.append(f"Folder name mismatch: '{record.get('name')}'")
        if record.get("mimeType") != "application/vnd.google-apps.folder":
            discrepancies.append("mimeType is not google-apps.folder")
        return DriveVerificationResult(
            verified=len(discrepancies) == 0,
            status="PROVEN" if not discrepancies else "DISCREPANCY_DETECTED",
            action_type="DRIVE_CREATE_FOLDER",
            resource_id=resource_id,
            authoritative_record=record,
            discrepancies=discrepancies,
            simulated=False,
        )

    # ────────────────────────────────────────── move verification ────────────

    @classmethod
    def _verify_move(
        cls,
        operation: DriveOperation,
        transport_result: Any,
        credentials: Optional[GoogleOAuthCredentials],
        simulate: bool,
    ) -> DriveVerificationResult:
        resource_id = transport_result.resource_id
        expected_dest = operation.parameters.get("destination_folder", "root")

        if simulate:
            record = DriveTransport._MOCK_DRIVE_STORE.get(resource_id)
            if not record:
                return DriveVerificationResult(
                    verified=False, status="RESOURCE_NOT_FOUND",
                    action_type="DRIVE_MOVE_FILE", resource_id=resource_id,
                    discrepancies=["File not in mock store after move"],
                    simulated=True,
                )
            discrepancies = []
            if expected_dest not in (record.get("parents") or []):
                discrepancies.append(
                    f"Parent mismatch: expected '{expected_dest}', got {record.get('parents')}"
                )
            return DriveVerificationResult(
                verified=len(discrepancies) == 0,
                status="PROVEN" if not discrepancies else "DISCREPANCY_DETECTED",
                action_type="DRIVE_MOVE_FILE",
                resource_id=resource_id,
                authoritative_record=record,
                discrepancies=discrepancies,
                simulated=True,
            )

        assert credentials is not None
        record = cls._live_get_file(resource_id, credentials, fields="id,name,parents")
        discrepancies = []
        if record is None:
            return DriveVerificationResult(
                verified=False, status="RESOURCE_NOT_FOUND",
                action_type="DRIVE_MOVE_FILE", resource_id=resource_id,
                discrepancies=["File 404 after move"],
                simulated=False,
            )
        dest_id = expected_dest
        if expected_dest and expected_dest != "root":
            from src.zeyn.workflows.drive.transport import _resolve_file_id_by_name
            res_id = _resolve_file_id_by_name(expected_dest, credentials)
            if res_id:
                dest_id = res_id
        if expected_dest not in (record.get("parents") or []) and dest_id not in (record.get("parents") or []):
            discrepancies.append(f"Parent mismatch after move")
        return DriveVerificationResult(
            verified=len(discrepancies) == 0,
            status="PROVEN" if not discrepancies else "DISCREPANCY_DETECTED",
            action_type="DRIVE_MOVE_FILE",
            resource_id=resource_id,
            authoritative_record=record,
            discrepancies=discrepancies,
            simulated=False,
        )

    # ──────────────────────────────────────── rename verification ────────────

    @classmethod
    def _verify_rename(
        cls,
        operation: DriveOperation,
        transport_result: Any,
        credentials: Optional[GoogleOAuthCredentials],
        simulate: bool,
    ) -> DriveVerificationResult:
        resource_id = transport_result.resource_id
        expected_name = operation.parameters.get("new_name", "")

        if simulate:
            record = DriveTransport._MOCK_DRIVE_STORE.get(resource_id)
            if not record:
                return DriveVerificationResult(
                    verified=False, status="RESOURCE_NOT_FOUND",
                    action_type="DRIVE_RENAME_FILE", resource_id=resource_id,
                    discrepancies=["File not found after rename"],
                    simulated=True,
                )
            actual_name = record.get("name", "")
            if actual_name != expected_name:
                return DriveVerificationResult(
                    verified=False, status="DISCREPANCY_DETECTED",
                    action_type="DRIVE_RENAME_FILE", resource_id=resource_id,
                    discrepancies=[f"Name not updated: expected '{expected_name}', found '{actual_name}'"],
                    authoritative_record=record, simulated=True,
                )
            return DriveVerificationResult(
                verified=True, status="PROVEN",
                action_type="DRIVE_RENAME_FILE", resource_id=resource_id,
                authoritative_record=record, simulated=True,
            )

        assert credentials is not None
        record = cls._live_get_file(resource_id, credentials, fields="id,name")
        if record is None:
            return DriveVerificationResult(
                verified=False, status="RESOURCE_NOT_FOUND",
                action_type="DRIVE_RENAME_FILE", resource_id=resource_id,
                discrepancies=["File 404 after rename"],
                simulated=False,
            )
        if record.get("name") != expected_name:
            return DriveVerificationResult(
                verified=False, status="DISCREPANCY_DETECTED",
                action_type="DRIVE_RENAME_FILE",
                discrepancies=[f"Name not updated: got '{record.get('name')}'"],
                authoritative_record=record, simulated=False,
            )
        return DriveVerificationResult(
            verified=True, status="PROVEN",
            action_type="DRIVE_RENAME_FILE", resource_id=resource_id,
            authoritative_record=record, simulated=False,
        )

    # ──────────────────────────────────────── copy verification ──────────────

    @classmethod
    def _verify_copy(
        cls,
        operation: DriveOperation,
        transport_result: Any,
        credentials: Optional[GoogleOAuthCredentials],
        simulate: bool,
    ) -> DriveVerificationResult:
        resource_id = transport_result.resource_id
        expected_name = operation.parameters.get("new_name", "")
        original_id = operation.parameters.get("file_id", "")

        if simulate:
            record = DriveTransport._MOCK_DRIVE_STORE.get(resource_id)
            if not record:
                return DriveVerificationResult(
                    verified=False, status="RESOURCE_NOT_FOUND",
                    action_type="DRIVE_COPY_FILE", resource_id=resource_id,
                    discrepancies=["Copy not found in mock store"],
                    simulated=True,
                )
            discrepancies = []
            actual_name = record.get("name", "")
            if expected_name and actual_name != expected_name:
                discrepancies.append(f"Name mismatch: expected '{expected_name}', found '{actual_name}'")
            if original_id and resource_id == original_id:
                discrepancies.append("Copied file ID must not match original file ID")
            return DriveVerificationResult(
                verified=len(discrepancies) == 0,
                status="PROVEN" if not discrepancies else "DISCREPANCY_DETECTED",
                action_type="DRIVE_COPY_FILE", resource_id=resource_id,
                authoritative_record=record, discrepancies=discrepancies,
                simulated=True,
            )

        assert credentials is not None
        record = cls._live_get_file(resource_id, credentials, fields="id,name,mimeType,parents,webViewLink")
        if record is None:
            return DriveVerificationResult(
                verified=False, status="RESOURCE_NOT_FOUND",
                action_type="DRIVE_COPY_FILE", resource_id=resource_id,
                discrepancies=["Copy 404 after copy operation"],
                simulated=False,
            )
        discrepancies = []
        if expected_name and record.get("name") != expected_name:
            discrepancies.append(f"Name mismatch: expected '{expected_name}', got '{record.get('name')}'")
        if original_id and resource_id == original_id:
            discrepancies.append("Copied file ID must not match original file ID")
        return DriveVerificationResult(
            verified=len(discrepancies) == 0,
            status="PROVEN" if not discrepancies else "DISCREPANCY_DETECTED",
            action_type="DRIVE_COPY_FILE", resource_id=resource_id,
            authoritative_record=record, discrepancies=discrepancies,
            simulated=False,
        )

    # ──────────────────────────────────────── share verification ─────────────

    @classmethod
    def _verify_share(
        cls,
        operation: DriveOperation,
        transport_result: Any,
        credentials: Optional[GoogleOAuthCredentials],
        simulate: bool,
    ) -> DriveVerificationResult:
        resource_id = transport_result.resource_id
        expected_email = operation.parameters.get("share_email", "")
        expected_role = operation.parameters.get("permission_role", "reader")

        if simulate:
            perms = DriveTransport._MOCK_PERMISSIONS_STORE.get(resource_id, [])
            match = next(
                (p for p in perms if p.get("emailAddress") == expected_email and p.get("role") == expected_role),
                None,
            )
            if match:
                return DriveVerificationResult(
                    verified=True, status="PROVEN",
                    action_type="DRIVE_SHARE_FILE", resource_id=resource_id,
                    authoritative_record=match, simulated=True,
                )
            return DriveVerificationResult(
                verified=False, status="DISCREPANCY_DETECTED",
                action_type="DRIVE_SHARE_FILE", resource_id=resource_id,
                discrepancies=[
                    f"Permission for '{expected_email}' role='{expected_role}' not found in mock store"
                ],
                simulated=True,
            )

        assert credentials is not None
        headers = {"Authorization": f"Bearer {credentials.access_token}"}
        try:
            resp = httpx.get(
                f"{cls.DRIVE_API_BASE}/files/{resource_id}/permissions",
                headers=headers,
                params={"fields": "permissions(id,emailAddress,role)"},
                timeout=30,
            )
            resp.raise_for_status()
            perms = resp.json().get("permissions", [])
            match = next(
                (p for p in perms if p.get("emailAddress") == expected_email),
                None,
            )
            if not match:
                return DriveVerificationResult(
                    verified=False, status="DISCREPANCY_DETECTED",
                    action_type="DRIVE_SHARE_FILE", resource_id=resource_id,
                    discrepancies=[f"Permission for '{expected_email}' not found"],
                    simulated=False,
                )
            discrepancies = []
            if match.get("role") != expected_role:
                discrepancies.append(f"Role mismatch: expected '{expected_role}', got '{match.get('role')}'")
            return DriveVerificationResult(
                verified=len(discrepancies) == 0,
                status="PROVEN" if not discrepancies else "DISCREPANCY_DETECTED",
                action_type="DRIVE_SHARE_FILE", resource_id=resource_id,
                authoritative_record=match, discrepancies=discrepancies, simulated=False,
            )
        except httpx.HTTPStatusError as exc:
            return DriveVerificationResult(
                verified=False, status="VERIFICATION_ERROR",
                action_type="DRIVE_SHARE_FILE",
                discrepancies=[f"Permissions API failed: HTTP {exc.response.status_code}"],
                simulated=False,
            )

    # ──────────────────────────────────────── delete verification ────────────

    @classmethod
    def _verify_delete(
        cls,
        operation: DriveOperation,
        transport_result: Any,
        credentials: Optional[GoogleOAuthCredentials],
        simulate: bool,
    ) -> DriveVerificationResult:
        """For DELETE, ABSENCE of the resource is the proof."""
        resource_id = transport_result.resource_id or operation.parameters.get("file_id", "")

        if simulate:
            still_exists = resource_id in DriveTransport._MOCK_DRIVE_STORE
            if still_exists:
                return DriveVerificationResult(
                    verified=False, status="DISCREPANCY_DETECTED",
                    action_type="DRIVE_DELETE_FILE", resource_id=resource_id,
                    discrepancies=["File still present in mock store after DELETE"],
                    simulated=True,
                )
            return DriveVerificationResult(
                verified=True, status="DELETION_CONFIRMED",
                action_type="DRIVE_DELETE_FILE", resource_id=resource_id,
                simulated=True,
            )

        assert credentials is not None
        record = cls._live_get_file(resource_id, credentials)
        if record is None:
            # 404 → deletion confirmed
            return DriveVerificationResult(
                verified=True, status="DELETION_CONFIRMED",
                action_type="DRIVE_DELETE_FILE", resource_id=resource_id, simulated=False,
            )
        if record.get("trashed"):
            return DriveVerificationResult(
                verified=True, status="DELETION_CONFIRMED",
                action_type="DRIVE_DELETE_FILE", resource_id=resource_id,
                authoritative_record=record, simulated=False,
            )
        return DriveVerificationResult(
            verified=False, status="DISCREPANCY_DETECTED",
            action_type="DRIVE_DELETE_FILE", resource_id=resource_id,
            discrepancies=["File still accessible and not trashed after DELETE"],
            authoritative_record=record, simulated=False,
        )

    # ────────────────────────────────────────── live helper ──────────────────

    @classmethod
    def _live_get_file(
        cls,
        file_id: str,
        credentials: GoogleOAuthCredentials,
        fields: str = "id,name,mimeType,parents,trashed,size,webViewLink,createdTime,modifiedTime",
    ) -> Optional[Dict[str, Any]]:
        """Non-mutating read-back probe via Drive API."""
        try:
            headers = {"Authorization": f"Bearer {credentials.access_token}"}
            resp = httpx.get(
                f"{cls.DRIVE_API_BASE}/files/{file_id}",
                headers=headers,
                params={"fields": fields},
                timeout=20,
            )
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return resp.json()
        except Exception:
            return None
