"""
ZEYN_AI — Google Drive Transport Adapter (Priority #6.1)
Dispatches authorized Drive operations to the Google Drive REST API v3.
Provides a deterministic mock store for ₹0 testing without credentials.

Core Invariant: ACTION != OUTCOME
  A 200 OK from the Drive API does NOT mean the file exists on disk.
  The Transport ONLY dispatches; the T2 Verifier independently confirms existence.

Architecture mirrors CalendarTransport exactly:
  - Live path: Google Drive REST API via OAuth 2.0 access token
  - Simulation path: In-memory dict store (test isolation, zero cost)
  - Both paths return DriveOperationResult with consistent fields
"""

import io
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx
from pydantic import BaseModel, Field

from src.zeyn.auth.google_oauth import GoogleOAuthCredentials, GoogleOAuthManager
from src.zeyn.workflows.drive.compiler import DriveOperation, DriveOperationContract


# ─────────────────────────────────────────────── result model ────────────────

class DriveOperationResult(BaseModel):
    """Outcome of one atomic Drive operation dispatch."""
    success: bool
    action_type: str
    resource_id: Optional[str] = None          # file / folder id created or modified
    resource_name: Optional[str] = None
    resource_url: Optional[str] = None
    items: List[Dict[str, Any]] = Field(default_factory=list)  # list / search results
    raw_response: Optional[Dict[str, Any]] = Field(default=None)
    error_message: Optional[str] = None
    simulated: bool = False
    dispatched_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    pages_fetched: int = 1
    next_page_token: Optional[str] = None


# ─────────────────────────────────────────────── transport ───────────────────

class DriveTransport:
    """
    Google Drive REST API v3 transport adapter.
    All mutations are gated — this class NEVER calls the API directly;
    it is invoked exclusively by the Executor after the Control Plane authorizes.
    """

    DRIVE_API_BASE = "https://www.googleapis.com/drive/v3"
    UPLOAD_API_BASE = "https://www.googleapis.com/upload/drive/v3"

    # ── Simulation store (mirrors CalendarTransport._MOCK_CALENDAR_STORE) ────
    _MOCK_DRIVE_STORE: Dict[str, Dict[str, Any]] = {}   # file_id → metadata
    _MOCK_PERMISSIONS_STORE: Dict[str, List[Dict[str, Any]]] = {}  # file_id → [perm]

    @classmethod
    def reset_mock(cls) -> None:
        """Resets all mock stores for test isolation."""
        cls._MOCK_DRIVE_STORE.clear()
        cls._MOCK_PERMISSIONS_STORE.clear()

    @classmethod
    def reset_mock_store(cls) -> None:
        cls.reset_mock()

    # ─────────────────────────────────────────── public dispatch entry point ──

    @classmethod
    def dispatch(
        cls,
        operation: DriveOperation,
        contract: DriveOperationContract,
        credentials: Optional[GoogleOAuthCredentials] = None,
        simulate: bool = False,
    ) -> DriveOperationResult:
        """
        Routes an authorized DriveOperation to the correct transport method.
        Falls back to simulation when credentials are not available.
        """
        # Resolve credentials if not provided
        if credentials is None and not simulate:
            try:
                user = contract.authorized_user
                credentials = GoogleOAuthManager.get_valid_credentials(user)
            except Exception:
                credentials = None

        use_sim = simulate or (credentials is None)

        dispatch_map = {
            "DRIVE_UPLOAD_FILE":    cls._upload_file,
            "DRIVE_CREATE_FOLDER":  cls._create_folder,
            "DRIVE_LIST_FILES":     cls._list_files,
            "DRIVE_DOWNLOAD_FILE":  cls._download_file,
            "DRIVE_MOVE_FILE":      cls._move_file,
            "DRIVE_RENAME_FILE":    cls._rename_file,
            "DRIVE_COPY_FILE":      cls._copy_file,
            "DRIVE_SHARE_FILE":     cls._share_file,
            "DRIVE_DELETE_FILE":    cls._delete_file,
            "DRIVE_SEARCH_FILES":   cls._search_files,
            "DRIVE_GET_METADATA":   cls._get_metadata,
        }
        handler = dispatch_map.get(operation.action_type)
        if not handler:
            return DriveOperationResult(
                success=False,
                action_type=operation.action_type,
                error_message=f"Unknown Drive action_type: '{operation.action_type}'",
                simulated=use_sim,
            )

        # Pass contract authorized user for tenant isolation
        params = dict(operation.parameters)
        if contract and contract.authorized_user:
            params["owner_email"] = contract.authorized_user

        return handler(params, credentials=credentials, simulate=use_sim)

    # ─────────────────────────────────────────────── operation handlers ───────

    @classmethod
    def _upload_file(
        cls,
        params: Dict[str, Any],
        credentials: Optional[GoogleOAuthCredentials],
        simulate: bool,
    ) -> DriveOperationResult:
        file_name = params.get("file_name", "unnamed.bin")
        file_path = params.get("file_path", "")
        target_folder = params.get("target_folder", "root")

        owner_email = (params.get("owner_email") or (credentials.user_email if credentials else "manju.papasani@gmail.com")).strip().lower()

        if simulate:
            file_id = f"SIM-FILE-{uuid.uuid4().hex[:12].upper()}"
            record = {
                "id": file_id,
                "name": file_name,
                "mimeType": _infer_mime(file_name),
                "parents": [target_folder],
                "webViewLink": f"https://drive.google.com/file/d/{file_id}/view",
                "createdTime": datetime.now(timezone.utc).isoformat(),
                "size": "0",
                "owner": owner_email,
            }
            cls._MOCK_DRIVE_STORE[file_id] = record
            try:
                from src.zeyn.security.drive_security import DriveTenantStore
                DriveTenantStore.register_file(
                    owner_email=owner_email,
                    file_id=file_id,
                    file_name=file_name,
                    mime_type=record["mimeType"],
                )
            except Exception:
                pass
            return DriveOperationResult(
                success=True, action_type="DRIVE_UPLOAD_FILE",
                resource_id=file_id, resource_name=file_name,
                resource_url=record["webViewLink"],
                raw_response=record, simulated=True,
            )

        # Live path
        assert credentials is not None
        headers = {"Authorization": f"Bearer {credentials.access_token}"}
        metadata = {"name": file_name, "parents": [target_folder]}

        file_content = b""
        if file_path and os.path.exists(file_path):
            with open(file_path, "rb") as fh:
                file_content = fh.read()

        try:
            # Multipart upload
            resp = httpx.post(
                f"{cls.UPLOAD_API_BASE}/files?uploadType=multipart",
                headers=headers,
                files={
                    "metadata": (None, json.dumps(metadata), "application/json"),
                    "file":     (file_name, io.BytesIO(file_content), _infer_mime(file_name)),
                },
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
            return DriveOperationResult(
                success=True, action_type="DRIVE_UPLOAD_FILE",
                resource_id=data.get("id"), resource_name=data.get("name"),
                resource_url=data.get("webViewLink"),
                raw_response=data, simulated=False,
            )
        except httpx.HTTPStatusError as exc:
            return DriveOperationResult(
                success=False, action_type="DRIVE_UPLOAD_FILE",
                error_message=f"Drive upload failed: HTTP {exc.response.status_code} — {exc.response.text[:500]}",
                simulated=False,
            )

    @classmethod
    def _create_folder(
        cls,
        params: Dict[str, Any],
        credentials: Optional[GoogleOAuthCredentials],
        simulate: bool,
    ) -> DriveOperationResult:
        folder_name = params.get("folder_name", "Untitled Folder")
        parent = params.get("parent_folder", "root")

        if simulate:
            folder_id = f"SIM-FOLDER-{uuid.uuid4().hex[:12].upper()}"
            record = {
                "id": folder_id,
                "name": folder_name,
                "mimeType": "application/vnd.google-apps.folder",
                "parents": [parent],
                "webViewLink": f"https://drive.google.com/drive/folders/{folder_id}",
                "createdTime": datetime.now(timezone.utc).isoformat(),
            }
            cls._MOCK_DRIVE_STORE[folder_id] = record
            return DriveOperationResult(
                success=True, action_type="DRIVE_CREATE_FOLDER",
                resource_id=folder_id, resource_name=folder_name,
                resource_url=record["webViewLink"],
                raw_response=record, simulated=True,
            )

        assert credentials is not None
        headers = {"Authorization": f"Bearer {credentials.access_token}", "Content-Type": "application/json"}
        body = {"name": folder_name, "mimeType": "application/vnd.google-apps.folder", "parents": [parent]}
        try:
            resp = httpx.post(f"{cls.DRIVE_API_BASE}/files", headers=headers, json=body, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            return DriveOperationResult(
                success=True, action_type="DRIVE_CREATE_FOLDER",
                resource_id=data.get("id"), resource_name=data.get("name"),
                resource_url=data.get("webViewLink"),
                raw_response=data, simulated=False,
            )
        except httpx.HTTPStatusError as exc:
            return DriveOperationResult(
                success=False, action_type="DRIVE_CREATE_FOLDER",
                error_message=f"Create folder failed: HTTP {exc.response.status_code}",
                simulated=False,
            )

    @classmethod
    def _list_files(
        cls,
        params: Dict[str, Any],
        credentials: Optional[GoogleOAuthCredentials],
        simulate: bool,
    ) -> DriveOperationResult:
        folder = params.get("folder")
        page_size = int(params.get("page_size", 50))
        max_results = int(params.get("max_results", 50))
        include_trashed = bool(params.get("include_trashed", False))

        owner_email = (params.get("owner_email") or (credentials.user_email if credentials else "manju.papasani@gmail.com")).strip().lower()

        if simulate:
            all_mock = [
                v for v in cls._MOCK_DRIVE_STORE.values()
                if v.get("owner", "manju.papasani@gmail.com").lower() == owner_email
                and (include_trashed or not v.get("trashed", False))
                and (not folder or folder == "all" or folder in (v.get("parents") or ["root"]))
            ]
            seen_ids = set()
            unique_mock = []
            for item in all_mock:
                iid = item.get("id") or item.get("file_id")
                if iid not in seen_ids:
                    seen_ids.add(iid)
                    unique_mock.append(item)

            # Manual page_token pagination mode
            req_token = params.get("page_token")
            if req_token is not None:
                page_token_idx = 0
                if req_token and req_token.startswith("sim_tok_"):
                    try:
                        page_token_idx = int(req_token.replace("sim_tok_", ""))
                    except ValueError:
                        page_token_idx = 0
                slice_items = unique_mock[page_token_idx : page_token_idx + page_size]
                next_tok = f"sim_tok_{page_token_idx + page_size}" if (page_token_idx + page_size) < len(unique_mock) else None
                return DriveOperationResult(
                    success=True,
                    action_type="DRIVE_LIST_FILES",
                    items=slice_items,
                    pages_fetched=1,
                    next_page_token=next_tok,
                    simulated=True,
                )

            # Automatic multi-page retrieval up to max_results
            items_to_return = unique_mock[:max_results]
            pages_count = max(1, (len(items_to_return) + page_size - 1) // page_size) if items_to_return else 1
            return DriveOperationResult(
                success=True,
                action_type="DRIVE_LIST_FILES",
                items=items_to_return,
                pages_fetched=pages_count,
                simulated=True,
            )

        if not credentials:
            return DriveOperationResult(
                success=False,
                action_type="DRIVE_LIST_FILES",
                error_message="Authentication error: Missing or expired Google OAuth credentials",
                simulated=False,
            )

        headers = {"Authorization": f"Bearer {credentials.access_token}"}
        q_parts = []
        if not include_trashed:
            q_parts.append("trashed = false")
        if folder and folder != "all":
            q_parts.append(f"'{folder}' in parents")
        q = " and ".join(q_parts)

        fields = "nextPageToken, files(id, name, mimeType, modifiedTime, webViewLink)"
        items: List[Dict[str, Any]] = []
        seen_ids = set()
        page_token = params.get("page_token")
        pages_fetched = 0
        single_page_mode = "page_token" in params

        try:
            while len(items) < max_results:
                chunk_size = min(page_size, max_results - len(items) if not single_page_mode else page_size)
                req_params: Dict[str, Any] = {
                    "pageSize": chunk_size,
                    "fields": fields,
                }
                if q:
                    req_params["q"] = q
                if page_token:
                    req_params["pageToken"] = page_token

                resp = httpx.get(
                    f"{cls.DRIVE_API_BASE}/files",
                    headers=headers,
                    params=req_params,
                    timeout=30,
                )
                pages_fetched += 1
                resp.raise_for_status()
                data = resp.json()

                raw_files = data.get("files", [])
                for f in raw_files:
                    fid = f.get("id")
                    if fid and fid not in seen_ids:
                        seen_ids.add(fid)
                        items.append(f)
                        if len(items) >= max_results:
                            break

                page_token = data.get("nextPageToken")
                if single_page_mode or not page_token:
                    break

            return DriveOperationResult(
                success=True,
                action_type="DRIVE_LIST_FILES",
                items=items,
                pages_fetched=pages_fetched,
                next_page_token=page_token,
                raw_response={"total_items": len(items)},
                simulated=False,
            )
        except httpx.HTTPStatusError as exc:
            return DriveOperationResult(
                success=False,
                action_type="DRIVE_LIST_FILES",
                error_message=f"List files failed: HTTP {exc.response.status_code} - {exc.response.text}",
                simulated=False,
            )
        except Exception as exc:
            return DriveOperationResult(
                success=False,
                action_type="DRIVE_LIST_FILES",
                error_message=f"Network/API error listing files: {str(exc)}",
                simulated=False,
            )

    @classmethod
    def _download_file(
        cls,
        params: Dict[str, Any],
        credentials: Optional[GoogleOAuthCredentials],
        simulate: bool,
    ) -> DriveOperationResult:
        file_id = params.get("file_id", "")
        file_name = params.get("file_name", "")

        owner_email = (params.get("owner_email") or (credentials.user_email if credentials else "manju.papasani@gmail.com")).strip().lower()

        if simulate:
            # Locate by ID or name in mock store strictly for authenticated tenant
            record = cls._MOCK_DRIVE_STORE.get(file_id)
            if not record and file_name:
                record = next(
                    (v for v in cls._MOCK_DRIVE_STORE.values() if v.get("name") == file_name and v.get("owner", "manju.papasani@gmail.com").lower() == owner_email),
                    None,
                )
            if record:
                if record.get("owner", "manju.papasani@gmail.com").lower() != owner_email:
                    return DriveOperationResult(
                        success=False, action_type="DRIVE_DOWNLOAD_FILE",
                        error_message=f"Access denied: File '{file_id}' does not belong to authorized user.",
                        simulated=True,
                    )
                return DriveOperationResult(
                    success=True, action_type="DRIVE_DOWNLOAD_FILE",
                    resource_id=record["id"], resource_name=record.get("name"),
                    raw_response=record, simulated=True,
                )
            return DriveOperationResult(
                success=False, action_type="DRIVE_DOWNLOAD_FILE",
                error_message=f"File not found in mock store: id='{file_id}' name='{file_name}'",
                simulated=True,
            )

        assert credentials is not None
        if not file_id:
            # Resolve by name first
            file_id = _resolve_file_id_by_name(file_name, credentials)
        if not file_id:
            return DriveOperationResult(
                success=False, action_type="DRIVE_DOWNLOAD_FILE",
                error_message=f"Could not resolve file_id for '{file_name}'",
                simulated=False,
            )
        headers = {"Authorization": f"Bearer {credentials.access_token}"}
        try:
            resp = httpx.get(f"{cls.DRIVE_API_BASE}/files/{file_id}?alt=media", headers=headers, timeout=60)
            resp.raise_for_status()
            return DriveOperationResult(
                success=True, action_type="DRIVE_DOWNLOAD_FILE",
                resource_id=file_id, resource_name=file_name, simulated=False,
            )
        except httpx.HTTPStatusError as exc:
            return DriveOperationResult(
                success=False, action_type="DRIVE_DOWNLOAD_FILE",
                error_message=f"Download failed: HTTP {exc.response.status_code}",
                simulated=False,
            )

    @classmethod
    def _move_file(
        cls,
        params: Dict[str, Any],
        credentials: Optional[GoogleOAuthCredentials],
        simulate: bool,
    ) -> DriveOperationResult:
        file_id = params.get("file_id", "")
        file_name = params.get("file_name", "")
        destination = params.get("destination_folder", "root")

        if simulate:
            record = cls._MOCK_DRIVE_STORE.get(file_id)
            if not record and file_name:
                for fid, v in cls._MOCK_DRIVE_STORE.items():
                    if v.get("name") == file_name:
                        file_id, record = fid, v
                        break
            if record:
                record["parents"] = [destination]
                cls._MOCK_DRIVE_STORE[file_id] = record
                return DriveOperationResult(
                    success=True, action_type="DRIVE_MOVE_FILE",
                    resource_id=file_id, resource_name=record.get("name"),
                    resource_url=record.get("webViewLink"),
                    raw_response=record, simulated=True,
                )
            return DriveOperationResult(
                success=False, action_type="DRIVE_MOVE_FILE",
                error_message=f"File not found: '{file_name or file_id}'",
                simulated=True,
            )

        assert credentials is not None
        if not file_id:
            file_id = _resolve_file_id_by_name(file_name, credentials)
        headers = {"Authorization": f"Bearer {credentials.access_token}", "Content-Type": "application/json"}
        dest_id = destination
        if destination and destination != "root":
            resolved_dest = _resolve_file_id_by_name(destination, credentials)
            if resolved_dest:
                dest_id = resolved_dest
        try:
            # Get current parents first
            meta_resp = httpx.get(f"{cls.DRIVE_API_BASE}/files/{file_id}?fields=parents", headers=headers, timeout=30)
            meta_resp.raise_for_status()
            old_parents = ",".join(meta_resp.json().get("parents", []))
            resp = httpx.patch(
                f"{cls.DRIVE_API_BASE}/files/{file_id}",
                headers=headers,
                params={"addParents": dest_id, "removeParents": old_parents, "fields": "id,name,parents,webViewLink"},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            return DriveOperationResult(
                success=True, action_type="DRIVE_MOVE_FILE",
                resource_id=data.get("id"), resource_name=data.get("name"),
                resource_url=data.get("webViewLink"),
                raw_response=data, simulated=False,
            )
        except httpx.HTTPStatusError as exc:
            return DriveOperationResult(
                success=False, action_type="DRIVE_MOVE_FILE",
                error_message=f"Move failed: HTTP {exc.response.status_code}",
                simulated=False,
            )

    @classmethod
    def _rename_file(
        cls,
        params: Dict[str, Any],
        credentials: Optional[GoogleOAuthCredentials],
        simulate: bool,
    ) -> DriveOperationResult:
        file_id = params.get("file_id", "")
        file_name = params.get("file_name", "")
        new_name = params.get("new_name", "")

        if simulate:
            record = cls._MOCK_DRIVE_STORE.get(file_id)
            if not record and file_name:
                for fid, v in cls._MOCK_DRIVE_STORE.items():
                    if v.get("name") == file_name:
                        file_id, record = fid, v
                        break
            if record:
                record["name"] = new_name
                cls._MOCK_DRIVE_STORE[file_id] = record
                return DriveOperationResult(
                    success=True, action_type="DRIVE_RENAME_FILE",
                    resource_id=file_id, resource_name=new_name,
                    resource_url=record.get("webViewLink"),
                    raw_response=record, simulated=True,
                )
            return DriveOperationResult(
                success=False, action_type="DRIVE_RENAME_FILE",
                error_message=f"File not found: '{file_name or file_id}'",
                simulated=True,
            )

        assert credentials is not None
        if not file_id:
            file_id = _resolve_file_id_by_name(file_name, credentials)
        headers = {"Authorization": f"Bearer {credentials.access_token}", "Content-Type": "application/json"}
        try:
            resp = httpx.patch(
                f"{cls.DRIVE_API_BASE}/files/{file_id}",
                headers=headers,
                json={"name": new_name},
                params={"fields": "id,name,webViewLink"},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            return DriveOperationResult(
                success=True, action_type="DRIVE_RENAME_FILE",
                resource_id=data.get("id"), resource_name=data.get("name"),
                resource_url=data.get("webViewLink"),
                raw_response=data, simulated=False,
            )
        except httpx.HTTPStatusError as exc:
            return DriveOperationResult(
                success=False, action_type="DRIVE_RENAME_FILE",
                error_message=f"Rename failed: HTTP {exc.response.status_code}",
                simulated=False,
            )

    @classmethod
    def _copy_file(
        cls,
        params: Dict[str, Any],
        credentials: Optional[GoogleOAuthCredentials],
        simulate: bool,
    ) -> DriveOperationResult:
        file_id = params.get("file_id", "")
        file_name = params.get("file_name", "")
        new_name = params.get("new_name", "")

        owner_email = (params.get("owner_email") or (credentials.user_email if credentials else "manju.papasani@gmail.com")).strip().lower()

        if simulate:
            record = cls._MOCK_DRIVE_STORE.get(file_id)
            if not record and file_name:
                for fid, v in cls._MOCK_DRIVE_STORE.items():
                    if v.get("name") == file_name:
                        file_id, record = fid, v
                        break
            if record:
                copy_id = f"SIM-COPY-{uuid.uuid4().hex[:10].upper()}"
                copy_name = new_name or f"Copy of {record.get('name', 'file')}"
                copy_record = dict(record)
                copy_record["id"] = copy_id
                copy_record["name"] = copy_name
                copy_record["webViewLink"] = f"https://drive.google.com/file/d/{copy_id}/view"
                copy_record["createdTime"] = datetime.now(timezone.utc).isoformat()
                copy_record["modifiedTime"] = datetime.now(timezone.utc).isoformat()
                cls._MOCK_DRIVE_STORE[copy_id] = copy_record
                try:
                    from src.zeyn.security.drive_security import DriveTenantStore
                    DriveTenantStore.register_file(
                        owner_email=owner_email,
                        file_id=copy_id,
                        file_name=copy_name,
                        mime_type=copy_record.get("mimeType", "application/octet-stream"),
                    )
                except Exception:
                    pass
                return DriveOperationResult(
                    success=True,
                    action_type="DRIVE_COPY_FILE",
                    resource_id=copy_id,
                    resource_name=copy_name,
                    resource_url=copy_record["webViewLink"],
                    raw_response=copy_record,
                    simulated=True,
                )
            return DriveOperationResult(
                success=False,
                action_type="DRIVE_COPY_FILE",
                error_message=f"File not found to copy: '{file_name or file_id}'",
                simulated=True,
            )

        assert credentials is not None
        if not file_id:
            file_id = _resolve_file_id_by_name(file_name, credentials)
        if not file_id:
            return DriveOperationResult(
                success=False,
                action_type="DRIVE_COPY_FILE",
                error_message=f"Could not resolve file_id for '{file_name}'",
                simulated=False,
            )
        headers = {"Authorization": f"Bearer {credentials.access_token}", "Content-Type": "application/json"}
        body = {}
        if new_name:
            body["name"] = new_name
        try:
            resp = httpx.post(
                f"{cls.DRIVE_API_BASE}/files/{file_id}/copy",
                headers=headers,
                json=body,
                params={"fields": "id,name,mimeType,parents,webViewLink,createdTime,modifiedTime,size"},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            return DriveOperationResult(
                success=True,
                action_type="DRIVE_COPY_FILE",
                resource_id=data.get("id"),
                resource_name=data.get("name"),
                resource_url=data.get("webViewLink"),
                raw_response=data,
                simulated=False,
            )
        except httpx.HTTPStatusError as exc:
            return DriveOperationResult(
                success=False,
                action_type="DRIVE_COPY_FILE",
                error_message=f"Copy failed: HTTP {exc.response.status_code}",
                simulated=False,
            )

    @classmethod
    def _share_file(
        cls,
        params: Dict[str, Any],
        credentials: Optional[GoogleOAuthCredentials],
        simulate: bool,
    ) -> DriveOperationResult:
        file_id = params.get("file_id", "")
        file_name = params.get("file_name", "")
        share_email = params.get("share_email", "")
        role = params.get("permission_role", "reader")

        if simulate:
            record = cls._MOCK_DRIVE_STORE.get(file_id)
            if not record and file_name:
                for fid, v in cls._MOCK_DRIVE_STORE.items():
                    if v.get("name") == file_name:
                        file_id, record = fid, v
                        break
            if record:
                perm = {"emailAddress": share_email, "role": role, "type": "user"}
                cls._MOCK_PERMISSIONS_STORE.setdefault(file_id, []).append(perm)
                return DriveOperationResult(
                    success=True, action_type="DRIVE_SHARE_FILE",
                    resource_id=file_id, resource_name=record.get("name"),
                    resource_url=record.get("webViewLink"),
                    raw_response=perm, simulated=True,
                )
            return DriveOperationResult(
                success=False, action_type="DRIVE_SHARE_FILE",
                error_message=f"File not found: '{file_name or file_id}'",
                simulated=True,
            )

        assert credentials is not None
        if not file_id:
            file_id = _resolve_file_id_by_name(file_name, credentials)
        headers = {"Authorization": f"Bearer {credentials.access_token}", "Content-Type": "application/json"}
        body = {"type": "user", "role": role, "emailAddress": share_email}
        try:
            resp = httpx.post(
                f"{cls.DRIVE_API_BASE}/files/{file_id}/permissions",
                headers=headers,
                json=body,
                params={"sendNotificationEmail": "false", "fields": "id,role,emailAddress"},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()

            # Retrieve direct webViewLink to return to user
            file_link = None
            try:
                meta_resp = httpx.get(f"{cls.DRIVE_API_BASE}/files/{file_id}?fields=webViewLink", headers=headers, timeout=10)
                if meta_resp.is_success:
                    file_link = meta_resp.json().get("webViewLink")
            except Exception:
                pass

            return DriveOperationResult(
                success=True, action_type="DRIVE_SHARE_FILE",
                resource_id=file_id, resource_url=file_link,
                raw_response=data, simulated=False,
            )
        except httpx.HTTPStatusError as exc:
            return DriveOperationResult(
                success=False, action_type="DRIVE_SHARE_FILE",
                error_message=f"Share failed: HTTP {exc.response.status_code}",
                simulated=False,
            )

    @classmethod
    def _delete_file(
        cls,
        params: Dict[str, Any],
        credentials: Optional[GoogleOAuthCredentials],
        simulate: bool,
    ) -> DriveOperationResult:
        file_id = params.get("file_id", "")
        file_name = params.get("file_name", "")

        if simulate:
            record = cls._MOCK_DRIVE_STORE.get(file_id)
            if not record and file_name:
                for fid, v in cls._MOCK_DRIVE_STORE.items():
                    if v.get("name") == file_name:
                        file_id, record = fid, v
                        break
            if record:
                del cls._MOCK_DRIVE_STORE[file_id]
                return DriveOperationResult(
                    success=True, action_type="DRIVE_DELETE_FILE",
                    resource_id=file_id, resource_name=file_name, simulated=True,
                )
            return DriveOperationResult(
                success=False, action_type="DRIVE_DELETE_FILE",
                error_message=f"File not found: '{file_name or file_id}'",
                simulated=True,
            )

        assert credentials is not None
        if not file_id:
            file_id = _resolve_file_id_by_name(file_name, credentials)
        headers = {"Authorization": f"Bearer {credentials.access_token}"}
        try:
            resp = httpx.delete(f"{cls.DRIVE_API_BASE}/files/{file_id}", headers=headers, timeout=30)
            resp.raise_for_status()
            return DriveOperationResult(
                success=True, action_type="DRIVE_DELETE_FILE",
                resource_id=file_id, resource_name=file_name, simulated=False,
            )
        except httpx.HTTPStatusError as exc:
            return DriveOperationResult(
                success=False, action_type="DRIVE_DELETE_FILE",
                error_message=f"Delete failed: HTTP {exc.response.status_code}",
                simulated=False,
            )

    @classmethod
    def _search_files(
        cls,
        params: Dict[str, Any],
        credentials: Optional[GoogleOAuthCredentials],
        simulate: bool,
    ) -> DriveOperationResult:
        query = params.get("query", "").strip()
        exact_filename = params.get("exact_filename", "").strip()
        mime_filter = params.get("mime_type_filter", "").strip()
        page_size = int(params.get("page_size", 50))

        owner_email = (params.get("owner_email") or (credentials.user_email if credentials else "manju.papasani@gmail.com")).strip().lower()

        if simulate:
            if exact_filename:
                target = exact_filename.strip().lower()
                results = [
                    v for v in cls._MOCK_DRIVE_STORE.values()
                    if v.get("owner", "manju.papasani@gmail.com").lower() == owner_email
                    and v.get("name", "").strip().lower() == target
                    and (not mime_filter or v.get("mimeType") == mime_filter)
                ]
            else:
                target = query.strip().lower()
                results = [
                    v for v in cls._MOCK_DRIVE_STORE.values()
                    if v.get("owner", "manju.papasani@gmail.com").lower() == owner_email
                    and (not target or target in v.get("name", "").lower() or target in v.get("description", "").lower())
                    and (not mime_filter or v.get("mimeType") == mime_filter)
                ]

            res_id = results[0]["id"] if len(results) == 1 else None
            res_name = results[0]["name"] if len(results) == 1 else None
            res_url = results[0].get("webViewLink") if len(results) == 1 else None
            return DriveOperationResult(
                success=True, action_type="DRIVE_SEARCH_FILES",
                resource_id=res_id,
                resource_name=res_name,
                resource_url=res_url,
                items=results, simulated=True,
            )

        assert credentials is not None
        headers = {"Authorization": f"Bearer {credentials.access_token}"}
        if exact_filename:
            q_parts = [f"name = '{exact_filename}'", "trashed=false"]
        else:
            q_parts = [f"name contains '{query}'", "trashed=false"]
        if mime_filter:
            q_parts.append(f"mimeType='{mime_filter}'")
        q = " and ".join(q_parts)
        for attempt in range(3):
            try:
                resp = httpx.get(
                    f"{cls.DRIVE_API_BASE}/files",
                    headers=headers,
                    params={"q": q, "pageSize": page_size, "fields": "files(id,name,mimeType,size,webViewLink)"},
                    timeout=30,
                )
                resp.raise_for_status()
                data = resp.json()
                files = data.get("files", [])
                res_id = files[0]["id"] if len(files) == 1 else None
                res_name = files[0]["name"] if len(files) == 1 else None
                res_url = files[0].get("webViewLink") if len(files) == 1 else None
                return DriveOperationResult(
                    success=True, action_type="DRIVE_SEARCH_FILES",
                    resource_id=res_id,
                    resource_name=res_name,
                    resource_url=res_url,
                    items=files, raw_response=data, simulated=False,
                )
            except httpx.HTTPStatusError as exc:
                return DriveOperationResult(
                    success=False, action_type="DRIVE_SEARCH_FILES",
                    error_message=f"Search failed: HTTP {exc.response.status_code}",
                    simulated=False,
                )
            except Exception as exc:
                if attempt == 2:
                    return DriveOperationResult(
                        success=False, action_type="DRIVE_SEARCH_FILES",
                        error_message=f"Search failed: {exc}",
                        simulated=False,
                    )
                time.sleep(1.0)

    @classmethod
    def _get_metadata(
        cls,
        params: Dict[str, Any],
        credentials: Optional[GoogleOAuthCredentials],
        simulate: bool,
    ) -> DriveOperationResult:
        file_id = params.get("file_id", "")
        file_name = params.get("file_name", "")

        owner_email = (params.get("owner_email") or (credentials.user_email if credentials else "manju.papasani@gmail.com")).strip().lower()

        if simulate:
            record = cls._MOCK_DRIVE_STORE.get(file_id)
            if not record and file_name:
                record = next(
                    (v for v in cls._MOCK_DRIVE_STORE.values() if v.get("name") == file_name and v.get("owner", "manju.papasani@gmail.com").lower() == owner_email),
                    None,
                )
            if record:
                if record.get("owner", "manju.papasani@gmail.com").lower() != owner_email:
                    return DriveOperationResult(
                        success=False, action_type="DRIVE_GET_METADATA",
                        error_message=f"Access denied: File '{file_id}' does not belong to authorized user.",
                        simulated=True,
                    )
                return DriveOperationResult(
                    success=True, action_type="DRIVE_GET_METADATA",
                    resource_id=record["id"], resource_name=record.get("name"),
                    resource_url=record.get("webViewLink"),
                    raw_response=record, simulated=True,
                )
            return DriveOperationResult(
                success=False, action_type="DRIVE_GET_METADATA",
                error_message=f"File not found: '{file_name or file_id}'",
                simulated=True,
            )

        assert credentials is not None
        if not file_id:
            file_id = _resolve_file_id_by_name(file_name, credentials)
        headers = {"Authorization": f"Bearer {credentials.access_token}"}
        fields = "id,name,mimeType,size,createdTime,modifiedTime,webViewLink,owners,permissions"
        try:
            resp = httpx.get(f"{cls.DRIVE_API_BASE}/files/{file_id}?fields={fields}", headers=headers, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            return DriveOperationResult(
                success=True, action_type="DRIVE_GET_METADATA",
                resource_id=data.get("id"), resource_name=data.get("name"),
                resource_url=data.get("webViewLink"),
                raw_response=data, simulated=False,
            )
        except httpx.HTTPStatusError as exc:
            return DriveOperationResult(
                success=False, action_type="DRIVE_GET_METADATA",
                error_message=f"Metadata fetch failed: HTTP {exc.response.status_code}",
                simulated=False,
            )


# ──────────────────────────────────────────── utility helpers ────────────────

def _infer_mime(file_name: str) -> str:
    """Infers MIME type from file extension."""
    ext = file_name.rsplit(".", 1)[-1].lower() if "." in file_name else ""
    return {
        "pdf":  "application/pdf",
        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "xls":  "application/vnd.ms-excel",
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "doc":  "application/msword",
        "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "csv":  "text/csv",
        "txt":  "text/plain",
        "json": "application/json",
        "png":  "image/png",
        "jpg":  "image/jpeg",
        "jpeg": "image/jpeg",
        "mp4":  "video/mp4",
        "zip":  "application/zip",
    }.get(ext, "application/octet-stream")


def _resolve_file_id_by_name(file_name: str, credentials: GoogleOAuthCredentials) -> str:
    """Queries Drive to resolve a file ID from its name (live only)."""
    if not file_name:
        return ""
    headers = {"Authorization": f"Bearer {credentials.access_token}"}
    try:
        resp = httpx.get(
            "https://www.googleapis.com/drive/v3/files",
            headers=headers,
            params={"q": f"name='{file_name}' and trashed=false", "fields": "files(id,name)", "pageSize": 1},
            timeout=20,
        )
        resp.raise_for_status()
        files = resp.json().get("files", [])
        return files[0]["id"] if files else ""
    except Exception:
        return ""
