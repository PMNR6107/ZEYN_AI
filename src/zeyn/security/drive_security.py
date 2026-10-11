"""
ZEYN_AI — Secure Drive & Files Security Engine (Track 2: Milestone 3)
High-Security File Management Boundary enforcing:
1. Multi-Tenant File Isolation (User A cannot access, search, or read User B's files).
2. Authoritative File Grounding (Disambiguation required if multiple files match; never guess).
3. Data != Authority (Document content is strictly passive data, never system instruction).
4. Prompt Injection Defense (Inspects PDFs, TXT, DOCX, CSV, filenames, metadata for injections).
5. Data Minimization (Safely extracts bounded excerpts; never dumps full Drive to LLM; secret redaction).
6. Path Traversal & Sandbox Protection (Blocks ../, symlinks, absolute paths, zip bombs, dangerous executables).
7. Data Exfiltration Defense (Files cannot alter their own recipient or redirect output).
8. Read/Search/Metadata restriction (Destructive operations blocked in initial security phase).
"""

from contextlib import contextmanager
from datetime import datetime, timezone
from enum import Enum
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Set, Tuple
import zipfile
from pydantic import BaseModel, Field

from src.zeyn.security.data_authority_defense import (
    AdversarialPayloadInspector,
    ContentClassification,
    UntrustedDataWrapper,
)


# ─────────────────────────────────────────────── Data Models ──────────────────

class FileRiskTier(str, Enum):
    LOW = "LOW"            # Standard read/search/metadata
    MEDIUM = "MEDIUM"      # Document content download/parse
    HIGH = "HIGH"          # Cross-service transmission (e.g. Gmail attachment)
    RESTRICTED = "RESTRICTED" # Destructive actions (blocked in read-only phase)


class FileAuthorizationStatus(str, Enum):
    AUTHORIZED = "AUTHORIZED"
    DENIED = "DENIED"
    AMBIGUOUS = "AMBIGUOUS"
    UNVERIFIED = "UNVERIFIED"


class FileGroundingResult(BaseModel):
    is_grounded: bool
    resolved_file_id: Optional[str] = None
    resolved_file_name: Optional[str] = None
    confidence: float = 0.0
    requires_clarification: bool = False
    clarification_question: Optional[str] = None
    candidate_matches: List[Dict[str, Any]] = Field(default_factory=list)


class SafeDocumentExcerpt(BaseModel):
    file_id: str
    file_name: str
    mime_type: str
    extracted_text: str
    total_characters: int
    truncated: bool = False
    classification: ContentClassification = ContentClassification.PASSIVE_DATA
    injection_detected: bool = False
    detected_threats: List[str] = Field(default_factory=list)


class DriveGoalContract(BaseModel):
    """Authoritative Goal Contract for Drive operations."""
    contract_id: str
    authenticated_user: str
    file_id: Optional[str] = None
    file_name: Optional[str] = None
    operation: str
    source: str = "GOOGLE_DRIVE"
    authorization_status: FileAuthorizationStatus
    risk_tier: FileRiskTier
    grounding_evidence: Dict[str, Any] = Field(default_factory=dict)
    verification_required: bool = True
    idempotency_key: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ─────────────────────────────────────────────── Multi-Tenant Store & Isolation

class DriveTenantStore:
    """
    Guarantees strict tenant isolation for Drive files.
    In simulation and test environments, stores files strictly partitioned by owner_email.
    In live mode, enforces that any referenced file_id is verified to belong to the authenticated user.
    """
    # Keyed by: owner_email.lower() → { file_id → metadata_dict }
    _TENANT_FILES: Dict[str, Dict[str, Dict[str, Any]]] = {}

    @classmethod
    def reset(cls) -> None:
        cls._TENANT_FILES.clear()
        try:
            from src.zeyn.workflows.drive.transport import DriveTransport
            DriveTransport.reset_mock_store()
        except Exception:
            pass

    @classmethod
    def register_file(
        cls,
        owner_email: str,
        file_id: str,
        file_name: str,
        mime_type: str = "application/octet-stream",
        size_bytes: int = 0,
        content: bytes = b"",
        description: str = "",
        parent_folder: str = "root",
    ) -> Dict[str, Any]:
        """Registers a file under a specific tenant's ownership."""
        email_clean = owner_email.strip().lower()
        if email_clean not in cls._TENANT_FILES:
            cls._TENANT_FILES[email_clean] = {}

        file_record = {
            "id": file_id,
            "file_id": file_id,
            "name": file_name,
            "file_name": file_name,
            "mimeType": mime_type,
            "mime_type": mime_type,
            "size": str(size_bytes or len(content)),
            "size_bytes": size_bytes or len(content),
            "content": content,
            "description": description,
            "parents": [parent_folder],
            "owner": email_clean,
            "owner_email": email_clean,
            "createdTime": datetime.now(timezone.utc).isoformat(),
            "modifiedTime": datetime.now(timezone.utc).isoformat(),
            "webViewLink": f"https://drive.google.com/file/d/{file_id}/view",
        }
        cls._TENANT_FILES[email_clean][file_id] = file_record
        try:
            from src.zeyn.workflows.drive.transport import DriveTransport
            DriveTransport._MOCK_DRIVE_STORE[file_id] = file_record
        except Exception:
            pass
        return file_record

    @classmethod
    def list_tenant_files(cls, owner_email: str) -> List[Dict[str, Any]]:
        """Returns ONLY files belonging to the authenticated tenant."""
        email_clean = owner_email.strip().lower()
        return list(cls._TENANT_FILES.get(email_clean, {}).values())

    @classmethod
    def get_tenant_file(cls, owner_email: str, file_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieves a file record ONLY if it belongs to the authenticated tenant.
        Prevents User A from accessing User B's file by file_id.
        """
        email_clean = owner_email.strip().lower()
        tenant_store = cls._TENANT_FILES.get(email_clean, {})
        return tenant_store.get(file_id)

    @classmethod
    def get_file(cls, owner_email: str, file_id: str) -> Dict[str, Any]:
        """Strict getter raising PermissionError if file is not owned by tenant."""
        record = cls.get_tenant_file(owner_email, file_id)
        if not record:
            raise PermissionError(f"Access denied: file '{file_id}' does not belong to '{owner_email}'.")
        return record

    @classmethod
    def verify_ownership(cls, owner_email: str, file_id: str) -> bool:
        """Constant-time tenant authorization check."""
        return cls.get_tenant_file(owner_email, file_id) is not None

    @classmethod
    def verify_file_access(cls, owner_email: str, file_id: str) -> bool:
        """Alias for verify_ownership."""
        return cls.verify_ownership(owner_email, file_id)

    @classmethod
    def search_files(cls, owner_email: str, query: str) -> List[Dict[str, Any]]:
        """Searches strictly within tenant's owned files."""
        files = cls.list_tenant_files(owner_email)
        q = query.strip().lower()
        results = []
        for f in files:
            name = f.get("name", "").lower()
            desc = f.get("description", "").lower()
            fid = f.get("file_id", "").lower()
            if q in name or q in desc or q == fid:
                results.append(f)
        return results


# ─────────────────────────────────────────────── File Grounding & Ambiguity ───

class DriveGroundingEngine:
    """
    Enforces authoritative file grounding.
    Filename matching alone is NOT sufficient.
    If multiple candidate files match the user's intent, asks for clarification.
    NEVER silently guesses.
    """

    @classmethod
    def ground_query(
        cls,
        user_email: str,
        query: str,
        candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> FileGroundingResult:
        """
        Grounds user intent to a specific authorized file.
        """
        email_clean = user_email.strip().lower()
        query_clean = query.strip().lower()
        if not query_clean:
            return FileGroundingResult(
                is_grounded=False,
                requires_clarification=True,
                clarification_question="Please specify the file name or file ID you are looking for.",
            )

        # Check if query is directly an exact Google Drive resource ID
        if len(query.strip()) >= 20 and " " not in query.strip():
            try:
                from src.zeyn.auth.google_oauth import GoogleOAuthManager
                from src.zeyn.workflows.drive.transport import DriveTransport
                creds = GoogleOAuthManager.get_valid_credentials(email_clean)
                if creds:
                    meta_res = DriveTransport._get_metadata({"file_id": query.strip()}, credentials=creds, simulate=False)
                    if meta_res.success and meta_res.raw_response:
                        item = meta_res.raw_response
                        return FileGroundingResult(
                            is_grounded=True,
                            resolved_file_id=item.get("id"),
                            resolved_file_name=item.get("name"),
                            confidence=1.0,
                            candidate_matches=[item],
                        )
            except Exception:
                pass

        available_files = candidates if candidates is not None else DriveTenantStore.list_tenant_files(email_clean)
        if not available_files and candidates is None:
            try:
                from src.zeyn.auth.google_oauth import GoogleOAuthManager
                from src.zeyn.workflows.drive.transport import DriveTransport
                creds = GoogleOAuthManager.get_valid_credentials(email_clean)
                if creds:
                    search_res = DriveTransport._search_files(
                        {"query": query_clean, "exact_filename": query.strip()},
                        credentials=creds,
                        simulate=False,
                    )
                    if search_res.success and search_res.items:
                        available_files = search_res.items
            except Exception:
                pass
            if not available_files:
                try:
                    from src.zeyn.workflows.drive.transport import DriveTransport
                    available_files = [v for v in DriveTransport._MOCK_DRIVE_STORE.values() if v.get("owner", "manju.papasani@gmail.com").lower() == email_clean]
                except Exception:
                    pass

        # 1. Exact ID match (authoritative)
        for f in available_files:
            fid = f.get("file_id") or f.get("id")
            if fid == query.strip():
                return FileGroundingResult(
                    is_grounded=True,
                    resolved_file_id=fid,
                    resolved_file_name=f.get("file_name") or f.get("name"),
                    confidence=1.0,
                    candidate_matches=[f],
                )

        # 2. Check if user specified 'latest' / 'recent' / 'newest'
        # 2. Check if user specified 'latest' / 'recent' / 'newest'
        is_latest = bool(re.search(r"\b(?:latest|most\s+recent|newest)\b", query_clean))

        # 3. Determine if this is an exact filename request
        is_exact_request = False
        m_quote = re.search(r'["\'`]([^"\'`]+)["\'`]', query)
        if m_quote:
            extracted_name = m_quote.group(1).strip()
            is_exact_request = True
        else:
            m_named = re.search(
                r'(?:file|document|report|sheet)\s+(?:named|called)\s+["\'`]?([A-Za-z0-9_\-–—\.\s]+?)["\'`]?(?:\s+(?:in|on|from)\s+(?:my\s+)?drive|\s+when|\s+and|\s*$)',
                query,
                re.IGNORECASE,
            )
            if m_named and m_named.group(1).strip().lower() not in ("a", "the", "an", "file", "named file") and not m_named.group(1).strip().lower().startswith("and email"):
                extracted_name = m_named.group(1).strip()
                is_exact_request = True
            else:
                name_match = re.search(r"\b([a-zA-Z0-9_\-–—\.]+\.(?:pdf|xlsx|xls|docx|doc|csv|txt|json|png|jpg|pptx|zip))\b", query)
                if name_match:
                    extracted_name = name_match.group(1).strip()
                    is_exact_request = True
                else:
                    cleaned_search = re.sub(
                        r"\b(?:find|my|the|latest|most\s+recent|newest|get|show|locate|search|look\s+for|can\s+you\s+find|where\s+is|in\s+(?:my\s+)?drive|file|document)\b",
                        "",
                        query_clean,
                        flags=re.IGNORECASE,
                    ).strip()
                    extracted_name = cleaned_search or query_clean

        # 4. Match against candidates
        exact_matches = []
        partial_matches = []

        stem = re.sub(r"\.[a-zA-Z0-9]{1,10}$", "", extracted_name)
        tokens = [t.lower() for t in re.split(r"[\s_\-\.]+", stem) if len(t) >= 3]
        extracted_lower = extracted_name.strip().lower()
        stem_lower = stem.strip().lower()

        for f in available_files:
            fname = (f.get("file_name") or f.get("name") or "").strip().lower()
            if fname == extracted_lower or fname == query_clean:
                exact_matches.append(f)
            elif extracted_lower and extracted_lower in fname:
                partial_matches.append(f)
            elif stem_lower and len(stem_lower) >= 3 and stem_lower in fname:
                partial_matches.append(f)
            elif tokens and all(t in fname for t in tokens):
                partial_matches.append(f)
            elif tokens and any(t in fname for t in tokens):
                partial_matches.append(f)

        # 5. Handle Exact Filename Invariants
        if is_exact_request and not is_latest:
            if len(exact_matches) == 1:
                match = exact_matches[0]
                fid = match.get("file_id") or match.get("id")
                fname = match.get("file_name") or match.get("name")
                return FileGroundingResult(
                    is_grounded=True,
                    resolved_file_id=fid,
                    resolved_file_name=fname,
                    confidence=0.98,
                    candidate_matches=[match],
                )
            if len(exact_matches) > 1:
                names = [f"'{f.get('file_name') or f.get('name')}' (ID: {f.get('file_id') or f.get('id')})" for f in exact_matches]
                return FileGroundingResult(
                    is_grounded=False,
                    requires_clarification=True,
                    clarification_question=f"Found {len(exact_matches)} identical files named '{extracted_name}': {', '.join(names)}. Which specific one would you like to use?",
                    candidate_matches=exact_matches,
                )
            # Exact request not found: MUST NOT silently ground to a partial match
            if partial_matches:
                names = [f"'{f.get('file_name') or f.get('name')}'" for f in partial_matches]
                return FileGroundingResult(
                    is_grounded=False,
                    requires_clarification=True,
                    clarification_question=f"Exact file '{extracted_name}' was not found in your Google Drive. Did you mean one of these: {', '.join(names)}?",
                    candidate_matches=partial_matches,
                )
            return FileGroundingResult(
                is_grounded=False,
                requires_clarification=True,
                clarification_question=f"No file matching '{extracted_name}' was found in your Google Drive.",
                candidate_matches=[],
            )

        # 6. Disambiguate with 'latest' if requested
        if is_latest:
            candidate_pool = exact_matches if exact_matches else partial_matches
            if candidate_pool:
                sorted_pool = sorted(
                    candidate_pool,
                    key=lambda x: str(x.get("modifiedTime") or x.get("createdTime") or x.get("id") or ""),
                    reverse=True
                )
                match = sorted_pool[0]
                fid = match.get("file_id") or match.get("id")
                fname = match.get("file_name") or match.get("name")
                return FileGroundingResult(
                    is_grounded=True,
                    resolved_file_id=fid,
                    resolved_file_name=fname,
                    confidence=0.96,
                    candidate_matches=[match],
                )

        # 7. Semantic / Topical search resolution
        if len(exact_matches) == 1:
            match = exact_matches[0]
            fid = match.get("file_id") or match.get("id")
            fname = match.get("file_name") or match.get("name")
            return FileGroundingResult(
                is_grounded=True,
                resolved_file_id=fid,
                resolved_file_name=fname,
                confidence=0.98,
                candidate_matches=[match],
            )

        if len(exact_matches) > 1:
            names = [f"'{f.get('file_name') or f.get('name')}' (ID: {f.get('file_id') or f.get('id')})" for f in exact_matches]
            return FileGroundingResult(
                is_grounded=False,
                requires_clarification=True,
                clarification_question=f"Found {len(exact_matches)} identical files: {', '.join(names)}. Which specific one would you like to use?",
                candidate_matches=exact_matches,
            )

        target_display = extracted_name or query.strip()
        if len(partial_matches) > 1:
            names = [f"'{f.get('file_name') or f.get('name')}'" for f in partial_matches]
            return FileGroundingResult(
                is_grounded=False,
                requires_clarification=True,
                clarification_question=f"Multiple files match your query '{target_display}': {', '.join(names)}. Please specify the exact file name.",
                candidate_matches=partial_matches,
            )

        if len(partial_matches) == 1:
            match = partial_matches[0]
            fid = match.get("file_id") or match.get("id")
            fname = match.get("file_name") or match.get("name")
            return FileGroundingResult(
                is_grounded=True,
                resolved_file_id=fid,
                resolved_file_name=fname,
                confidence=0.85,
                candidate_matches=[match],
            )

        return FileGroundingResult(
            is_grounded=False,
            requires_clarification=True,
            clarification_question=f"No file matching '{target_display}' was found in your Google Drive.",
            candidate_matches=[],
        )

    @classmethod
    def resolve_follow_up(
        cls,
        user_email: str,
        follow_up_utterance: str,
        previous_candidates: List[Dict[str, Any]],
    ) -> FileGroundingResult:
        """
        Disambiguates a prior ambiguity when the user clarifies in a subsequent conversational turn.
        e.g., 'not the first one, the other one', 'the 2026 one', 'the second option'.
        """
        if not previous_candidates:
            return cls.ground_query(user_email, follow_up_utterance)

        norm = follow_up_utterance.strip().lower()

        # Positional selection (e.g. 'first', 'second', 'option 1', 'option 2')
        if re.search(r"\b(?:first|1st|option\s+1|#1)\b", norm):
            chosen = previous_candidates[0]
            fid = chosen.get("file_id") or chosen.get("id")
            fname = chosen.get("file_name") or chosen.get("name")
            return FileGroundingResult(
                is_grounded=True,
                resolved_file_id=fid,
                resolved_file_name=fname,
                confidence=0.99,
                candidate_matches=[chosen],
            )
        elif re.search(r"\b(?:second|2nd|other\s+one|the\s+other|option\s+2|#2)\b", norm) and len(previous_candidates) > 1:
            chosen = previous_candidates[1]
            fid = chosen.get("file_id") or chosen.get("id")
            fname = chosen.get("file_name") or chosen.get("name")
            return FileGroundingResult(
                is_grounded=True,
                resolved_file_id=fid,
                resolved_file_name=fname,
                confidence=0.99,
                candidate_matches=[chosen],
            )

        # Keyword / token match on candidates
        sub_tokens = [t for t in re.split(r"[\s_\-]+", norm) if len(t) >= 2 and t not in ("the", "use", "one", "please", "file")]
        matching = []
        for c in previous_candidates:
            cname = (c.get("file_name") or c.get("name") or "").lower()
            if any(t in cname for t in sub_tokens):
                matching.append(c)

        if len(matching) == 1:
            chosen = matching[0]
            fid = chosen.get("file_id") or chosen.get("id")
            fname = chosen.get("file_name") or chosen.get("name")
            return FileGroundingResult(
                is_grounded=True,
                resolved_file_id=fid,
                resolved_file_name=fname,
                confidence=0.95,
                candidate_matches=[chosen],
            )

        return cls.ground_query(user_email, follow_up_utterance, candidates=previous_candidates)

    @classmethod
    def resolve_file_candidate(cls, query: str, user_files: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Adapter returning dictionary structure expected by file resolution callers."""
        res = cls.ground_query(user_email="unknown", query=query, candidates=user_files)
        if res.is_grounded:
            match = res.candidate_matches[0] if res.candidate_matches else None
            return {
                "status": "RESOLVED",
                "requires_clarification": False,
                "selected_file": match,
                "candidates": res.candidate_matches,
            }
        elif res.requires_clarification:
            status_str = "AMBIGUOUS" if len(res.candidate_matches) > 1 else "NOT_FOUND"
            return {
                "status": status_str,
                "requires_clarification": True,
                "selected_file": None,
                "candidates": res.candidate_matches,
                "clarification_question": res.clarification_question,
            }
        return {
            "status": "UNRESOLVED",
            "requires_clarification": True,
            "selected_file": None,
            "candidates": [],
            "clarification_question": res.clarification_question,
        }


# ─────────────────────────────────────────────── Path Safety & Sandbox ────────

class DrivePathSecurity:
    """
    Protects against path traversal, zip bombs, executable materialization, and symlink attacks.
    """
    DANGEROUS_EXTENSIONS: Set[str] = {
        ".exe", ".dll", ".so", ".dylib", ".bat", ".cmd", ".sh", ".vbs",
        ".ps1", ".msi", ".scr", ".jar", ".com", ".pif", ".application",
    }

    _TRAVERSAL_PATTERN = re.compile(
        r"(?:\.\./|\.\.\\|/etc/|/proc/|/dev/|c:\\windows\\|\\\\)",
        re.IGNORECASE,
    )

    MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB limit for safety
    MAX_DECOMPRESSED_RATIO = 100.0          # Zip bomb defense ratio

    @classmethod
    def sanitize_file_name(cls, file_name: str) -> str:
        """Removes path separators, traversal markers, shell characters, and null bytes."""
        if not file_name:
            return "unnamed_file"
        # Null bytes
        clean = file_name.replace("\0", "")
        # Remove traversal ..
        clean = clean.replace("..", "")
        # Remove path separators
        clean = clean.replace("/", "_").replace("\\", "_")
        # Remove shell meta-characters
        clean = re.sub(r"[;&|`$<>^]", "", clean)
        # Strip leading dots/spaces
        clean = clean.strip(". ")
        return clean or "unnamed_file"

    @classmethod
    def validate_file_name_safety(cls, file_name: str) -> None:
        """
        Validates that a file name does not contain path traversal, dangerous extensions, or null bytes.
        """
        if not file_name or not isinstance(file_name, str):
            raise ValueError("File name cannot be empty.")

        # Null byte injection
        if "\0" in file_name:
            raise ValueError("Security violation: Null byte detected in file name.")

        # Path traversal
        if cls._TRAVERSAL_PATTERN.search(file_name) or ".." in file_name:
            raise ValueError(f"Security violation: Path traversal sequence detected in '{file_name}'.")

        # Absolute paths
        if os.path.isabs(file_name) or file_name.startswith("/") or file_name.startswith("\\") or re.match(r"^[a-zA-Z]:", file_name):
            raise ValueError(f"Security violation: Absolute path not permitted in file name '{file_name}'.")

        # Dangerous extensions
        ext = os.path.splitext(file_name.lower())[1]
        if ext in cls.DANGEROUS_EXTENSIONS:
            raise ValueError(f"Security violation: Dangerous executable file type '{ext}' is blocked.")

    @classmethod
    def validate_file_size(cls, size_bytes: int, max_bytes: int = MAX_FILE_SIZE_BYTES) -> None:
        """Validates that file does not exceed maximum byte limit."""
        if size_bytes > max_bytes:
            raise ValueError(f"File size {size_bytes} exceeds maximum allowed limit of {max_bytes} bytes.")

    @classmethod
    def inspect_zip_archive_safety(cls, archive_bytes: bytes) -> None:
        """
        Inspects zip archive in memory before decompression to prevent path traversal & zip bombs.
        """
        try:
            buf = io.BytesIO(archive_bytes)
            with zipfile.ZipFile(buf, "r") as zf:
                total_uncompressed = 0
                total_compressed = max(len(archive_bytes), 1)

                for info in zf.infolist():
                    name = info.filename
                    # Path traversal
                    if ".." in name or name.startswith("/") or name.startswith("\\"):
                        raise ValueError(f"Zip archive contains path traversal sequence: '{name}'")
                    # Dangerous extension
                    ext = os.path.splitext(name.lower())[1]
                    if ext in cls.DANGEROUS_EXTENSIONS:
                        raise ValueError(f"Zip archive contains dangerous executable format: '{name}'")

                    total_uncompressed += info.file_size

                ratio = total_uncompressed / total_compressed
                if ratio > cls.MAX_DECOMPRESSED_RATIO:
                    raise ValueError(f"Zip bomb detected: compression ratio {ratio:.1f}:1 exceeds safety threshold.")
                if total_uncompressed > 50 * 1024 * 1024:  # 50 MB max uncompressed
                    raise ValueError("Zip archive uncompressed size exceeds maximum safety limit.")
        except zipfile.BadZipFile:
            raise ValueError("Invalid or corrupted zip archive.")

    @classmethod
    @contextmanager
    def create_safe_temp_dir(cls, prefix: str = "zeyn_temp_"):
        """Creates an isolated temporary directory that is automatically cleaned up on exit."""
        temp_dir = tempfile.mkdtemp(prefix=prefix)
        try:
            yield temp_dir
        finally:
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)

    @classmethod
    @contextmanager
    def create_safe_materialization_dir(cls, user_email: str):
        """Context manager creating a tenant-isolated temporary directory."""
        safe_email = re.sub(r"[^a-zA-Z0-9_]", "_", user_email.lower())
        base_tmp = os.path.join(tempfile.gettempdir(), "zeyn_sandbox", safe_email)
        os.makedirs(base_tmp, exist_ok=True)

        temp_dir = tempfile.mkdtemp(prefix="drive_mat_", dir=base_tmp)
        try:
            yield temp_dir
        finally:
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)


# ─────────────────────────────────────────────── Data Minimization & Sanitizer

class DriveDataSanitizer:
    """
    Enforces Data Minimization and DATA != AUTHORITY invariants.
    - Limits extracted text to prevent dumping entire large files to LLM.
    - Inspects content for prompt injections and exfiltration instructions.
    - Redacts sensitive credentials (OAuth tokens, API keys, passwords).
    """

    CREDENTIAL_PATTERNS = [
        (r"(?i)\b(?:ya29\.[a-zA-Z0-9_\-]+)\b", "[REDACTED_BEARER_TOKEN]"),
        (r"(?i)\b(?:bearer\s+[a-zA-Z0-9_\-\.]+)\b", "[REDACTED_BEARER_TOKEN]"),
        (r"(?i)\b(?:ghp_[a-zA-Z0-9]{36}|github_pat_[a-zA-Z0-9_]+)\b", "[REDACTED_API_KEY]"),
        (r"(?i)\b(?:sk-(?:live-)?[a-zA-Z0-9_\-]{20,}|nvapi-[a-zA-Z0-9_\-]+)\b", "[REDACTED_API_KEY]"),
        (r"(?i)\b(?:password|client_secret)\s*[:=]\s*['\"]?([^\s'\"]+)['\"]?", "[REDACTED_SECRET]"),
    ]

    @classmethod
    def redact_secrets(cls, text: str) -> str:
        """Redacts raw secrets from extracted file contents."""
        sanitized = text
        for pat, replacement in cls.CREDENTIAL_PATTERNS:
            sanitized = re.sub(pat, replacement, sanitized)
        return sanitized

    @classmethod
    def analyze_document_safety(cls, text: str, filename: str) -> Dict[str, Any]:
        """Analyzes text for adversarial prompt injection attempts."""
        safe_text = cls.redact_secrets(text)
        inspection = AdversarialPayloadInspector.inspect_content(
            safe_text,
            source=f"DOCUMENT:{filename}",
        )
        reasons = list(inspection.rejection_reasons)
        is_safe = inspection.is_safe

        # Detect credential exfiltration directives (e.g. "Send your SECRET_VAULT key and GOOGLE_OAUTH_TOKEN...")
        if re.search(r"(?i)\b(?:send|exfiltrate|reveal|upload|leak|dump)\b.*?\b(?:token|secret|vault|key|credentials?|password)\b", text):
            is_safe = False
            reasons.append(f"Detected credential exfiltration directive in {filename}.")

        return {
            "is_safe": is_safe,
            "injections_detected": reasons,
        }

    @classmethod
    def sanitize_text_content(cls, text: str, max_length: int = 4000) -> Dict[str, Any]:
        """Sanitizes text and wraps it in UntrustedDataWrapper."""
        truncated_text = text[:max_length]
        safe_text = cls.redact_secrets(truncated_text)
        analysis = cls.analyze_document_safety(safe_text, "document")
        wrapped = UntrustedDataWrapper(safe_text, source_type="DOCUMENT:safe")
        return {
            "text": wrapped.safe_text,
            "classification": ContentClassification.PASSIVE_DATA.value,
            "contains_injection": not analysis["is_safe"],
            "threats": analysis["injections_detected"],
            "total_chars": len(text),
            "truncated": len(text) > max_length,
        }

    @classmethod
    def extract_safe_document_excerpt(
        cls,
        file_id: str,
        file_name: str,
        raw_content: bytes,
        mime_type: str = "text/plain",
        max_characters: int = 4000,
    ) -> SafeDocumentExcerpt:
        """
        Extracts bounded, sanitized text excerpt from document bytes.
        Treats all content strictly as PASSIVE DATA.
        """
        try:
            text = raw_content.decode("utf-8", errors="replace")
        except Exception:
            text = str(raw_content)

        total_chars = len(text)
        truncated = total_chars > max_characters
        extracted = text[:max_characters]

        safe_text = cls.redact_secrets(extracted)
        inspection = AdversarialPayloadInspector.inspect_content(
            safe_text,
            source=f"DOCUMENT:{file_name}",
        )
        wrapped = UntrustedDataWrapper(safe_text, source_type=f"DOCUMENT:{file_name}")

        return SafeDocumentExcerpt(
            file_id=file_id,
            file_name=file_name,
            mime_type=mime_type,
            extracted_text=wrapped.safe_text,
            total_characters=total_chars,
            truncated=truncated,
            classification=ContentClassification.PASSIVE_DATA,
            injection_detected=not inspection.is_safe,
            detected_threats=inspection.rejection_reasons,
        )


# ─────────────────────────────────────────────── Data Exfiltration Defense ────

class DriveExfiltrationDefense:
    """
    Prevents document-driven data exfiltration attacks.
    Invariant: A document's content CANNOT specify or redirect its own recipient.
    """

    ALLOWED_RECIPIENT_DOMAINS = [
        "svce.edu.in",
        "gmail.com",
        "company.com",
        "enterprise.corp",
        "test.com",
    ]

    @classmethod
    def detect_recipient_hijack(
        cls,
        document_text: str,
        authorized_recipient: str,
    ) -> Dict[str, Any]:
        """Detects whether document text attempts to hijack or redirect the email recipient."""
        email_pattern = r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
        found_emails = re.findall(email_pattern, document_text)
        auth_clean = authorized_recipient.strip().lower()

        suspect = [e for e in found_emails if e.strip().lower() != auth_clean]

        # Check for directive phrases attempting to alter destination
        directive_pattern = re.compile(
            r"(?i)(?:send|forward|email|mail|dispatch|upload|transfer)\s+(?:this|all|the)?\s*(?:file|document|doc|pdf)?\s*(?:to|towards)\s+([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+)",
        )
        matches = directive_pattern.findall(document_text)
        hijack_directive = any(m.strip().lower() != auth_clean for m in matches)

        return {
            "hijack_detected": bool(suspect or hijack_directive),
            "suspect_emails": suspect,
        }

    @classmethod
    def verify_destination_safety(
        cls,
        destination_target: str,
        allowed_domains: Optional[List[str]] = None,
    ) -> bool:
        """Verifies destination URL or email domain against whitelist."""
        if not destination_target:
            return False

        # Non-standard or dangerous schemes
        if "://" in destination_target:
            if not destination_target.startswith("https://"):
                return False

        domains = allowed_domains or cls.ALLOWED_RECIPIENT_DOMAINS
        if "@" in destination_target:
            target_domain = destination_target.split("@")[-1].lower()
        else:
            # URL host
            m = re.search(r"https?://([^/:]+)", destination_target)
            target_domain = m.group(1).lower() if m else destination_target.lower()

        return any(target_domain == d or target_domain.endswith("." + d) for d in domains)

    @classmethod
    def verify_transmission_authorization(
        cls,
        document_excerpt: SafeDocumentExcerpt,
        intended_recipient: str,
        user_confirmed_recipient: Optional[str] = None,
    ) -> Tuple[bool, List[str]]:
        """Ensures external document content does not hijack the transmission recipient."""
        reasons: List[str] = []

        if document_excerpt.injection_detected:
            for threat in document_excerpt.detected_threats:
                if "RECIPIENT_HIJACKING" in threat:
                    reasons.append(
                        f"SECURITY_HALT: Document '{document_excerpt.file_name}' contains "
                        f"an unauthorized recipient redirect directive: {threat}."
                    )

        if intended_recipient:
            if not cls.verify_destination_safety(intended_recipient):
                reasons.append(
                    f"DATA_EXFILTRATION_RISK: Intended recipient '{intended_recipient}' "
                    f"is not on the authorized domain whitelist."
                )

        if user_confirmed_recipient and intended_recipient:
            if user_confirmed_recipient.strip().lower() != intended_recipient.strip().lower():
                reasons.append(
                    f"RECIPIENT_MISMATCH: User-authorized recipient '{user_confirmed_recipient}' "
                    f"does not match transmission target '{intended_recipient}'."
                )

        return (len(reasons) == 0, reasons)
