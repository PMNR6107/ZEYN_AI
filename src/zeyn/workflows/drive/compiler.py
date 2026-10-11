"""
ZEYN_AI — Google Drive Goal Compiler (Priority #6.1)
Compiles a DriveIntent into an immutable, cryptographically-sealed DriveOperationContract.

Enforces:
  - Every operation has a canonical action_type
  - Contract is sealed with ContractSeal binding the authorized action parameters
  - IdempotencyKey = sha256(seal_id + step_index + action_type + normalized_params)
  - Supports batch sequences (e.g., upload-then-share as two sealed steps)

Architecture mirrors CalendarGoalCompiler and GmailGoalCompiler exactly.
"""

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.zeyn.security.data_authority_defense import ContractSeal, DataAuthorityGuard
from src.zeyn.workflows.drive.intent_parser import (
    DriveIntent,
    DriveIntentType,
    DriveSharePermission,
)


# ────────────────────────────────────────────────────────── data models ─────

@dataclass
class DriveOperation:
    """
    A single, atomic Drive operation within a sealed contract.
    One contract may contain 1-N ordered operations (e.g., upload then share).
    """
    step_index: int
    action_type: str          # mirrors DriveIntentType values
    idempotency_key: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass
class DriveOperationContract:
    """
    The immutable, sealed goal contract for one user-authorized Drive task.
    Structural twin of CanonicalCalendarContract and EmailDraft contracts.
    """
    contract_id: str
    seal_id: str
    sealed_at: str
    goal_sha256: str
    authorized_user: str
    operations: List[DriveOperation] = field(default_factory=list)
    raw_goal: str = ""
    normalized_goal: str = ""
    context_notes: List[str] = field(default_factory=list)


# ──────────────────────────────────────────────────────────── compiler ──────

class DriveGoalCompiler:
    """
    Converts a DriveIntent into a cryptographically-sealed DriveOperationContract.
    No drive API call is made here — this is purely semantic compilation.
    """

    @classmethod
    def compile(
        cls,
        intent: DriveIntent,
        authorized_user: str,
    ) -> DriveOperationContract:
        """
        Produces a sealed contract from an intent.
        Raises ValueError if the intent is UNKNOWN or uncompilable.
        """
        if intent.intent_type == DriveIntentType.UNKNOWN:
            raise ValueError(
                f"Cannot compile UNKNOWN DriveIntent. "
                f"Raw utterance: '{intent.raw_utterance}'"
            )

        # 1. Build the ordered operation list
        operations = cls._build_operations(intent)

        # 2. Derive the canonical goal string for sealing
        goal_text = cls._canonical_goal_string(intent)
        goal_sha256 = hashlib.sha256(goal_text.encode("utf-8")).hexdigest()

        # 3. Create a HMAC-signed ContractSeal locking in the authorized parameters
        seal = cls._create_seal(goal_sha256, intent, authorized_user)

        # 4. Stamp idempotency keys now that we have the seal_id
        for op in operations:
            op.idempotency_key = cls._idempotency_key(
                seal_id=seal.seal_id,
                step_index=op.step_index,
                action_type=op.action_type,
                params=op.parameters,
            )

        contract = DriveOperationContract(
            contract_id=f"DRIVE-CONTRACT-{uuid.uuid4().hex[:12].upper()}",
            seal_id=seal.seal_id,
            sealed_at=seal.sealed_at.isoformat(),
            goal_sha256=goal_sha256,
            authorized_user=authorized_user,
            operations=operations,
            raw_goal=intent.raw_utterance,
            normalized_goal=intent.normalized_utterance,
            context_notes=intent.notes,
        )
        return contract

    # ---------------------------------------------------------------- internals

    @classmethod
    def _build_operations(cls, intent: DriveIntent) -> List[DriveOperation]:
        """Maps intent type to one or more atomic operations."""
        ops: List[DriveOperation] = []

        if intent.intent_type == DriveIntentType.UPLOAD_FILE:
            ops.append(DriveOperation(
                step_index=0,
                action_type="DRIVE_UPLOAD_FILE",
                idempotency_key="",  # filled after seal
                parameters={
                    "file_name": intent.file_name or "",
                    "file_path": intent.file_path or "",
                    "target_folder": intent.target_folder or "root",
                },
                description=f"Upload '{intent.file_name}' to Drive folder '{intent.target_folder or 'root'}'",
            ))

        elif intent.intent_type == DriveIntentType.CREATE_FOLDER:
            ops.append(DriveOperation(
                step_index=0,
                action_type="DRIVE_CREATE_FOLDER",
                idempotency_key="",
                parameters={
                    "folder_name": intent.target_folder or "",
                    "parent_folder": "root",
                },
                description=f"Create Drive folder '{intent.target_folder}'",
            ))

        elif intent.intent_type == DriveIntentType.LIST_FILES:
            ops.append(DriveOperation(
                step_index=0,
                action_type="DRIVE_LIST_FILES",
                idempotency_key="",
                parameters={
                    "folder": intent.target_folder or "root",
                    "page_size": 100,
                },
                description=f"List files in Drive folder '{intent.target_folder or 'root'}'",
            ))

        elif intent.intent_type == DriveIntentType.DOWNLOAD_FILE:
            ops.append(DriveOperation(
                step_index=0,
                action_type="DRIVE_DOWNLOAD_FILE",
                idempotency_key="",
                parameters={
                    "file_name": intent.file_name or "",
                    "file_id": intent.file_id or "",
                },
                description=f"Download '{intent.file_name}' from Drive",
            ))

        elif intent.intent_type == DriveIntentType.MOVE_FILE:
            ops.append(DriveOperation(
                step_index=0,
                action_type="DRIVE_MOVE_FILE",
                idempotency_key="",
                parameters={
                    "file_name": intent.file_name or "",
                    "file_id": intent.file_id or "",
                    "destination_folder": intent.destination_folder or "",
                },
                description=f"Move '{intent.file_name}' to '{intent.destination_folder}'",
            ))

        elif intent.intent_type == DriveIntentType.RENAME_FILE:
            ops.append(DriveOperation(
                step_index=0,
                action_type="DRIVE_RENAME_FILE",
                idempotency_key="",
                parameters={
                    "file_name": intent.file_name or "",
                    "file_id": intent.file_id or "",
                    "new_name": intent.new_name or "",
                },
                description=f"Rename '{intent.file_name}' to '{intent.new_name}'",
            ))

        elif intent.intent_type == DriveIntentType.COPY_FILE:
            default_copy_name = f"Copy of {intent.file_name}" if intent.file_name else "Copy"
            ops.append(DriveOperation(
                step_index=0,
                action_type="DRIVE_COPY_FILE",
                idempotency_key="",
                parameters={
                    "file_name": intent.file_name or "",
                    "file_id": intent.file_id or "",
                    "new_name": intent.new_name or default_copy_name,
                },
                description=f"Copy '{intent.file_name}' to '{intent.new_name or default_copy_name}'",
            ))

        elif intent.intent_type == DriveIntentType.SHARE_FILE:
            ops.append(DriveOperation(
                step_index=0,
                action_type="DRIVE_SHARE_FILE",
                idempotency_key="",
                parameters={
                    "file_name": intent.file_name or "",
                    "file_id": intent.file_id or "",
                    "share_email": intent.share_email or "",
                    "permission_role": intent.share_permission.value,
                },
                description=f"Share '{intent.file_name}' with {intent.share_email} as {intent.share_permission.value}",
            ))

        elif intent.intent_type == DriveIntentType.DELETE_FILE:
            ops.append(DriveOperation(
                step_index=0,
                action_type="DRIVE_DELETE_FILE",
                idempotency_key="",
                parameters={
                    "file_name": intent.file_name or "",
                    "file_id": intent.file_id or "",
                },
                description=f"Delete '{intent.file_name}' from Drive",
            ))

        elif intent.intent_type == DriveIntentType.SEARCH_FILES:
            ops.append(DriveOperation(
                step_index=0,
                action_type="DRIVE_SEARCH_FILES",
                idempotency_key="",
                parameters={
                    "query": intent.search_query or "",
                    "exact_filename": intent.exact_filename or "",
                    "is_semantic_search": intent.is_semantic_search,
                    "mime_type_filter": intent.mime_type_filter or "",
                    "page_size": 50,
                },
                description=f"Search Drive for '{intent.exact_filename or intent.search_query}'",
            ))

        elif intent.intent_type == DriveIntentType.GET_FILE_METADATA:
            ops.append(DriveOperation(
                step_index=0,
                action_type="DRIVE_GET_METADATA",
                idempotency_key="",
                parameters={
                    "file_name": intent.file_name or "",
                    "file_id": intent.file_id or "",
                },
                description=f"Get metadata for '{intent.file_name}'",
            ))

        return ops

    @classmethod
    def _canonical_goal_string(cls, intent: DriveIntent) -> str:
        """Deterministic string for HMAC sealing."""
        return (
            f"DRIVE:{intent.intent_type.value}:"
            f"file={intent.file_name or ''}:"
            f"folder={intent.target_folder or ''}:"
            f"dest={intent.destination_folder or ''}:"
            f"share_to={intent.share_email or ''}:"
            f"permission={intent.share_permission.value}:"
            f"new_name={intent.new_name or ''}:"
            f"query={intent.search_query or ''}"
        )

    @classmethod
    def _create_seal(
        cls,
        goal_sha256: str,
        intent: DriveIntent,
        authorized_user: str,
    ) -> ContractSeal:
        """Creates a HMAC ContractSeal for the Drive contract."""
        import hmac, os
        salt = hashlib.sha256((goal_sha256 + ":" + authorized_user).encode()).hexdigest()[:16].upper()
        seal_id = f"SEAL-DRIVE-{salt}"
        secret = os.getenv("ZEYN_HMAC_SECRET", "zeyn-dev-secret").encode("utf-8")
        sig_raw = f"{seal_id}:{goal_sha256}:{authorized_user}"
        signature = hmac.new(secret, sig_raw.encode("utf-8"), hashlib.sha256).hexdigest()

        return ContractSeal(
            seal_id=seal_id,
            authorized_goal_sha256=goal_sha256,
            authorized_recipient=intent.share_email,
            allowed_tools=["DRIVE_API"],
            min_trust_level="T2",
            signature=signature,
        )

    @classmethod
    def _idempotency_key(
        cls,
        seal_id: str,
        step_index: int,
        action_type: str,
        params: Dict[str, Any],
    ) -> str:
        """SHA-256 idempotency key: seal_id + step_index + action_type + sorted params."""
        serialized = json.dumps(params, sort_keys=True, default=str)
        raw = f"{seal_id}:{step_index}:{action_type.lower()}:{serialized}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()
