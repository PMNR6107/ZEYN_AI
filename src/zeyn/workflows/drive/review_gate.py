"""
ZEYN_AI — Google Drive Review Gate (Priority #6.1)
Provides cryptographic human-approval tokens for Drive operations.

Every mutating Drive action (upload, create, share, delete, move, rename)
MUST obtain an explicit human approval before the Control Plane dispatches it.
Read-only actions (list, search, download, metadata) require a lighter-weight
acknowledgement token.

Architecture mirrors CalendarReviewGate exactly.
"""

import hashlib
import hmac
import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from src.zeyn.workflows.drive.compiler import DriveOperation, DriveOperationContract


class DriveReviewDecision(str, Enum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EDITED = "EDITED"


@dataclass
class DriveApprovalToken:
    """
    Tamper-evident approval token binding the user's decision to a specific
    DriveOperation. Contains an HMAC signature over the operation's idempotency_key
    and action_type to prevent silent substitution.
    """
    token_id: str
    decision: DriveReviewDecision
    operation_idempotency_key: str
    action_type: str
    approved_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    signature: str = ""

    def is_valid_for(self, op: DriveOperation) -> bool:
        """Verifies this token legitimately covers the given operation."""
        if self.operation_idempotency_key != op.idempotency_key:
            return False
        if self.action_type != op.action_type:
            return False
        expected_sig = DriveReviewGate._compute_signature(
            token_id=self.token_id,
            idempotency_key=op.idempotency_key,
            action_type=op.action_type,
        )
        return hmac.compare_digest(self.signature, expected_sig)


class DriveReviewGate:
    """
    Provides human-readable operation summaries and generates cryptographic
    approval tokens after simulated or real user consent.
    """

    # Operations that REQUIRE explicit human approval before execution
    MUTATING_ACTIONS = {
        "DRIVE_UPLOAD_FILE",
        "DRIVE_CREATE_FOLDER",
        "DRIVE_SHARE_FILE",
        "DRIVE_DELETE_FILE",
        "DRIVE_MOVE_FILE",
        "DRIVE_RENAME_FILE",
    }

    # Read-only operations that still require a lightweight acknowledgement
    READ_ONLY_ACTIONS = {
        "DRIVE_LIST_FILES",
        "DRIVE_SEARCH_FILES",
        "DRIVE_DOWNLOAD_FILE",
        "DRIVE_GET_METADATA",
    }

    @classmethod
    def summarize_for_review(cls, contract: DriveOperationContract) -> str:
        """Generates a human-readable summary for all operations in the contract."""
        lines = [
            "═══════════════════════════════════════════════════════════",
            "  ZEYN Drive Operation Review — Please Confirm",
            "═══════════════════════════════════════════════════════════",
            f"  Contract ID : {contract.contract_id}",
            f"  Authorized  : {contract.authorized_user}",
            f"  Goal        : {contract.raw_goal}",
            "───────────────────────────────────────────────────────────",
        ]
        for op in contract.operations:
            mutating = op.action_type in cls.MUTATING_ACTIONS
            tag = "⚠ MUTATING" if mutating else "ℹ READ-ONLY"
            lines.append(f"  [{tag}] Step {op.step_index}: {op.description}")
            for k, v in op.parameters.items():
                if v:
                    lines.append(f"           {k}: {v}")
            lines.append("")
        lines.append("═══════════════════════════════════════════════════════════")
        return "\n".join(lines)

    @classmethod
    def approve_operation(
        cls,
        op: DriveOperation,
        decision: DriveReviewDecision = DriveReviewDecision.APPROVED,
    ) -> DriveApprovalToken:
        """Creates a signed approval token for a single Drive operation."""
        token_id = f"DRVAPRV-{uuid.uuid4().hex[:12].upper()}"
        sig = cls._compute_signature(
            token_id=token_id,
            idempotency_key=op.idempotency_key,
            action_type=op.action_type,
        )
        return DriveApprovalToken(
            token_id=token_id,
            decision=decision,
            operation_idempotency_key=op.idempotency_key,
            action_type=op.action_type,
            signature=sig,
        )

    @classmethod
    def approve_contract(
        cls,
        contract: DriveOperationContract,
        decision: DriveReviewDecision = DriveReviewDecision.APPROVED,
    ) -> list:
        """Produces approval tokens for every operation in the contract."""
        return [cls.approve_operation(op, decision) for op in contract.operations]

    @classmethod
    def verify_approval(
        cls,
        op: DriveOperation,
        token: DriveApprovalToken,
    ) -> tuple:
        """
        Returns (is_approved: bool, error_message: str).
        Validates HMAC signature and checks that decision is APPROVED or EDITED.
        """
        if token.decision == DriveReviewDecision.REJECTED:
            return False, "USER_REJECTED: User explicitly rejected this Drive operation."
        if not token.is_valid_for(op):
            return False, (
                "TAMPERING_DETECTED: DriveApprovalToken signature or operation binding "
                "does not match the current operation. Execution blocked."
            )
        return True, ""

    @classmethod
    def _compute_signature(cls, token_id: str, idempotency_key: str, action_type: str) -> str:
        secret = os.getenv("ZEYN_HMAC_SECRET", "zeyn-dev-secret").encode("utf-8")
        raw = f"{token_id}:{idempotency_key}:{action_type}"
        return hmac.new(secret, raw.encode("utf-8"), hashlib.sha256).hexdigest()
