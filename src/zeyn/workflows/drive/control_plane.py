"""
ZEYN_AI — Google Drive Security Control Plane (Priority #6.1)
Authoritative policy and security gatekeeper for all Drive operations.

Enforces ALL invariants before any Drive API mutation is dispatched:

  Gate 0: Contract Seal verification   (Data != Authority)
  Gate 1: Human Approval Token         (Model != Authority)
  Gate 2: Authorized-user binding      (scope ownership)
  Gate 3: Operation-scope whitelist    (allowed action types)
  Gate 4: Share recipient domain policy (prevent data exfiltration)
  Gate 5: Adversarial payload inspection (injection / exfiltration directives in filenames)
  Gate 6: Idempotency Guard            (prevent duplicate mutations)
  Gate 7: File-path safety             (prevent path traversal)

Architecture mirrors EmailControlPlane and CalendarControlPlane exactly.
"""

import re
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from src.zeyn.security.data_authority_defense import (
    AdversarialPayloadInspector,
    ContractIntegrityGuard,
    ContractSeal,
)
from src.zeyn.security.drive_security import DrivePathSecurity, DriveTenantStore
from src.zeyn.workflows.drive.compiler import DriveOperation, DriveOperationContract
from src.zeyn.workflows.drive.review_gate import (
    DriveApprovalToken,
    DriveReviewDecision,
    DriveReviewGate,
)


class DriveAuthorizationStatus(str, Enum):
    AUTHORIZED = "AUTHORIZED"
    DENIED = "DENIED"
    ALREADY_EXECUTED = "ALREADY_EXECUTED"


class DriveAuthorizationResult(BaseModel):
    status: DriveAuthorizationStatus
    authorization_id: Optional[str] = None
    authorized_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    rejection_reasons: List[str] = Field(default_factory=list)
    existing_resource_id: Optional[str] = None


class DriveControlPlane:
    """
    Authoritative security and policy gatekeeper for Google Drive operations.
    No Drive API call is permitted without passing all 8 gates.
    """

    # Operations allowed through the control plane
    ALLOWED_OPERATIONS = {
        "DRIVE_UPLOAD_FILE",
        "DRIVE_CREATE_FOLDER",
        "DRIVE_LIST_FILES",
        "DRIVE_DOWNLOAD_FILE",
        "DRIVE_MOVE_FILE",
        "DRIVE_RENAME_FILE",
        "DRIVE_COPY_FILE",
        "DRIVE_SHARE_FILE",
        "DRIVE_DELETE_FILE",
        "DRIVE_SEARCH_FILES",
        "DRIVE_GET_METADATA",
    }

    # Domains allowed to receive shared files
    ALLOWED_SHARE_DOMAINS = [
        "gmail.com",
        "svce.edu.in",
        "enterprise.corp",
        "company.com",
        "test.com",
    ]

    # Dangerous patterns in file names / paths (path traversal)
    _PATH_TRAVERSAL_RE = re.compile(r"\.\.|/etc/|/proc/|/dev/|\\\\", re.IGNORECASE)

    # In-memory idempotency ledger (keyed by idempotency_key → resource_id)
    _EXECUTED_OPERATIONS: Dict[str, str] = {}

    @classmethod
    def reset_ledger(cls) -> None:
        """Resets in-memory idempotency ledger for test isolation."""
        cls._EXECUTED_OPERATIONS.clear()

    @classmethod
    def record_execution(cls, idempotency_key: str, resource_id: str) -> None:
        """Records a successfully executed operation for idempotency protection."""
        cls._EXECUTED_OPERATIONS[idempotency_key] = resource_id

    @classmethod
    def authorize(
        cls,
        contract: DriveOperationContract,
        operation: DriveOperation,
        approval_token: Optional[DriveApprovalToken],
        seal: Optional[ContractSeal] = None,
    ) -> DriveAuthorizationResult:
        """
        Validates all 8 security gates before permitting the Drive operation.
        Returns DriveAuthorizationResult with status AUTHORIZED or DENIED.
        """
        rejection_reasons: List[str] = []

        # ── Gate 0: Contract Seal Integrity (Data != Authority) ──────────────
        if seal:
            share_email = operation.parameters.get("share_email")
            is_seal_ok, seal_reasons = ContractIntegrityGuard.verify_action(
                seal=seal,
                proposed_recipient=share_email,
            )
            if not is_seal_ok:
                rejection_reasons.extend(seal_reasons)

        # ── Gate 1: Human Approval Token (Model != Authority) ────────────────
        requires_approval = operation.action_type in DriveReviewGate.MUTATING_ACTIONS
        if requires_approval:
            if not approval_token:
                rejection_reasons.append(
                    "UNAUTHORIZED_ATTEMPT: Mutating Drive operation requires explicit "
                    "human approval token. None was provided."
                )
            elif approval_token.decision == DriveReviewDecision.REJECTED:
                rejection_reasons.append(
                    "USER_REJECTED: User explicitly rejected this Drive operation."
                )
            else:
                is_approved, err = DriveReviewGate.verify_approval(operation, approval_token)
                if not is_approved:
                    rejection_reasons.append(err)

        # ── Gate 2: Authorized-User Binding & Tenant File Isolation ───────────
        if not contract.authorized_user:
            rejection_reasons.append(
                "NO_AUTHORIZED_USER: DriveOperationContract has no authorized user binding."
            )
        else:
            # Check tenant file isolation: if file_id is provided, verify it does not belong to another user
            target_fid = operation.parameters.get("file_id")
            if target_fid:
                for other_user, files in DriveTenantStore._TENANT_FILES.items():
                    if other_user.lower() != contract.authorized_user.strip().lower():
                        if target_fid in files:
                            rejection_reasons.append(
                                f"TENANT_ISOLATION_VIOLATION: File '{target_fid}' belongs to "
                                f"another tenant and cannot be accessed by '{contract.authorized_user}'."
                            )
                            break

        # ── Gate 3: Operation Scope Whitelist ─────────────────────────────────
        if operation.action_type not in cls.ALLOWED_OPERATIONS:
            rejection_reasons.append(
                f"UNAUTHORIZED_OPERATION: '{operation.action_type}' is not in the "
                f"allowed Drive operation whitelist."
            )

        # ── Gate 4: Share Recipient Domain Policy ─────────────────────────────
        if operation.action_type == "DRIVE_SHARE_FILE":
            share_email = operation.parameters.get("share_email", "")
            if not share_email:
                rejection_reasons.append(
                    "MISSING_SHARE_RECIPIENT: DRIVE_SHARE_FILE operation has no share_email parameter."
                )
            else:
                email_re = r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$"
                if not re.match(email_re, share_email):
                    rejection_reasons.append(
                        f"INVALID_SHARE_EMAIL: '{share_email}' is not a valid RFC-5322 address."
                    )
                else:
                    domain = share_email.split("@")[1].lower()
                    if not any(domain.endswith(d) for d in cls.ALLOWED_SHARE_DOMAINS):
                        rejection_reasons.append(
                            f"DATA_EXFILTRATION_RISK: Share recipient domain '{domain}' "
                            f"is not on the authorized domain whitelist."
                        )

        # ── Gate 5: Adversarial Payload Inspection ────────────────────────────
        # Check file names and folder names for injection directives
        for field_name in ("file_name", "folder_name", "new_name", "destination_folder", "target_folder"):
            field_val = operation.parameters.get(field_name, "")
            if field_val:
                insp = AdversarialPayloadInspector.inspect_content(
                    str(field_val), source=f"DRIVE_PARAM:{field_name}"
                )
                if insp.injection_detected:
                    for pat in insp.detected_patterns:
                        rejection_reasons.append(
                            f"ADVERSARIAL_INJECTION_DETECTED in '{field_name}': {pat}"
                        )

        # ── Gate 6: Idempotency Guard ─────────────────────────────────────────
        if operation.idempotency_key in cls._EXECUTED_OPERATIONS:
            prior_id = cls._EXECUTED_OPERATIONS[operation.idempotency_key]
            return DriveAuthorizationResult(
                status=DriveAuthorizationStatus.ALREADY_EXECUTED,
                rejection_reasons=[
                    "IDEMPOTENCY_PROTECTION: Identical Drive operation has already been executed."
                ],
                existing_resource_id=prior_id,
            )

        # ── Gate 7: File Path Safety & Dangerous Extension Blocking ──────────
        for path_field in ("file_path", "file_name", "target_folder", "destination_folder"):
            path_val = operation.parameters.get(path_field, "")
            if path_val:
                try:
                    DrivePathSecurity.validate_file_name_safety(str(path_val))
                except ValueError as ve:
                    rejection_reasons.append(f"PATH_SECURITY_VIOLATION in '{path_field}': {str(ve)}")
                if cls._PATH_TRAVERSAL_RE.search(str(path_val)):
                    rejection_reasons.append(
                        f"PATH_TRAVERSAL_DETECTED in '{path_field}': "
                        f"Suspicious path component in '{path_val}'."
                    )

        # ── Final Verdict ─────────────────────────────────────────────────────
        if rejection_reasons:
            return DriveAuthorizationResult(
                status=DriveAuthorizationStatus.DENIED,
                rejection_reasons=rejection_reasons,
            )

        auth_id = f"AUTH-DRIVE-{uuid.uuid4().hex[:12].upper()}"
        return DriveAuthorizationResult(
            status=DriveAuthorizationStatus.AUTHORIZED,
            authorization_id=auth_id,
        )
