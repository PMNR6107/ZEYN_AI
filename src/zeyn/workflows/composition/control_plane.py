"""
ZEYN_AI — Compound Control Plane (Priority #6.2)
Enforces multi-layer cryptographic and semantic gates for cross-vertical operations:
1. ContractSeal integrity & signature verification
2. ApprovalToken cryptographic verification & user-binding
3. Parameter congruence (token vs seal parameters)
4. Adversarial prompt injection & payload inspection
5. Idempotency guard against replay attacks
6. Cross-domain exfiltration policy
7. Safe path / parameter containment
"""

from dataclasses import dataclass
import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional, Set

from src.zeyn.security.data_authority_defense import ContractSeal, AdversarialPayloadInspector
from src.zeyn.workflows.composition.review_gate import CompoundApprovalToken


class CompoundSecurityViolation(Exception):
    """Raised when any compound security gate fails."""
    pass


@dataclass
class CompoundGateResult:
    allowed: bool
    gate_name: str
    message: str


class CompoundControlPlane:
    """Multi-gate security controller for compound cross-service workflows."""

    _EXECUTED_OPERATIONS: Set[str] = set()
    _BLOCKED_DOMAINS: Set[str] = {"malicious.com", "attacker.io", "evil.org", "leakdata.xyz"}

    @classmethod
    def reset_ledger(cls) -> None:
        cls._EXECUTED_OPERATIONS.clear()

    @classmethod
    def compute_idempotency_key(
        cls,
        seal_id: str,
        stage: str,
        action: str,
        params: Dict[str, Any],
    ) -> str:
        serialized = json.dumps(params, sort_keys=True)
        raw = f"{seal_id}:{stage}:{action}:{serialized}"
        return hashlib.sha256(raw.encode()).hexdigest()

    @classmethod
    def check_gates(
        cls,
        seal: ContractSeal,
        token: Optional[CompoundApprovalToken],
        user_email: str,
        stage_name: str,
        action_name: str,
        params: Dict[str, Any],
        is_mutating: bool = True,
    ) -> CompoundGateResult:
        # Gate 1: ContractSeal verification
        if not seal.verify():
            raise CompoundSecurityViolation("Gate 1 Failed: ContractSeal verification failed (tampered seal).")

        # Gate 2 & 3: ApprovalToken verification (required for mutating operations)
        if is_mutating:
            if token is None:
                raise CompoundSecurityViolation("Gate 2 Failed: Mutating compound operation requires ApprovalToken (MODEL != AUTHORITY).")

            if not token.is_valid(expected_user=user_email):
                raise CompoundSecurityViolation("Gate 2/3 Failed: ApprovalToken invalid, expired, or user mismatch.")

            # Parameter congruence: token file_name / recipient must match seal or action params if present
            if token.recipient_email:
                target_recipient = params.get("recipient_email") or seal.parameters.get("recipient_email")
                if target_recipient and token.recipient_email.strip().lower() != target_recipient.strip().lower():
                    raise CompoundSecurityViolation(
                        f"Gate 3 Failed: Recipient mismatch between Token ({token.recipient_email}) and Request ({target_recipient})."
                    )

            if token.file_name:
                target_file = params.get("file_name") or seal.parameters.get("file_name")
                if target_file and os.path.basename(token.file_name.strip().lower()) != os.path.basename(target_file.strip().lower()):
                    raise CompoundSecurityViolation(
                        f"Gate 3 Failed: File name mismatch between Token ({token.file_name}) and Request ({target_file})."
                    )

        # Gate 4: Adversarial inspection on user strings
        inspector = AdversarialPayloadInspector()
        for key, val in params.items():
            if isinstance(val, str):
                decision = inspector.inspect_field(key, val)
                if not decision.allowed:
                    raise CompoundSecurityViolation(
                        f"Gate 4 Failed: Adversarial payload detected in parameter '{key}': {decision.reasons}"
                    )

        # Gate 5: Recipient exfiltration / blocked domain check
        recipient = params.get("recipient_email", "")
        if recipient and "@" in recipient:
            recip_domain = recipient.split("@")[-1].lower()
            if recip_domain in cls._BLOCKED_DOMAINS:
                raise CompoundSecurityViolation(f"Gate 5 Failed: Recipient domain '{recip_domain}' is blocked by policy.")

        # Gate 6: Path traversal check
        file_path = params.get("file_path") or params.get("file_name") or ""
        if isinstance(file_path, str) and (".." in file_path or "/etc/" in file_path or "\\windows\\" in file_path.lower()):
            raise CompoundSecurityViolation("Gate 6 Failed: Path traversal detected in file parameter.")

        # Gate 7: Idempotency check for mutating actions
        if is_mutating:
            idempotency_key = cls.compute_idempotency_key(seal.seal_id, stage_name, action_name, params)
            if idempotency_key in cls._EXECUTED_OPERATIONS:
                raise CompoundSecurityViolation(
                    f"Gate 7 Failed: Duplicate mutating operation detected (idempotency key {idempotency_key[:16]} already executed)."
                )
            cls._EXECUTED_OPERATIONS.add(idempotency_key)

        return CompoundGateResult(
            allowed=True,
            gate_name="All Gates Passed",
            message=f"Stage '{stage_name}' authorized successfully.",
        )
