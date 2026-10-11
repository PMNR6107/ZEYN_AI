"""
ZEYN_AI — Compound Drive + Gmail Review Gate & Approval Token (Priority #6.2)
Enforces MODEL != AUTHORITY across cross-vertical workflows.
Every mutating multi-service operation requires explicit human-signed authorization.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
import hashlib
import hmac
import secrets
from typing import Any, Dict, List, Optional

from src.zeyn.workflows.composition.intent_parser import CompoundIntent, CompoundIntentType


_COMPOSITION_SECRET = "ZEYN_COMPOSITION_SIGNING_KEY_SECURE_HMAC_V62"


@dataclass
class CompoundApprovalToken:
    """Cryptographically signed approval token for cross-vertical execution."""
    token_id: str
    user_email: str
    action_type: str
    file_name: str
    recipient_email: str
    issued_at: str
    expires_at: str
    nonce: str
    signature: str

    def compute_expected_signature(self) -> str:
        payload = (
            f"{self.token_id}|{self.user_email}|{self.action_type}|"
            f"{self.file_name}|{self.recipient_email}|{self.issued_at}|"
            f"{self.expires_at}|{self.nonce}"
        )
        return hmac.new(
            _COMPOSITION_SECRET.encode(),
            payload.encode(),
            hashlib.sha256,
        ).hexdigest()

    def is_valid(self, expected_user: Optional[str] = None) -> bool:
        """Validates token signature, expiration, and user binding."""
        expected_sig = self.compute_expected_signature()
        if not hmac.compare_digest(self.signature, expected_sig):
            return False

        if expected_user and self.user_email.strip().lower() != expected_user.strip().lower():
            return False

        now = datetime.now(timezone.utc)
        try:
            exp = datetime.fromisoformat(self.expires_at)
            if now > exp:
                return False
        except Exception:
            return False

        return True


@dataclass
class CompoundReviewDecision:
    authorized: bool
    requires_explicit_confirmation: bool
    risk_level: str  # "LOW", "MEDIUM", "HIGH", "CRITICAL"
    risk_factors: List[str] = field(default_factory=list)
    token: Optional[CompoundApprovalToken] = None
    challenge_reason: Optional[str] = None


class CompoundReviewGate:
    """Reviews compound goals and issues human approval tokens."""

    SENSITIVE_PATTERNS = ["confidential", "secret", "financial", "salary", "budget", "credential", "password", "key"]

    @classmethod
    def create_token(
        cls,
        user_email: str,
        action_type: str,
        file_name: str,
        recipient_email: str,
        validity_seconds: int = 300,
    ) -> CompoundApprovalToken:
        now = datetime.now(timezone.utc)
        expires = now + timedelta(seconds=validity_seconds)
        token_id = f"COMP-TOK-{secrets.token_hex(8).upper()}"
        nonce = secrets.token_hex(16)

        payload = (
            f"{token_id}|{user_email}|{action_type}|"
            f"{file_name}|{recipient_email}|{now.isoformat()}|"
            f"{expires.isoformat()}|{nonce}"
        )
        signature = hmac.new(
            _COMPOSITION_SECRET.encode(),
            payload.encode(),
            hashlib.sha256,
        ).hexdigest()

        return CompoundApprovalToken(
            token_id=token_id,
            user_email=user_email,
            action_type=action_type,
            file_name=file_name,
            recipient_email=recipient_email,
            issued_at=now.isoformat(),
            expires_at=expires.isoformat(),
            nonce=nonce,
            signature=signature,
        )

    @classmethod
    def evaluate(
        cls,
        intent: CompoundIntent,
        user_email: str,
        auto_approve: bool = False,
    ) -> CompoundReviewDecision:
        if intent.ambiguous:
            return CompoundReviewDecision(
                authorized=False,
                requires_explicit_confirmation=True,
                risk_level="CRITICAL",
                risk_factors=[f"Ambiguous intent: {intent.ambiguity_reason}"],
                challenge_reason="Intent is incomplete or ambiguous.",
            )

        risk_factors = []
        # Exfiltration / cross-domain check
        user_domain = user_email.split("@")[-1].lower() if "@" in user_email else ""
        recipient_domain = intent.recipient_email.split("@")[-1].lower() if "@" in intent.recipient_email else ""

        if user_domain and recipient_domain and user_domain != recipient_domain:
            risk_factors.append(f"Cross-domain transfer from {user_domain} to external recipient {recipient_domain}")

        # Check sensitive file names
        lower_file = intent.file_name.lower()
        for pat in cls.SENSITIVE_PATTERNS:
            if pat in lower_file:
                risk_factors.append(f"File contains sensitive keyword '{pat}'")

        # Check role escalation
        if intent.role in ("writer", "editor"):
            risk_factors.append(f"Sharing grants write/edit permissions to recipient")

        if len(risk_factors) >= 2:
            risk_level = "HIGH"
        elif len(risk_factors) == 1:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        token = None
        if auto_approve:
            token = cls.create_token(
                user_email=user_email,
                action_type=intent.intent_type.value,
                file_name=intent.file_name,
                recipient_email=intent.recipient_email,
            )

        return CompoundReviewDecision(
            authorized=auto_approve,
            requires_explicit_confirmation=not auto_approve,
            risk_level=risk_level,
            risk_factors=risk_factors,
            token=token,
            challenge_reason=None if auto_approve else f"Compound action requires human authorization. Risk level: {risk_level}",
        )
