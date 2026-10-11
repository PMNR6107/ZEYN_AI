"""
ZEYN_AI — Secure Session & Identity Subsystem (Track 2: Security Foundation)
Enforces:
1. Server-side session management (never store sensitive session state in client cookies).
2. Cryptographically secure random session tokens (secrets.token_urlsafe(32)).
3. Internal session lookup via SHA-256 hash (constant-time token matching prevents memory dump leaks).
4. Bound CSRF tokens per session.
5. Inactivity timeouts and absolute expiration.
6. Multi-tenant user identity binding: session dictates authenticated user_email.
"""

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import os
import secrets
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class UserSession(BaseModel):
    session_id: str                      # Raw secret sent to browser cookie
    session_hash: str                    # SHA-256 hash stored in server session index
    user_email: str
    user_id: str
    display_name: Optional[str] = None
    avatar_url: Optional[str] = None
    csrf_token: str                      # Bound CSRF token for state-mutating requests
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: datetime
    last_accessed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    is_revoked: bool = False
    metadata: Dict[str, str] = Field(default_factory=dict)

    def is_expired(self) -> bool:
        if self.is_revoked:
            return True
        now = datetime.now(timezone.utc)
        return now >= self.expires_at

    def touch(self, max_idle_hours: int = 4, max_lifetime_hours: int = 24) -> None:
        """Extends session up to max_lifetime_hours with sliding idle expiration."""
        now = datetime.now(timezone.utc)
        self.last_accessed_at = now
        new_expiry = now + timedelta(hours=max_idle_hours)
        absolute_limit = self.created_at + timedelta(hours=max_lifetime_hours)
        self.expires_at = min(new_expiry, absolute_limit)


class SessionManager:
    """
    Manages server-side sessions, token hashing, and CSRF validation.
    """
    COOKIE_NAME = "zeyn_session"
    DEFAULT_IDLE_HOURS = 4
    DEFAULT_MAX_HOURS = 24

    # In-memory session store (hashed by SHA-256 of session token)
    _SESSIONS: Dict[str, UserSession] = {}

    @classmethod
    def _hash_token(cls, token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    @classmethod
    def create_session(
        cls,
        user_email: str,
        display_name: Optional[str] = None,
        avatar_url: Optional[str] = None,
        idle_hours: int = DEFAULT_IDLE_HOURS,
    ) -> UserSession:
        """
        Creates a new server-side session for an authenticated user.
        Generates CSPRNG session token and bound CSRF token.
        """
        email_clean = user_email.strip().lower()
        user_id = f"usr_{hashlib.sha256(email_clean.encode('utf-8')).hexdigest()[:12]}"
        
        raw_token = secrets.token_urlsafe(32)
        token_hash = cls._hash_token(raw_token)
        csrf_tok = secrets.token_urlsafe(32)

        now = datetime.now(timezone.utc)
        expires_at = now + timedelta(hours=idle_hours)

        session = UserSession(
            session_id=raw_token,
            session_hash=token_hash,
            user_email=email_clean,
            user_id=user_id,
            display_name=display_name or email_clean.split("@")[0].title(),
            avatar_url=avatar_url,
            csrf_token=csrf_tok,
            created_at=now,
            expires_at=expires_at,
            last_accessed_at=now,
        )

        cls._SESSIONS[token_hash] = session
        return session

    @classmethod
    def get_session(cls, raw_token: Optional[str]) -> Optional[UserSession]:
        """
        Validates raw session token from cookie.
        Returns valid active session, or None if invalid/expired/revoked.
        """
        if not raw_token or not isinstance(raw_token, str):
            return None

        token_hash = cls._hash_token(raw_token.strip())
        session = cls._SESSIONS.get(token_hash)
        if not session:
            return None

        if session.is_expired():
            cls.revoke_session(raw_token)
            return None

        session.touch()
        return session

    @classmethod
    def revoke_session(cls, raw_token: Optional[str]) -> bool:
        """Revokes a session by raw token (e.g. on logout)."""
        if not raw_token:
            return False
        token_hash = cls._hash_token(raw_token.strip())
        if token_hash in cls._SESSIONS:
            cls._SESSIONS[token_hash].is_revoked = True
            del cls._SESSIONS[token_hash]
            return True
        return False

    @classmethod
    def revoke_all_user_sessions(cls, user_email: str) -> int:
        """Revokes all active sessions for a user (e.g. security reset)."""
        email_clean = user_email.strip().lower()
        to_del = [
            h for h, s in cls._SESSIONS.items()
            if s.user_email == email_clean
        ]
        for h in to_del:
            cls._SESSIONS[h].is_revoked = True
            del cls._SESSIONS[h]
        return len(to_del)

    @classmethod
    def validate_csrf(cls, session: UserSession, submitted_csrf: Optional[str]) -> bool:
        """
        Validates the CSRF token in constant time using hmac.compare_digest.
        """
        if not submitted_csrf or not session.csrf_token:
            return False
        return hmac.compare_digest(session.csrf_token, submitted_csrf.strip())

    @classmethod
    def reset(cls) -> None:
        """Resets all sessions (for unit/integration testing)."""
        cls._SESSIONS.clear()
