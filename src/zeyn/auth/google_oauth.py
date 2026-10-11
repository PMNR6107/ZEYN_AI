"""
ZEYN_AI Production Passwordless Authentication Layer: Google OAuth 2.0
Implements secure, zero-password Google Workspace integration:
User -> "Connect Gmail" -> Google Consent -> Secure Token Storage -> Authenticated Execution.
Supports:
- Gmail (Vertical Slice #1)
- Google Calendar (Vertical Slice #2)
- Google Drive (Vertical Slice #3)
"""

import base64
from datetime import datetime, timedelta, timezone
import json
import os
import secrets
from typing import Any, Dict, List, Optional
import urllib.parse
import httpx
from pydantic import BaseModel, Field

from src.zeyn.core.db import get_session
from src.zeyn.core.models import OAuthCredentialRecord
from src.zeyn.security.vault import SecretsVault


class OAuthScope:
    """Standard Google Workspace OAuth 2.0 Scopes."""
    # Identity
    USERINFO_EMAIL = "https://www.googleapis.com/auth/userinfo.email"
    USERINFO_PROFILE = "https://www.googleapis.com/auth/userinfo.profile"
    
    # Gmail (Vertical Slice #1)
    GMAIL_SEND = "https://www.googleapis.com/auth/gmail.send"
    GMAIL_READONLY = "https://www.googleapis.com/auth/gmail.readonly"
    GMAIL_MODIFY = "https://www.googleapis.com/auth/gmail.modify"
    
    # Google Calendar (Vertical Slice #2)
    CALENDAR_EVENTS = "https://www.googleapis.com/auth/calendar.events"
    CALENDAR_READONLY = "https://www.googleapis.com/auth/calendar.readonly"
    
    # Google Drive / Docs (Vertical Slice #3 - Least Privilege)
    DRIVE_METADATA_READONLY = "https://www.googleapis.com/auth/drive.metadata.readonly"
    DRIVE_READONLY = "https://www.googleapis.com/auth/drive.readonly"
    DRIVE_FILE = "https://www.googleapis.com/auth/drive.file"


class GoogleOAuthCredentials(BaseModel):
    """Normalized, validated OAuth 2.0 credentials structure."""
    user_email: str
    access_token: str
    refresh_token: Optional[str] = None
    token_uri: str = "https://oauth2.googleapis.com/token"
    client_id: Optional[str] = None
    client_secret: Optional[str] = None
    scopes: List[str] = Field(default_factory=list)
    expires_at: Optional[datetime] = None

    def is_expired(self, buffer_seconds: int = 60) -> bool:
        """Checks if access token is expired or expiring within buffer window."""
        if not self.expires_at:
            return False
        exp = self.expires_at
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) >= (exp - timedelta(seconds=buffer_seconds))

    def generate_xoauth2_string(self) -> str:
        """
        Generates RFC-compliant SASL XOAUTH2 string for SMTP and IMAP authentication.
        Format: user={email}\x01auth=Bearer {access_token}\x01\x01
        """
        auth_string = f"user={self.user_email}\x01auth=Bearer {self.access_token}\x01\x01"
        return base64.b64encode(auth_string.encode("utf-8")).decode("ascii")

    def __repr__(self) -> str:
        masked_tok = f"{self.access_token[:6]}...[MASKED]" if self.access_token else "None"
        masked_ref = f"{self.refresh_token[:6]}...[MASKED]" if self.refresh_token else "None"
        return (
            f"GoogleOAuthCredentials(user_email='{self.user_email}', "
            f"access_token='{masked_tok}', refresh_token='{masked_ref}', "
            f"scopes={self.scopes}, expires_at={self.expires_at})"
        )

    def __str__(self) -> str:
        return self.__repr__()


class GoogleOAuthManager:
    """
    Manages Google OAuth 2.0 lifecycle:
    1. Authorization URL creation for one-click browser consent.
    2. Code exchange for access + refresh tokens.
    3. Automatic token refresh before expiration.
    4. Secure database persistence in OAuthCredentialRecord.
    5. SASL XOAUTH2 string generation for live transport adapters.
    """

    AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
    TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
    USERINFO_ENDPOINT = "https://openidconnect.googleapis.com/v1/userinfo"
    REVOKE_ENDPOINT = "https://oauth2.googleapis.com/revoke"

    DEFAULT_GMAIL_SCOPES = [
        OAuthScope.USERINFO_EMAIL,
        OAuthScope.GMAIL_SEND,
        OAuthScope.GMAIL_READONLY,
    ]

    DEFAULT_CALENDAR_SCOPES = [
        OAuthScope.USERINFO_EMAIL,
        OAuthScope.CALENDAR_EVENTS,
        OAuthScope.CALENDAR_READONLY,
    ]

    DEFAULT_DRIVE_SCOPES = [
        OAuthScope.USERINFO_EMAIL,
        OAuthScope.DRIVE_METADATA_READONLY,
        OAuthScope.DRIVE_READONLY,
    ]

    ALL_WORKSPACE_SCOPES = [
        OAuthScope.USERINFO_EMAIL,
        OAuthScope.GMAIL_SEND,
        OAuthScope.GMAIL_READONLY,
        OAuthScope.CALENDAR_EVENTS,
        OAuthScope.CALENDAR_READONLY,
        OAuthScope.DRIVE_METADATA_READONLY,
        OAuthScope.DRIVE_READONLY,
        OAuthScope.DRIVE_FILE,
    ]

    @classmethod
    def get_client_credentials(cls) -> tuple[str, str]:
        """Resolves OAuth client credentials from environment or defaults."""
        client_id = os.getenv("GOOGLE_OAUTH_CLIENT_ID", "")
        client_secret = os.getenv("GOOGLE_OAUTH_CLIENT_SECRET", "")
        return client_id, client_secret

    @classmethod
    def generate_authorization_url(
        cls,
        redirect_uri: str = "http://localhost:8080/oauth/callback",
        scopes: Optional[List[str]] = None,
        state: Optional[str] = None,
        login_hint: Optional[str] = None
    ) -> tuple[str, str]:
        """
        Generates the Google OAuth 2.0 authorization URL for user browser consent.
        Returns: (authorization_url, state_token)
        """
        client_id, _ = cls.get_client_credentials()
        selected_scopes = scopes or cls.ALL_WORKSPACE_SCOPES
        state_token = state or secrets.token_urlsafe(24)

        params = {
            "client_id": client_id or "mock_client_id_for_testing",
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": " ".join(selected_scopes),
            "access_type": "offline",  # Crucial to receive refresh_token
            "prompt": "consent",       # Ensures refresh_token is re-issued
            "state": state_token,
        }
        if login_hint:
            params["login_hint"] = login_hint

        query = urllib.parse.urlencode(params)
        auth_url = f"{cls.AUTH_ENDPOINT}?{query}"
        return auth_url, state_token

    @classmethod
    def exchange_code(
        cls,
        code: str,
        redirect_uri: str = "http://localhost:8080/oauth/callback",
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None
    ) -> GoogleOAuthCredentials:
        """
        Exchanges authorization code for access and refresh tokens via Google's token endpoint.
        Fetches user email and securely persists credentials in the database.
        """
        cid = client_id or os.getenv("GOOGLE_OAUTH_CLIENT_ID", "")
        csec = client_secret or os.getenv("GOOGLE_OAUTH_CLIENT_SECRET", "")

        payload = {
            "code": code,
            "client_id": cid,
            "client_secret": csec,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        }

        with httpx.Client(timeout=15.0) as client:
            token_resp = client.post(cls.TOKEN_ENDPOINT, data=payload)
            if token_resp.status_code != 200:
                raise ValueError(f"OAuth token exchange failed ({token_resp.status_code}): {token_resp.text}")
            token_data = token_resp.json()

            access_token = token_data.get("access_token")
            refresh_token = token_data.get("refresh_token")
            expires_in = token_data.get("expires_in", 3600)
            scope_str = token_data.get("scope", "")
            scopes = scope_str.split() if scope_str else cls.DEFAULT_GMAIL_SCOPES

            # Fetch user email via UserInfo endpoint
            headers = {"Authorization": f"Bearer {access_token}"}
            user_resp = client.get(cls.USERINFO_ENDPOINT, headers=headers)
            if user_resp.status_code != 200:
                raise ValueError(f"Failed to fetch userinfo from Google ({user_resp.status_code}): {user_resp.text}")
            user_email = user_resp.json().get("email", "")

        expires_at = datetime.now(timezone.utc) + timedelta(seconds=expires_in)

        creds = GoogleOAuthCredentials(
            user_email=user_email,
            access_token=access_token,
            refresh_token=refresh_token,
            client_id=cid,
            client_secret=csec,
            scopes=scopes,
            expires_at=expires_at
        )

        cls.store_credentials(creds)
        return creds

    @classmethod
    def refresh_credentials(cls, creds: GoogleOAuthCredentials) -> GoogleOAuthCredentials:
        """Refreshes expired access token using the stored refresh token."""
        if not creds.refresh_token:
            raise ValueError(f"Cannot refresh token for {creds.user_email}: No refresh_token available.")

        cid = creds.client_id or os.getenv("GOOGLE_OAUTH_CLIENT_ID", "")
        csec = creds.client_secret or os.getenv("GOOGLE_OAUTH_CLIENT_SECRET", "")

        payload = {
            "client_id": cid,
            "client_secret": csec,
            "refresh_token": creds.refresh_token,
            "grant_type": "refresh_token",
        }

        with httpx.Client(timeout=15.0) as client:
            resp = client.post(cls.TOKEN_ENDPOINT, data=payload)
            if resp.status_code != 200:
                raise ValueError(f"Failed to refresh OAuth token ({resp.status_code}): {resp.text}")
            data = resp.json()

            new_access_token = data.get("access_token")
            expires_in = data.get("expires_in", 3600)
            new_expires_at = datetime.now(timezone.utc) + timedelta(seconds=expires_in)

            # Some refresh responses include an updated refresh_token
            new_refresh_token = data.get("refresh_token") or creds.refresh_token

        updated_creds = GoogleOAuthCredentials(
            user_email=creds.user_email,
            access_token=new_access_token,
            refresh_token=new_refresh_token,
            client_id=cid,
            client_secret=csec,
            scopes=creds.scopes,
            expires_at=new_expires_at
        )

        cls.store_credentials(updated_creds)
        return updated_creds

    TOKEN_STORE_DIR = os.getenv("ZEYN_CREDENTIALS_DIR", os.path.join(os.path.expanduser("~"), ".zeyn", "credentials"))
    TOKEN_STORE_FILE = os.path.join(TOKEN_STORE_DIR, "google_oauth_tokens.json")

    @classmethod
    def _load_file_tokens(cls) -> Dict[str, Dict[str, Any]]:
        """Loads persistent OAuth token store from disk."""
        store_file = os.getenv("ZEYN_TOKEN_FILE", cls.TOKEN_STORE_FILE)
        if not os.path.exists(store_file):
            return {}
        try:
            with open(store_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    @classmethod
    def _save_file_tokens(cls, tokens: Dict[str, Dict[str, Any]]) -> None:
        """Saves persistent OAuth token store to disk."""
        store_file = os.getenv("ZEYN_TOKEN_FILE", cls.TOKEN_STORE_FILE)
        target_dir = os.path.dirname(store_file)
        if target_dir:
            os.makedirs(target_dir, exist_ok=True)
        try:
            with open(store_file, "w", encoding="utf-8") as f:
                json.dump(tokens, f, indent=2, default=str)
        except Exception:
            pass

    @classmethod
    def store_credentials(cls, creds: GoogleOAuthCredentials) -> None:
        """
        Upserts OAuth credentials into PostgreSQL/SQLite database
        AND persists to secure local disk storage so credentials survive laptop shutdown/restart.
        """
        # 1. Database Storage (tokens encrypted at rest)
        enc_access = SecretsVault.encrypt(creds.access_token)
        enc_refresh = SecretsVault.encrypt(creds.refresh_token) if creds.refresh_token else None

        session = get_session()
        try:
            record: Optional[OAuthCredentialRecord] = session.query(OAuthCredentialRecord).filter_by(
                user_email=creds.user_email,
                provider="google"
            ).first()

            if not record:
                record = OAuthCredentialRecord(
                    user_email=creds.user_email,
                    provider="google",
                    access_token=enc_access,
                    refresh_token=enc_refresh,
                    token_uri=creds.token_uri,
                    client_id=creds.client_id,
                    client_secret=creds.client_secret,
                    scopes=creds.scopes,
                    expires_at=creds.expires_at,
                )
                session.add(record)
            else:
                record.access_token = enc_access
                if enc_refresh:
                    record.refresh_token = enc_refresh
                record.scopes = creds.scopes
                record.expires_at = creds.expires_at
                record.updated_at = datetime.now(timezone.utc)

            session.commit()
        finally:
            session.close()

        # 2. Persistent Disk Storage (tokens encrypted at rest)
        tokens = cls._load_file_tokens()
        tokens[creds.user_email.lower()] = {
            "user_email": creds.user_email,
            "access_token": enc_access,
            "refresh_token": enc_refresh,
            "token_uri": creds.token_uri,
            "client_id": creds.client_id,
            "client_secret": creds.client_secret,
            "scopes": creds.scopes,
            "expires_at": creds.expires_at.isoformat() if creds.expires_at else None,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        cls._save_file_tokens(tokens)

    @classmethod
    def get_valid_credentials(cls, user_email: str) -> Optional[GoogleOAuthCredentials]:
        """
        Retrieves valid Google OAuth credentials for a user.
        Decrypts tokens from ciphertext at rest into in-memory plaintext.
        If database does not have the record (e.g. laptop restart or fresh process),
        restores it from the persistent disk storage.
        If access token is expired and a refresh token exists, automatically refreshes it.
        """
        email_clean = user_email.strip().lower()
        session = get_session()
        record: Optional[OAuthCredentialRecord] = None
        try:
            record = session.query(OAuthCredentialRecord).filter(
                OAuthCredentialRecord.provider == "google"
            ).filter(
                OAuthCredentialRecord.user_email.ilike(email_clean)
            ).first()
        finally:
            session.close()

        # Fallback 1: Restore from persistent disk token file
        if not record:
            tokens = cls._load_file_tokens()
            file_entry = tokens.get(email_clean)
            if file_entry:
                exp_dt = None
                if file_entry.get("expires_at"):
                    try:
                        exp_dt = datetime.fromisoformat(file_entry["expires_at"])
                    except Exception:
                        exp_dt = None

                raw_access = SecretsVault.decrypt(file_entry.get("access_token", ""))
                raw_refresh = SecretsVault.decrypt(file_entry.get("refresh_token"))

                restored_creds = GoogleOAuthCredentials(
                    user_email=file_entry.get("user_email", user_email),
                    access_token=raw_access or "",
                    refresh_token=raw_refresh,
                    token_uri=file_entry.get("token_uri", "https://oauth2.googleapis.com/token"),
                    client_id=file_entry.get("client_id"),
                    client_secret=file_entry.get("client_secret"),
                    scopes=file_entry.get("scopes", []),
                    expires_at=exp_dt
                )
                # Re-sync into DB
                cls.store_credentials(restored_creds)
                if restored_creds.is_expired() and restored_creds.refresh_token:
                    try:
                        return cls.refresh_credentials(restored_creds)
                    except Exception:
                        return None
                return restored_creds

            # Fallback 2: Permanent Environment Bootstrap
            env_refresh = os.getenv("GOOGLE_OAUTH_REFRESH_TOKEN", "").strip()
            env_email = os.getenv("GOOGLE_USER_EMAIL", "").strip()
            cid, csec = cls.get_client_credentials()
            if env_refresh and cid and csec and (not env_email or env_email.lower() == email_clean):
                bootstrap_creds = GoogleOAuthCredentials(
                    user_email=user_email,
                    access_token="",
                    refresh_token=env_refresh,
                    client_id=cid,
                    client_secret=csec,
                    scopes=cls.ALL_WORKSPACE_SCOPES,
                )
                try:
                    return cls.refresh_credentials(bootstrap_creds)
                except Exception:
                    return None
            return None

        # Decrypt tokens from database
        dec_access = SecretsVault.decrypt(record.access_token)
        dec_refresh = SecretsVault.decrypt(record.refresh_token)

        creds = GoogleOAuthCredentials(
            user_email=record.user_email,
            access_token=dec_access or "",
            refresh_token=dec_refresh,
            token_uri=record.token_uri,
            client_id=record.client_id,
            client_secret=record.client_secret,
            scopes=record.scopes or [],
            expires_at=record.expires_at
        )

        # Auto-refresh if expired
        if creds.is_expired():
            if creds.refresh_token:
                try:
                    return cls.refresh_credentials(creds)
                except Exception:
                    return None
            return None

        return creds

    @classmethod
    def list_connected_accounts(cls) -> List[str]:
        """Returns list of all authorized, connected Google account emails."""
        accounts = set()
        session = get_session()
        try:
            records = session.query(OAuthCredentialRecord).filter_by(provider="google").all()
            for r in records:
                accounts.add(r.user_email)
        except Exception:
            pass
        finally:
            session.close()

        tokens = cls._load_file_tokens()
        for email, entry in tokens.items():
            if entry.get("user_email"):
                accounts.add(entry["user_email"])

        env_email = os.getenv("GOOGLE_USER_EMAIL", "").strip()
        env_refresh = os.getenv("GOOGLE_OAUTH_REFRESH_TOKEN", "").strip()
        if env_email and env_refresh:
            accounts.add(env_email)

        return sorted(list(accounts))

    @classmethod
    def get_default_connected_account(cls) -> Optional[GoogleOAuthCredentials]:
        """
        Returns the primary authorized Google OAuth credentials.
        Prioritizes GOOGLE_USER_EMAIL, then first account found in DB or persistent storage.
        """
        env_email = os.getenv("GOOGLE_USER_EMAIL", "").strip()
        if env_email:
            creds = cls.get_valid_credentials(env_email)
            if creds:
                return creds

        accounts = cls.list_connected_accounts()
        for acct in accounts:
            creds = cls.get_valid_credentials(acct)
            if creds:
                return creds
        return None

    @classmethod
    def is_account_authorized(cls, user_email: str) -> bool:
        """Verifies if an email corresponds to an authorized, connected Google OAuth account."""
        if not user_email:
            return False
        creds = cls.get_valid_credentials(user_email)
        return creds is not None

    @classmethod
    def is_connected(cls, user_email: Optional[str] = None) -> bool:
        """Checks if user has an active, valid Google OAuth authorization."""
        if user_email:
            creds = cls.get_valid_credentials(user_email)
            return creds is not None
        default_creds = cls.get_default_connected_account()
        return default_creds is not None

    @classmethod
    def revoke_credentials(cls, user_email: str) -> bool:
        """Revokes token with Google, removes record from database and persistent disk storage."""
        email_clean = user_email.strip().lower()
        raw_token = None

        session = get_session()
        try:
            rec = session.query(OAuthCredentialRecord).filter(
                OAuthCredentialRecord.provider == "google",
                OAuthCredentialRecord.user_email.ilike(email_clean)
            ).first()
            if rec:
                raw_token = rec.access_token
                session.delete(rec)
                session.commit()
        except Exception:
            pass
        finally:
            session.close()

        tokens = cls._load_file_tokens()
        if email_clean in tokens:
            if not raw_token:
                raw_token = tokens[email_clean].get("access_token")
            del tokens[email_clean]
            cls._save_file_tokens(tokens)

        # Notify Google revocation endpoint if live token exists
        if raw_token and not raw_token.startswith("mock_"):
            try:
                with httpx.Client(timeout=5.0) as client:
                    client.post(cls.REVOKE_ENDPOINT, params={"token": raw_token})
            except Exception:
                pass

        return True

    # --- Test Harness & CI Support (Preserves ₹0 Testing Invariant) ---
    @classmethod
    def store_mock_credentials(
        cls,
        user_email: str = "manju.papasani@gmail.com",
        scopes: Optional[List[str]] = None,
        expires_in_seconds: int = 3600
    ) -> GoogleOAuthCredentials:
        """
        Seeds deterministic mock OAuth 2.0 credentials into the database.
        Allows full unit/integration testing of passwordless OAuth flows without live network calls.
        """
        creds = GoogleOAuthCredentials(
            user_email=user_email,
            access_token=f"mock_oauth_access_token_{secrets.token_hex(16)}",
            refresh_token=f"mock_oauth_refresh_token_{secrets.token_hex(16)}",
            client_id="mock_client_id_2026.apps.googleusercontent.com",
            client_secret="mock_client_secret_xyz",
            scopes=scopes or cls.DEFAULT_GMAIL_SCOPES,
            expires_at=datetime.now(timezone.utc) + timedelta(seconds=expires_in_seconds)
        )
        cls.store_credentials(creds)
        return creds


DEFAULT_DRIVE_SCOPES = GoogleOAuthManager.DEFAULT_DRIVE_SCOPES
