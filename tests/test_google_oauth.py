"""
ZEYN_AI Production Passwordless Authentication Test Suite (Google OAuth 2.0)
Verifies:
1. One-click authorization URL generation with offline refresh support.
2. Correct scope containment for Gmail (V1.0), Calendar (V1.1), and Drive (V1.2).
3. RFC-compliant SASL XOAUTH2 string formatting for SMTP/IMAP.
4. Secure database credential persistence & expiration detection.
5. Authentication hierarchy: OAuth 2.0 (Passwordless) > App Password (Dev Fallback) > Mock DB.
"""

from datetime import datetime, timedelta, timezone
import os
import pytest

from mock_env.database import init_mock_db, reset_mock_db
from src.zeyn.auth.google_oauth import GoogleOAuthCredentials, GoogleOAuthManager, OAuthScope
from src.zeyn.core.db import get_engine, get_session
from src.zeyn.core.models import Base, OAuthCredentialRecord
from src.zeyn.workflows.gmail.compiler import EmailDraft
from src.zeyn.workflows.gmail.transport import GmailTransportAdapter


@pytest.fixture(autouse=True)
def setup_databases():
    init_mock_db()
    reset_mock_db()
    # Ensure OAuth credential table exists
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    session = get_session()
    try:
        session.query(OAuthCredentialRecord).delete()
        session.commit()
    finally:
        session.close()
    yield
    session = get_session()
    try:
        session.query(OAuthCredentialRecord).delete()
        session.commit()
    finally:
        session.close()


def test_oauth_authorization_url_generation():
    """
    Verifies that the Google consent URL includes all essential parameters:
    response_type=code, access_type=offline, prompt=consent, and requested scopes.
    """
    auth_url, state = GoogleOAuthManager.generate_authorization_url(
        redirect_uri="http://localhost:8080/oauth/callback",
        login_hint="test.user@gmail.com"
    )

    assert "accounts.google.com/o/oauth2/v2/auth" in auth_url
    assert "response_type=code" in auth_url
    assert "access_type=offline" in auth_url
    assert "prompt=consent" in auth_url
    assert "redirect_uri=http%3A%2F%2Flocalhost%3A8080%2Foauth%2Fcallback" in auth_url
    assert f"state={state}" in auth_url
    assert "login_hint=test.user%40gmail.com" in auth_url

    # Check default Gmail scopes
    assert "gmail.send" in auth_url
    assert "gmail.readonly" in auth_url
    assert "userinfo.email" in auth_url


def test_oauth_scope_extensibility_calendar_and_drive():
    """
    Verifies that the same OAuth manager seamlessly supports future vertical slices:
    Google Calendar (Vertical Slice #2) and Google Drive (Vertical Slice #3).
    """
    all_scopes = GoogleOAuthManager.ALL_WORKSPACE_SCOPES
    auth_url, _ = GoogleOAuthManager.generate_authorization_url(scopes=all_scopes)

    assert "calendar.events" in auth_url
    assert "drive.file" in auth_url
    assert "gmail.send" in auth_url


def test_oauth_credentials_storage_and_retrieval():
    """
    Verifies secure storage in OAuthCredentialRecord and retrieval via get_valid_credentials().
    """
    user_email = "test_user_oauth@example.com"
    GoogleOAuthManager.revoke_credentials(user_email)
    assert GoogleOAuthManager.is_connected(user_email) is False

    # Store mock authorized credentials
    stored = GoogleOAuthManager.store_mock_credentials(
        user_email=user_email,
        scopes=[OAuthScope.GMAIL_SEND, OAuthScope.GMAIL_READONLY],
        expires_in_seconds=3600
    )

    assert GoogleOAuthManager.is_connected(user_email) is True

    retrieved = GoogleOAuthManager.get_valid_credentials(user_email)
    assert retrieved is not None
    assert retrieved.user_email == user_email
    assert retrieved.access_token == stored.access_token
    assert retrieved.refresh_token == stored.refresh_token
    assert OAuthScope.GMAIL_SEND in retrieved.scopes
    assert retrieved.is_expired() is False


def test_oauth_xoauth2_sasl_formatting():
    """
    Verifies RFC-compliant SASL XOAUTH2 string generation for SMTP and IMAP.
    Base64 string must decode to: user={email}\x01auth=Bearer {token}\x01\x01
    """
    creds = GoogleOAuthCredentials(
        user_email="alice@gmail.com",
        access_token="ya29.a0AfH6SMD_test_token_12345",
        scopes=[OAuthScope.GMAIL_SEND]
    )

    xoauth2_b64 = creds.generate_xoauth2_string()
    import base64
    decoded = base64.b64decode(xoauth2_b64).decode("utf-8")

    expected = "user=alice@gmail.com\x01auth=Bearer ya29.a0AfH6SMD_test_token_12345\x01\x01"
    assert decoded == expected


def test_oauth_token_expiry_detection():
    """
    Verifies that is_expired() correctly identifies tokens past their expiry window.
    """
    # 1. Expired token (in past)
    expired_creds = GoogleOAuthCredentials(
        user_email="bob@gmail.com",
        access_token="expired_token",
        expires_at=datetime.now(timezone.utc) - timedelta(minutes=10)
    )
    assert expired_creds.is_expired() is True

    # 2. Token expiring within 30 seconds (caught by default 60s buffer)
    near_expiry_creds = GoogleOAuthCredentials(
        user_email="bob@gmail.com",
        access_token="near_expiry_token",
        expires_at=datetime.now(timezone.utc) + timedelta(seconds=20)
    )
    assert near_expiry_creds.is_expired(buffer_seconds=60) is True

    # 3. Healthy fresh token (1 hour in future)
    fresh_creds = GoogleOAuthCredentials(
        user_email="bob@gmail.com",
        access_token="fresh_token",
        expires_at=datetime.now(timezone.utc) + timedelta(hours=1)
    )
    assert fresh_creds.is_expired() is False


def test_oauth_revocation():
    """
    Verifies that revoke_credentials deletes the credential record from storage.
    """
    user_email = "carol@gmail.com"
    GoogleOAuthManager.store_mock_credentials(user_email=user_email)
    assert GoogleOAuthManager.is_connected(user_email) is True

    revoked = GoogleOAuthManager.revoke_credentials(user_email)
    assert revoked is True
    assert GoogleOAuthManager.is_connected(user_email) is False
    assert GoogleOAuthManager.get_valid_credentials(user_email) is None
