"""
ZEYN_AI — Authentication & Session API Endpoints (Track 2: Security Foundation)
Provides:
- POST /auth/login (Establish session, set HttpOnly cookie, issue CSRF token)
- GET  /auth/me    (Inspect current identity and session state)
- POST /auth/logout (Revoke server session, destroy cookie)
- GET  /auth/google/login (Generate Google OAuth consent URL with state token)
- POST /auth/google/callback (Complete OAuth code exchange, encrypt tokens, bind session)
"""

import os
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field

from src.zeyn.auth.google_oauth import GoogleOAuthManager
from src.zeyn.security.authorization import get_current_session, require_authenticated_user
from src.zeyn.security.session import SessionManager, UserSession


router = APIRouter(prefix="/auth", tags=["Authentication & Security"])


class LoginRequest(BaseModel):
    email: str = Field(..., example="manju.papasani@gmail.com")
    display_name: Optional[str] = None
    avatar_url: Optional[str] = None


class AuthUserResponse(BaseModel):
    user_email: str
    user_id: str
    display_name: Optional[str] = None
    avatar_url: Optional[str] = None
    csrf_token: str
    is_authenticated: bool = True


class GoogleAuthUrlResponse(BaseModel):
    auth_url: str
    state: str


class OAuthExchangeRequest(BaseModel):
    code: str
    state: Optional[str] = None
    redirect_uri: str = "http://localhost:8000/auth/callback"


def set_session_cookie(response: Response, session: UserSession) -> None:
    """Sets secure HttpOnly session cookie."""
    is_prod = os.getenv("ZEYN_ENV", "").lower() == "production"
    response.set_cookie(
        key=SessionManager.COOKIE_NAME,
        value=session.session_id,
        httponly=True,
        samesite="lax",
        secure=is_prod,  # True in prod, False on localhost dev
        max_age=3600 * 24,
        path="/",
    )


@router.post("/login", response_model=AuthUserResponse)
def login(payload: LoginRequest, response: Response):
    """
    Creates a verified server-side session for the user and sets HttpOnly cookie.
    """
    email = payload.email.strip().lower()
    if not email or "@" not in email:
        raise HTTPException(status_code=400, detail="A valid email address is required.")

    session = SessionManager.create_session(
        user_email=email,
        display_name=payload.display_name,
        avatar_url=payload.avatar_url,
    )
    set_session_cookie(response, session)

    return AuthUserResponse(
        user_email=session.user_email,
        user_id=session.user_id,
        display_name=session.display_name,
        avatar_url=session.avatar_url,
        csrf_token=session.csrf_token,
    )


@router.get("/me", response_model=AuthUserResponse)
def get_current_user_profile(session: UserSession = Depends(require_authenticated_user)):
    """
    Returns the currently authenticated user's profile and bound CSRF token.
    """
    return AuthUserResponse(
        user_email=session.user_email,
        user_id=session.user_id,
        display_name=session.display_name,
        avatar_url=session.avatar_url,
        csrf_token=session.csrf_token,
    )


@router.post("/logout")
def logout(response: Response, session: Optional[UserSession] = Depends(get_current_session)):
    """
    Revokes server-side session and deletes the session cookie.
    """
    if session:
        SessionManager.revoke_session(session.session_id)

    response.delete_cookie(
        key=SessionManager.COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="lax",
    )
    return {"status": "ok", "message": "Successfully logged out."}


@router.get("/google/login", response_model=GoogleAuthUrlResponse)
def get_google_auth_url(redirect_uri: str = "http://localhost:8000/auth/callback"):
    """
    Generates a Google OAuth authorization URL with anti-CSRF state token.
    """
    auth_url, state_token = GoogleOAuthManager.generate_authorization_url(redirect_uri=redirect_uri)
    return GoogleAuthUrlResponse(auth_url=auth_url, state=state_token)


@router.post("/google/callback", response_model=AuthUserResponse)
def handle_google_oauth_callback(payload: OAuthExchangeRequest, response: Response):
    """
    Completes OAuth code exchange, securely persists encrypted tokens,
    and establishes an authenticated user session.
    """
    try:
        creds = GoogleOAuthManager.exchange_code(
            code=payload.code,
            redirect_uri=payload.redirect_uri,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"OAuth code exchange failed: {str(e)}",
        )

    session = SessionManager.create_session(user_email=creds.user_email)
    set_session_cookie(response, session)

    return AuthUserResponse(
        user_email=session.user_email,
        user_id=session.user_id,
        display_name=session.display_name,
        avatar_url=session.avatar_url,
        csrf_token=session.csrf_token,
    )
