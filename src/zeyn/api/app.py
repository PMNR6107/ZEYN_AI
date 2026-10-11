"""
ZEYN_AI — Hardened FastAPI Application (Track 2: Security Foundation)
Configures defense-in-depth:
- Security headers middleware (nosniff, frame-ancestors none, Referrer-Policy, CSP).
- Payload size limiting (max 1MB).
- Rate limiting protection.
- Authenticated CORS boundaries.
- Authentication & workspace routers.
"""

import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse

from src.zeyn.api.auth_routes import router as auth_router
from src.zeyn.api.drive_routes import router as drive_router
from src.zeyn.api.routes import router as api_router
from src.zeyn.security.middleware import (
    RateLimitMiddleware,
    RequestSizeLimitMiddleware,
    SecurityHeadersMiddleware,
)


def create_app() -> FastAPI:
    app = FastAPI(
        title="ZEYN AI Autonomous Engine",
        description="Unified Goal Execution Engine for Google Workspace with Hardened Security Boundaries",
        version="1.0.0",
        docs_url="/docs" if os.getenv("ZEYN_ENV") != "production" else None,
        redoc_url="/redoc" if os.getenv("ZEYN_ENV") != "production" else None,
    )

    # 1. Defense-in-depth Middlewares (applied in reverse execution order)
    app.add_middleware(RateLimitMiddleware)
    app.add_middleware(RequestSizeLimitMiddleware, max_bytes=1024 * 1024)  # 1 MB limit
    app.add_middleware(SecurityHeadersMiddleware)

    # 2. Strict CORS Boundaries
    allowed_origins = os.getenv("ZEYN_ALLOWED_ORIGINS", "").split(",")
    origins = [o.strip() for o in allowed_origins if o.strip()]
    if not origins:
        origins = [
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "http://localhost:3000",
            "http://localhost:8080",
        ]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    # 3. Mount Routers
    app.include_router(auth_router)
    app.include_router(drive_router)
    app.include_router(api_router)

    ui_file = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
        "ui",
        "index.html",
    )

    @app.get("/", response_class=HTMLResponse)
    def index():
        if os.path.exists(ui_file):
            return FileResponse(ui_file)
        return HTMLResponse("<h1>ZEYN AI Autonomous Engine Active</h1><p>API docs at <a href='/docs'>/docs</a></p>")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "service": "zeyn-ai-engine",
            "security": "hardened",
            "version": "1.0.0",
        }

    return app


app = create_app()
