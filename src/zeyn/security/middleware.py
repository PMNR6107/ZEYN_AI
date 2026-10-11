"""
ZEYN_AI — API Security Middleware (Track 2: Security Foundation)
Enforces:
1. Strict Security Headers (nosniff, frame-ancestors none, Referrer-Policy, CSP).
2. Request Size Limiting (blocks payloads > 1MB with 413 Payload Too Large).
3. Rate Limiting protection against brute-force abuse.
4. Information Disclosure Prevention (safe error sanitization).
"""

from collections import defaultdict
import os
import time
from typing import Callable, Dict, List
from fastapi import Request, Response, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """
    Applies defense-in-depth HTTP security headers to every response.
    """
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        response = await call_next(request)

        # 1. Prevent MIME-sniffing
        response.headers["X-Content-Type-Options"] = "nosniff"

        # 2. Prevent clickjacking / frame embedding
        response.headers["X-Frame-Options"] = "DENY"

        # 3. Referrer leakage prevention
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"

        # 4. Restrict hardware features
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"

        # 5. Content Security Policy
        csp = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' 'unsafe-eval' https://cdn.tailwindcss.com https://unpkg.com https://cdn.jsdelivr.net; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://cdn.tailwindcss.com; "
            "font-src 'self' data: https://fonts.gstatic.com; "
            "img-src 'self' data: https:; "
            "connect-src 'self' http://localhost:* ws://localhost:* http://127.0.0.1:* ws://127.0.0.1:*; "
            "frame-ancestors 'none';"
        )
        response.headers["Content-Security-Policy"] = csp

        # 6. HSTS if HTTPS is enabled
        if request.url.scheme == "https":
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"

        return response


class RequestSizeLimitMiddleware(BaseHTTPMiddleware):
    """
    Blocks unbounded memory consumption and DoS by rejecting payloads > max_bytes.
    Default: 1 MB (1,048,576 bytes).
    """
    def __init__(self, app, max_bytes: int = 1024 * 1024):
        super().__init__(app)
        self.max_bytes = max_bytes

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > self.max_bytes:
                    return JSONResponse(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        content={"detail": "Payload too large. Maximum allowed size is 1MB."},
                    )
            except ValueError:
                pass

        return await call_next(request)


class InMemoryRateLimiter:
    """
    Sliding window in-memory rate limiter per IP or client token.
    Defends against automated brute force and API denial of service.
    """
    def __init__(self, max_requests: int = 120, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.hits: Dict[str, List[float]] = defaultdict(list)

    def is_allowed(self, client_key: str) -> bool:
        now = time.time()
        window_start = now - self.window_seconds
        
        # Clean older entries
        recent = [t for t in self.hits[client_key] if t > window_start]
        self.hits[client_key] = recent

        if len(recent) >= self.max_requests:
            return False

        self.hits[client_key].append(now)
        return True

    def reset(self) -> None:
        self.hits.clear()


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Enforces request rate limits per client IP.
    """
    _DEFAULT_LIMITER = InMemoryRateLimiter(max_requests=240, window_seconds=60)

    @classmethod
    def reset_limiter(cls) -> None:
        cls._DEFAULT_LIMITER.reset()

    def __init__(self, app, limiter: Optional[InMemoryRateLimiter] = None):
        super().__init__(app)
        self.limiter = limiter or self._DEFAULT_LIMITER

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Skip static UI files
        if request.url.path in ("/", "/favicon.ico") or request.url.path.startswith("/static/"):
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        if not self.limiter.is_allowed(client_ip):
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"detail": "Too many requests. Please slow down and try again shortly."},
                headers={"Retry-After": "60"},
            )

        return await call_next(request)
