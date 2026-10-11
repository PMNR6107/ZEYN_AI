"""
ZEYN_AI Core Network Layer — High-Performance Reusable Google API HTTP Client Pool.
Eliminates repeated TCP connection establishment, DNS resolution, and TLS handshake latency.
Reuses warm HTTP/2 keep-alive connections across Gmail and Google Calendar transports.
"""

from typing import Optional
import httpx


class GoogleApiClientPool:
    """
    Singleton connection manager providing warm, persistent HTTP/2 clients
    for Google Workspace REST API calls.
    """

    _client: Optional[httpx.Client] = None

    @classmethod
    def get_client(cls, timeout: float = 15.0) -> httpx.Client:
        """
        Returns a persistent, warm HTTP/2 client with keepalive connection pooling.
        Automatically re-creates the client if closed.
        """
        if cls._client is None or cls._client.is_closed:
            try:
                import h2  # noqa: F401
                use_http2 = True
            except ImportError:
                use_http2 = False

            cls._client = httpx.Client(
                http2=use_http2,
                timeout=timeout,
                limits=httpx.Limits(
                    max_keepalive_connections=20,
                    max_connections=50,
                    keepalive_expiry=120.0,
                ),
            )
        return cls._client

    @classmethod
    def close(cls) -> None:
        """Closes the connection pool and frees sockets."""
        if cls._client is not None and not cls._client.is_closed:
            cls._client.close()
            cls._client = None
