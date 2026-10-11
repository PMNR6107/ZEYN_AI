"""
Authoritative Database Backend Verification Test.
Enforces the Invariant: PostgreSQL is the authoritative benchmark database.
The test suite fails immediately if the active engine falls back to SQLite.
"""

import pytest
from src.zeyn.core.db import get_engine
from mock_env.database import get_mock_engine


def test_core_database_is_postgresql():
    """Verifies that the core state database engine is native PostgreSQL."""
    engine = get_engine()
    assert engine.dialect.name == "postgresql", (
        f"AUTHORITATIVE BACKEND VIOLATION: Expected 'postgresql', got '{engine.dialect.name}'."
    )
    assert "sqlite" not in str(engine.url).lower(), "SQLite fallback detected in core engine!"


def test_mock_database_is_postgresql():
    """Verifies that the mock application database engine is native PostgreSQL."""
    mock_engine = get_mock_engine()
    assert mock_engine.dialect.name == "postgresql", (
        f"AUTHORITATIVE BACKEND VIOLATION: Expected 'postgresql', got '{mock_engine.dialect.name}'."
    )
    assert "sqlite" not in str(mock_engine.url).lower(), "SQLite fallback detected in mock engine!"
