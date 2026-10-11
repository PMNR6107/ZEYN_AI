"""
ZEYN_AI Shared Platform Intelligence — Deterministic Temporal Resolver
Centralized date/time resolution module shared across all workflows (Gmail, Email, Calendar, Tasks).

Forwards to canonical core engine at src.zeyn.core.temporal.resolver for backward compatibility.
"""

from src.zeyn.core.temporal.resolver import (
    DEFAULT_TIMEZONE,
    DEFAULT_TZ_OFFSET,
    MONTHS,
    WEEKDAYS,
    TemporalResolver,
    get_current_now,
    resolve_temporal_phrase,
    substitute_temporal_phrases,
)

__all__ = [
    "DEFAULT_TIMEZONE",
    "DEFAULT_TZ_OFFSET",
    "MONTHS",
    "WEEKDAYS",
    "TemporalResolver",
    "get_current_now",
    "resolve_temporal_phrase",
    "substitute_temporal_phrases",
]
