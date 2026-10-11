"""
ZEYN_AI Gmail Workflow Temporal Resolver
Forwards to the canonical shared platform resolver in src/zeyn/intelligence/temporal_resolver.py.
Preserves complete backward compatibility across existing Gmail tests and callers.
"""

from src.zeyn.intelligence.temporal_resolver import (
    DEFAULT_TIMEZONE,
    DEFAULT_TZ_OFFSET,
    MONTHS,
    TemporalResolver,
    WEEKDAYS,
    get_current_now,
    resolve_temporal_phrase,
    substitute_temporal_phrases,
)

__all__ = [
    "TemporalResolver",
    "resolve_temporal_phrase",
    "substitute_temporal_phrases",
    "get_current_now",
    "DEFAULT_TIMEZONE",
    "DEFAULT_TZ_OFFSET",
    "WEEKDAYS",
    "MONTHS",
]
