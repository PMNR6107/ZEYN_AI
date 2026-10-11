"""
ZEYN_AI Core Temporal Engine — Calendar Rules
Deterministic calendar calculations: event window computation, duration parsing,
and RFC 3339 timestamp formatting for Google Calendar integration.
"""

from datetime import datetime, timedelta
import re
from typing import Optional, Tuple
from zoneinfo import ZoneInfo


DEFAULT_EVENT_DURATION_MINUTES = 30
DEFAULT_TIMEZONE = "Asia/Kolkata"


def parse_duration_minutes(text: str, default_minutes: int = DEFAULT_EVENT_DURATION_MINUTES) -> int:
    """
    Extracts event duration from natural language expressions.
    Examples:
        "for 30 minutes" -> 30
        "for 45 mins" -> 45
        "for an hour" -> 60
        "for 1 hour" -> 60
        "for 1.5 hours" -> 90
        "for 2 hours" -> 120
    """
    clean = text.lower()

    # Match "for an hour" / "an hour"
    if re.search(r"\b(?:for\s+)?an\s+hour\b", clean):
        return 60

    # Match "for half an hour" / "half hour"
    if re.search(r"\b(?:for\s+)?half\s+(?:an\s+)?hour\b", clean):
        return 30

    # Match numeric hours: "1.5 hours", "2 hours", "1 hr", "for 2 hrs", "1-hour"
    m_hour = re.search(r"\b(?:for\s+)?(\d+(?:\.\d+)?)[-\s]*(?:hours?|hrs?)\b", clean)
    if m_hour:
        hrs = float(m_hour.group(1))
        return int(hrs * 60)

    # Match numeric minutes: "30 minutes", "45 mins", "for 15 min", "45-minute"
    m_min = re.search(r"\b(?:for\s+)?(\d+)[-\s]*(?:minutes?|mins?)\b", clean)
    if m_min:
        return int(m_min.group(1))

    return default_minutes


def compute_event_window(
    start_dt: datetime,
    duration_minutes: int = DEFAULT_EVENT_DURATION_MINUTES,
    user_timezone: str = DEFAULT_TIMEZONE,
) -> Tuple[datetime, datetime]:
    """
    Calculates exact start and end datetimes for a calendar event.
    Guarantees timezone awareness.
    """
    try:
        tz = ZoneInfo(user_timezone)
    except Exception:
        tz = ZoneInfo("UTC")

    if start_dt.tzinfo is None:
        start_aware = start_dt.replace(tzinfo=tz)
    else:
        start_aware = start_dt.astimezone(tz)

    end_aware = start_aware + timedelta(minutes=duration_minutes)
    return start_aware, end_aware


def format_rfc3339(dt: datetime) -> str:
    """
    Formats datetime into RFC 3339 string with timezone offset as required by Google Calendar API.
    Example: '2026-10-05T10:00:00+05:30'
    """
    return dt.isoformat()
