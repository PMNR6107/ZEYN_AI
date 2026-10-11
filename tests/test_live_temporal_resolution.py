"""
ZEYN_AI Gmail Intelligence Blueprint v1.1 — Live Temporal Resolution Verification Suite
Verifies:
1. 'tomorrow' resolves dynamically from the live system clock (no hardcoded dates).
2. 'tomorrow at 10 AM' resolves to exact ISO-8601 with 10:00:00 and timezone offset.
3. Timezone Asia/Kolkata binds +05:30 offset, with dynamic timezone override support.
4. 'next Monday' resolves to the exact corresponding calendar date calculated from the live clock.
5. 'in 3 days' resolves to live_date + 3 days.
6. 'this year' resolves to the current calendar year.
7. Date rollover at midnight boundary (23:59:59 -> 00:00:01).
8. Scheduled email uses absolute ISO-8601 datetime, never the raw phrase 'tomorrow'.
9. Email body includes both relative and resolved dates for formal emails ('tomorrow, October 5, 2026')
   while preserving natural language for friendly/casual emails without mechanical replacement.
10. Temporal Resolver contract interface:
    current_datetime + user_timezone + original_temporal_expression
    -> original_expression + resolved_datetime + timezone + resolution_basis.
"""

from datetime import date, datetime, time, timedelta
import re
from zoneinfo import ZoneInfo
import pytest

from src.zeyn.workflows.gmail.compiler import GmailGoalCompiler
from src.zeyn.workflows.gmail.context_composer import ContextComposer, EmailFactContext
from src.zeyn.workflows.gmail.schema import (
    CanonicalEmailContract,
    EmailTone,
    ScheduleType,
    TemporalAnchor,
    ValidationStatus,
)
from src.zeyn.workflows.gmail.temporal_resolver import TemporalResolver


# -----------------------------------------------------------------------------
# 1. LIVE SYSTEM CLOCK RESOLUTION (NO HARDCODING)
# -----------------------------------------------------------------------------

def test_tomorrow_resolves_from_live_system_date():
    """
    Verifies that 'tomorrow' dynamically computes live_date + 1 day
    from the live runtime clock without hardcoding.
    """
    live_now = datetime.now(ZoneInfo("Asia/Kolkata"))
    expected_tomorrow_date = (live_now.date() + timedelta(days=1)).isoformat()
    expected_month_name = (live_now.date() + timedelta(days=1)).strftime("%B")
    expected_day = (live_now.date() + timedelta(days=1)).day
    expected_year = (live_now.date() + timedelta(days=1)).year
    expected_explicit = f"{expected_month_name} {expected_day}, {expected_year}"

    anchor = TemporalResolver.resolve("tomorrow")

    assert anchor is not None
    assert anchor.resolved_date == expected_tomorrow_date
    assert anchor.resolved_datetime == expected_tomorrow_date
    assert anchor.formatted_explicit == expected_explicit
    assert anchor.formatted_natural_explicit == f"tomorrow, {expected_explicit}"
    assert anchor.timezone == "Asia/Kolkata"
    assert "current_date" in anchor.resolution_basis


def test_tomorrow_at_10_am_live_clock():
    """
    Verifies that 'tomorrow at 10 AM' resolves to the exact ISO-8601 timestamp
    combining tomorrow's date, 10:00:00, and +05:30 timezone offset.
    """
    live_now = datetime.now(ZoneInfo("Asia/Kolkata"))
    tomorrow_date = live_now.date() + timedelta(days=1)
    expected_iso = datetime(
        tomorrow_date.year,
        tomorrow_date.month,
        tomorrow_date.day,
        10, 0, 0,
        tzinfo=ZoneInfo("Asia/Kolkata")
    ).isoformat()

    anchor = TemporalResolver.resolve("tomorrow at 10 AM")

    assert anchor is not None
    assert anchor.resolved_date == tomorrow_date.isoformat()
    assert anchor.resolved_time in ["10:00", "10:00:00"]
    assert anchor.resolved_iso == expected_iso
    assert anchor.resolved_datetime == expected_iso
    assert anchor.timezone == "Asia/Kolkata"
    assert anchor.resolved_iso.endswith("+05:30")
    assert "explicit time: 10:00:00" in anchor.resolution_basis


# -----------------------------------------------------------------------------
# 2. TIMEZONE HANDLING & RECTIFICATION
# -----------------------------------------------------------------------------

def test_timezone_asia_kolkata_and_alternate_timezones():
    """
    Verifies that timezone Asia/Kolkata binds +05:30 offset,
    and passing other timezones (e.g. America/New_York, UTC) binds their respective offsets.
    """
    live_kolkata = datetime.now(ZoneInfo("Asia/Kolkata"))
    anchor_kolkata = TemporalResolver.resolve("tomorrow at 10 AM", user_tz="Asia/Kolkata")
    assert anchor_kolkata.timezone == "Asia/Kolkata"
    assert anchor_kolkata.resolved_iso.endswith("+05:30")

    anchor_utc = TemporalResolver.resolve("tomorrow at 10 AM", user_tz="UTC")
    assert anchor_utc.timezone == "UTC"
    assert anchor_utc.resolved_iso.endswith("+00:00")

    anchor_ny = TemporalResolver.resolve("tomorrow at 10 AM", user_tz="America/New_York")
    assert anchor_ny.timezone == "America/New_York"
    assert any(anchor_ny.resolved_iso.endswith(off) for off in ["-04:00", "-05:00"])


# -----------------------------------------------------------------------------
# 3. RELATIVE EXPRESSIONS CALCULATED FROM LIVE CLOCK
# -----------------------------------------------------------------------------

def test_next_monday_live_clock():
    """
    Verifies 'next Monday' resolves to the exact corresponding calendar date
    for the upcoming Monday in next week calculated from the live clock.
    """
    live_now = datetime.now(ZoneInfo("Asia/Kolkata"))
    curr_w = live_now.weekday()
    days_ahead = (0 - curr_w) % 7
    if days_ahead == 0:
        days_ahead = 7
    days_ahead += 7 if days_ahead < 7 else 0
    expected_monday = (live_now.date() + timedelta(days=days_ahead)).isoformat()

    anchor = TemporalResolver.resolve("next Monday")

    assert anchor is not None
    assert anchor.resolved_date == expected_monday
    assert anchor.resolved_datetime == expected_monday
    assert "upcoming Monday" in anchor.resolution_basis


def test_in_3_days_live_clock():
    """
    Verifies 'in 3 days' calculates live_date + 3 days dynamically.
    """
    live_now = datetime.now(ZoneInfo("Asia/Kolkata"))
    expected_date = (live_now.date() + timedelta(days=3)).isoformat()

    anchor = TemporalResolver.resolve("in 3 days")

    assert anchor is not None
    assert anchor.resolved_date == expected_date
    assert anchor.resolved_datetime == expected_date


def test_this_year_live_clock():
    """
    Verifies 'this year' dynamically resolves to current calendar year and date.
    """
    live_now = datetime.now(ZoneInfo("Asia/Kolkata"))

    anchor = TemporalResolver.resolve("this year")

    assert anchor is not None
    assert str(live_now.year) in anchor.resolved_date
    assert anchor.resolved_date == live_now.date().isoformat()
    assert str(live_now.year) in anchor.resolution_basis


# -----------------------------------------------------------------------------
# 4. DATE ROLLOVER AT MIDNIGHT BOUNDARY
# -----------------------------------------------------------------------------

def test_date_rollover_at_midnight():
    """
    Verifies that passing 23:59:59 resolves 'tomorrow' to Date + 1,
    while 00:00:01 resolves 'tomorrow' to Date + 2,
    guaranteeing strict mathematical date boundary rollover.
    """
    tz = ZoneInfo("Asia/Kolkata")
    dt_before_midnight = datetime(2026, 10, 4, 23, 59, 59, tzinfo=tz)
    dt_after_midnight = datetime(2026, 10, 5, 0, 0, 1, tzinfo=tz)

    anchor_before = TemporalResolver.resolve("tomorrow", now=dt_before_midnight)
    anchor_after = TemporalResolver.resolve("tomorrow", now=dt_after_midnight)

    assert anchor_before.resolved_date == "2026-10-05"
    assert anchor_before.resolved_datetime == "2026-10-05"
    assert anchor_before.formatted_explicit == "October 5, 2026"

    assert anchor_after.resolved_date == "2026-10-06"
    assert anchor_after.resolved_datetime == "2026-10-06"
    assert anchor_after.formatted_explicit == "October 6, 2026"

    assert anchor_after.resolved_date != anchor_before.resolved_date


# -----------------------------------------------------------------------------
# 5. SCHEDULED EMAIL USES ABSOLUTE DATETIME (NEVER RAW "TOMORROW")
# -----------------------------------------------------------------------------

def test_scheduled_email_uses_absolute_datetime():
    """
    Verifies that scheduled emails store the resolved absolute ISO-8601 datetime
    in contract.schedule.datetime, and NEVER the raw phrase 'tomorrow'.
    """
    raw_goal = (
        "Schedule an email to 2024cse.r270@svce.edu.in for tomorrow at 10 AM "
        "saying that the ZEYN_AI Gmail integration has been successfully tested "
        "and the next step is Calendar integration."
    )
    contract: CanonicalEmailContract = GmailGoalCompiler.compile_canonical(raw_goal)

    live_now = datetime.now(ZoneInfo("Asia/Kolkata"))
    tomorrow_date = live_now.date() + timedelta(days=1)
    expected_iso = datetime(
        tomorrow_date.year,
        tomorrow_date.month,
        tomorrow_date.day,
        10, 0, 0,
        tzinfo=ZoneInfo("Asia/Kolkata")
    ).isoformat()

    assert contract.schedule.type == ScheduleType.SCHEDULED
    assert contract.schedule.datetime is not None
    # Crucial assertion: never the raw phrase
    assert contract.schedule.datetime != "tomorrow"
    assert contract.schedule.datetime != "tomorrow at 10 AM"
    assert contract.schedule.datetime == expected_iso
    assert re.match(r"^\d{4}-\d{2}-\d{2}T10:00:00\+05:30$", contract.schedule.datetime)
    assert contract.schedule.timezone == "Asia/Kolkata"
    assert contract.validation_status == ValidationStatus.VALID


# -----------------------------------------------------------------------------
# 6. EMAIL BODY INCLUDES BOTH RELATIVE AND RESOLVED DATES FOR FORMAL EMAILS
# -----------------------------------------------------------------------------

def test_email_body_includes_relative_and_resolved_dates_when_appropriate():
    """
    Verifies that for formal emails involving a date (such as sick leave),
    the email body includes natural + explicit formatting:
    'tomorrow, October 5, 2026'
    and exposes the resolved date to the Email Fact Context.
    """
    raw_goal = "send a mail to hr to get leave tomorrow for sick from manju iis employee and 2024 is hr"
    contract: CanonicalEmailContract = GmailGoalCompiler.compile_canonical(raw_goal)
    ctx: EmailFactContext = contract.composed_context

    live_now = datetime.now(ZoneInfo("Asia/Kolkata"))
    tom_date = live_now.date() + timedelta(days=1)
    expected_month_name = tom_date.strftime("%B")
    expected_day = tom_date.day
    expected_year = tom_date.year
    expected_explicit = f"{expected_month_name} {expected_day}, {expected_year}"
    expected_natural_plus_explicit = f"tomorrow, {expected_explicit}"

    # 1. Fact Context Exposure
    assert ctx.resolved_date == tom_date.isoformat()
    assert ctx.resolved_explicit_date == expected_explicit
    assert ctx.natural_plus_explicit_date == expected_natural_plus_explicit
    assert "tomorrow" in ctx.dates_and_times

    # 2. Email Body Formatting
    body = contract.body.content
    assert expected_natural_plus_explicit in body
    assert "tomorrow" in body
    assert expected_explicit in body
    assert f"request sick leave for {expected_natural_plus_explicit}" in body


def test_casual_email_preserves_natural_language_without_mechanical_replacement():
    """
    Verifies that for casual or friendly emails, relative temporal expressions
    remain natural (e.g. 'tomorrow afternoon') without forced mechanical date stamps.
    """
    raw_goal = (
        "Send 2024cse.r270@svce.edu.in a friendly email tomorrow afternoon "
        "asking if they are available for a project discussion."
    )
    contract: CanonicalEmailContract = GmailGoalCompiler.compile_canonical(raw_goal)

    body = contract.body.content
    assert "tomorrow afternoon" in body
    # Should not mechanically force an explicit date into friendly conversational inquiry
    assert "Are you available for a project discussion tomorrow afternoon?" in body
    assert contract.tone == EmailTone.FRIENDLY


# -----------------------------------------------------------------------------
# 7. DETERMINISTIC TEMPORAL RESOLVER INTERFACE SPECIFICATION
# -----------------------------------------------------------------------------

def test_deterministic_temporal_resolver_signature():
    """
    Verifies the canonical interface:
    TemporalResolver.resolve_temporal(current_datetime, user_timezone, original_temporal_expression)
    produces:
    original_expression + resolved_datetime + timezone + resolution_basis.
    """
    dt_ref = datetime(2026, 10, 4, 10, 0, 0, tzinfo=ZoneInfo("Asia/Kolkata"))

    # Test 1: "tomorrow" -> "2026-10-05"
    anchor1 = TemporalResolver.resolve_temporal(
        current_datetime=dt_ref,
        user_timezone="Asia/Kolkata",
        original_temporal_expression="tomorrow"
    )
    assert anchor1.original_expression == "tomorrow"
    assert anchor1.resolved_datetime == "2026-10-05"
    assert anchor1.timezone == "Asia/Kolkata"
    assert len(anchor1.resolution_basis) > 0

    # Test 2: "tomorrow at 10 AM" -> "2026-10-05T10:00:00+05:30"
    anchor2 = TemporalResolver.resolve_temporal(
        current_datetime=dt_ref,
        user_timezone="Asia/Kolkata",
        original_temporal_expression="tomorrow at 10 AM"
    )
    assert anchor2.original_expression == "tomorrow at 10 AM"
    assert anchor2.resolved_datetime == "2026-10-05T10:00:00+05:30"
    assert anchor2.timezone == "Asia/Kolkata"
    assert "+05:30" in anchor2.resolved_datetime

    # Test 3: "next Monday" -> exact corresponding date (2026-10-12)
    anchor3 = TemporalResolver.resolve_temporal(
        current_datetime=dt_ref,
        user_timezone="Asia/Kolkata",
        original_temporal_expression="next Monday"
    )
    assert anchor3.original_expression == "next Monday"
    assert anchor3.resolved_datetime == "2026-10-12"
    assert anchor3.timezone == "Asia/Kolkata"
