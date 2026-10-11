"""
ZEYN_AI Core Platform — Deterministic Temporal Resolver
Canonical date/time resolution module shared across all workflows (Gmail, Email, Calendar, Tasks).

Core Invariants:
1. Pure Deterministic Code: Zero LLM reasoning or hallucination for mathematical calendar calculation.
2. Given Today's Date + Phrase + Timezone -> Exactly ONE canonical resolved datetime.
3. Cross-Workflow Shared: Used by Email workflows, Calendar workflows, and Audit verification.
4. Substitution Support: Replaces relative expressions in composed text with absolute calendar dates.
"""

from datetime import date, datetime, time, timedelta, timezone
import re
from typing import Any, Dict, List, Optional, Tuple, Union
from zoneinfo import ZoneInfo

from src.zeyn.core.temporal.schema import TemporalAnchor


DEFAULT_TIMEZONE = "Asia/Kolkata"
DEFAULT_TZ_OFFSET = timezone(timedelta(hours=5, minutes=30))

WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

MONTHS = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}


def get_current_now(tz_str: str = DEFAULT_TIMEZONE) -> datetime:
    """Returns the current timezone-aware datetime."""
    try:
        tz = ZoneInfo(tz_str)
        return datetime.now(tz)
    except Exception:
        return datetime.now(DEFAULT_TZ_OFFSET)


def resolve_temporal_phrase(
    phrase: str,
    reference_date: Optional[datetime] = None,
    user_timezone: str = DEFAULT_TIMEZONE,
) -> datetime:
    """
    Canonical deterministic temporal resolution function.
    Converts a relative or natural-language temporal phrase into a timezone-aware datetime.
    Used across both Email and Calendar workflows.

    Examples:
        resolve_temporal_phrase("tomorrow", ref_date) -> 2026-10-05 09:00:00+05:30
        resolve_temporal_phrase("tomorrow at 10 AM", ref_date) -> 2026-10-05 10:00:00+05:30
        resolve_temporal_phrase("next Monday", ref_date) -> 2026-10-12 09:00:00+05:30
    """
    anchor = TemporalResolver.resolve(
        text=phrase,
        now=reference_date,
        user_tz=user_timezone,
    )
    if anchor and anchor.resolved_iso:
        return datetime.fromisoformat(anchor.resolved_iso)

    # Fallback to reference_date or current time if unparseable
    ref = reference_date or get_current_now(user_timezone)
    try:
        tz = ZoneInfo(user_timezone)
    except Exception:
        tz = DEFAULT_TZ_OFFSET
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=tz)
    return ref


def substitute_temporal_phrases(
    text: str,
    reference_date: Optional[datetime] = None,
    user_timezone: str = DEFAULT_TIMEZONE,
    style: str = "explicit",
) -> str:
    """
    Scans natural language text and substitutes relative temporal expressions
    (e.g. 'tomorrow', 'next Monday', 'in 3 days') with their resolved calendar dates.

    Args:
        text: The source text containing relative dates.
        reference_date: The anchor datetime (e.g. current runtime clock).
        user_timezone: Target timezone (e.g. 'Asia/Kolkata').
        style: 'explicit' -> 'October 5, 2026'
               'natural_explicit' -> 'tomorrow, October 5, 2026'

    Returns:
        The text with relative dates replaced by absolute calendar dates.
    """
    if not text:
        return text

    ref_now = reference_date or get_current_now(user_timezone)
    try:
        tz = ZoneInfo(user_timezone)
    except Exception:
        tz = DEFAULT_TZ_OFFSET
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=tz)

    # Patterns for relative expressions to substitute (ordered by specificity)
    _TOM_PAT = r"(?:tomorrow|tomorow|tommoow|tommow|tomorw|tmrw|tmr|tomo|tomorro|tommorrow)"
    _YES_PAT = r"(?:yesterday|yday|yesterdy)"
    patterns = [
        (rf"\b({_TOM_PAT}\s+at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\b", "%B %d, %Y at %I:%M %p"),
        (rf"\b({_TOM_PAT}\s+(?:morning|afternoon|evening))\b", "%B %d, %Y"),
        (rf"\b({_TOM_PAT})\b", "%B %d, %Y"),
        (rf"\b({_YES_PAT})\b", "%B %d, %Y"),
        (r"\b(next\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b", "%B %d, %Y"),
        (r"\b(this\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b", "%B %d, %Y"),
        (r"\b(in\s+\d+\s+days?)\b", "%B %d, %Y"),
    ]

    result = text
    for pat, date_fmt in patterns:
        def _replacer(m: re.Match) -> str:
            raw_matched = m.group(1)
            anchor = TemporalResolver.resolve(raw_matched, now=ref_now, user_tz=user_timezone)
            if anchor and anchor.formatted_explicit:
                if style == "natural_explicit":
                    return anchor.formatted_natural_explicit or anchor.formatted_explicit
                return anchor.formatted_explicit
            return raw_matched

        result = re.sub(pat, _replacer, result, flags=re.IGNORECASE)

    return result


class TemporalResolver:
    """
    Shared deterministic temporal resolver for all ZEYN_AI workflows.
    Maintains complete backward compatibility with existing tests and modules.
    """

    DEFAULT_TIMEZONE = DEFAULT_TIMEZONE
    TZ_OFFSET = DEFAULT_TZ_OFFSET
    WEEKDAYS = WEEKDAYS
    MONTHS = MONTHS

    @classmethod
    def get_current_now(cls, tz_str: str = DEFAULT_TIMEZONE) -> datetime:
        return get_current_now(tz_str)

    @classmethod
    def resolve_temporal(
        cls,
        current_datetime: datetime,
        user_timezone: str,
        original_temporal_expression: str,
    ) -> Optional[TemporalAnchor]:
        return cls.resolve(
            original_temporal_expression=original_temporal_expression,
            current_datetime=current_datetime,
            user_timezone=user_timezone,
        )

    @classmethod
    def format_explicit_date(cls, anchor: TemporalAnchor) -> Optional[str]:
        return anchor.formatted_explicit

    @classmethod
    def format_natural_and_explicit(cls, anchor: TemporalAnchor) -> Optional[str]:
        return anchor.formatted_natural_explicit

    @classmethod
    def resolve(
        cls,
        text: Optional[str] = None,
        now: Optional[datetime] = None,
        user_tz: str = DEFAULT_TIMEZONE,
        *,
        current_datetime: Optional[datetime] = None,
        user_timezone: Optional[str] = None,
        original_temporal_expression: Optional[str] = None,
    ) -> Optional[TemporalAnchor]:
        """
        Extracts and resolves temporal expressions from natural language text into a TemporalAnchor.
        """
        input_text = original_temporal_expression if original_temporal_expression is not None else (text or "")
        from src.zeyn.intelligence.text_normalizer import TextNormalizer
        input_text = TextNormalizer.normalize(input_text)
        active_tz_str = user_timezone or user_tz or cls.DEFAULT_TIMEZONE
        try:
            tz = ZoneInfo(active_tz_str)
        except Exception:
            tz = cls.TZ_OFFSET

        ref_now = current_datetime or now or cls.get_current_now(active_tz_str)
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=tz)

        clean_text = input_text.lower()

        # 0. Check for unanchored/indeterminate expressions (e.g. "sometime this year")
        m_sometime = re.search(r"\b(?:sometime|some\s+time)\b(?:\s+(?:this|next|in)?\s*[a-z0-9_-]+)?", clean_text)
        if m_sometime:
            expr_found = m_sometime.group(0).strip()
            return TemporalAnchor(
                original_expression=expr_found,
                timezone=active_tz_str,
                resolution_basis="INDETERMINATE_TEMPORAL_WINDOW",
                is_ambiguous=True,
                ambiguity_reason=f"The expression '{expr_found}' does not specify an exact date or execution time. Please provide a specific date and time."
            )

        # 1. Ambiguous Date Check (e.g. 10/11 or 10-11 without a year, but not decimal numbers like 1.5)
        ambig_match = re.search(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](\d{2,4}))?\b", input_text)
        if ambig_match and ambig_match.group(3) is None:
            n1 = int(ambig_match.group(1))
            n2 = int(ambig_match.group(2))
            if 1 <= n1 <= 12 and 1 <= n2 <= 12 and n1 != n2:
                month_names = {
                    1: "January", 2: "February", 3: "March", 4: "April", 5: "May", 6: "June",
                    7: "July", 8: "August", 9: "September", 10: "October", 11: "November", 12: "December"
                }
                month1_name = month_names.get(n1, "Month")
                month2_name = month_names.get(n2, "Month")
                return TemporalAnchor(
                    original_expression=ambig_match.group(0),
                    timezone=active_tz_str,
                    resolution_basis="AMBIGUOUS_NUMERIC_DATE_FORMAT",
                    is_ambiguous=True,
                    ambiguity_reason=f"Do you mean {month1_name} {n2} or {month2_name} {n1}?"
                )


        # 2. Extract explicit time of day
        resolved_time: Optional[time] = None
        has_explicit_time = False
        time_basis = ""
        # Search specifically for explicit times with am/pm, HH:MM, HH MM (space/dot separator), or conversational "at <HH>"
        time_match = re.search(
            r"\b(\d{1,2})(?:[:\.](\d{2})|\s+(\d{2}))?\s*(am|pm)\b|"
            r"\b(\d{1,2})[:\.](\d{2})\b|"
            r"\bat\s+(\d{1,2})(?:[:\.](\d{2})|\s+(\d{2}))?\s*(am|pm)?\b",
            clean_text
        )

        if "morning" in clean_text:
            resolved_time = time(9, 0)
            time_basis = "standard morning default (09:00)"
        elif "afternoon" in clean_text:
            resolved_time = time(14, 0)
            time_basis = "standard afternoon default (14:00)"
        elif "evening" in clean_text or "tonight" in clean_text:
            resolved_time = time(18, 0)
            time_basis = "standard evening default (18:00)"

        if time_match:
            hr, mn, meridiem = 0, 0, None
            if time_match.group(1):  # am/pm format with optional min (colon, dot, or space)
                hr = int(time_match.group(1))
                mn = int(time_match.group(2) or time_match.group(3) or 0)
                meridiem = time_match.group(4)
            elif time_match.group(5):  # colon or dot format HH:MM
                hr = int(time_match.group(5))
                mn = int(time_match.group(6))
            elif time_match.group(7):  # "at <HH>" format with optional min and optional am/pm
                hr = int(time_match.group(7))
                mn = int(time_match.group(8) or time_match.group(9) or 0)
                meridiem = time_match.group(10)
                if not meridiem and 1 <= hr <= 7:
                    hr += 12

            if meridiem:
                if meridiem == "pm" and hr < 12:
                    hr += 12
                elif meridiem == "am" and hr == 12:
                    hr = 0

            if 0 <= hr <= 23 and 0 <= mn <= 59:
                resolved_time = time(hr, mn, 0)
                has_explicit_time = True
                time_basis = f"explicit time: {hr:02d}:{mn:02d}:00"

        # 3. Resolve Date
        resolved_date: Optional[date] = None
        orig_expr = ""
        date_basis = ""

        # Relative days (with typo tolerance and common informal variants)
        m_tod = re.search(r"\b(?:today|tday|todat|toda)\b", clean_text)
        m_tom = re.search(r"\b(?:tomorrow|tomorow|tommoow|tommow|tomorw|tmrw|tmr|tomo|tomorro|tommorrow)\b", clean_text)
        m_yes = re.search(r"\b(?:yesterday|yday|yesterdy)\b", clean_text)
        m_ton = re.search(r"\b(?:tonight|2night|tonite)\b", clean_text)

        if m_tod:
            resolved_date = ref_now.date()
            orig_expr = m_tod.group(0)
            date_basis = f"current_date ({ref_now.date()})"
        elif m_tom:
            resolved_date = ref_now.date() + timedelta(days=1)
            orig_expr = m_tom.group(0)
            date_basis = f"current_date ({ref_now.date()}) + 1 day"
        elif m_yes:
            resolved_date = ref_now.date() - timedelta(days=1)
            orig_expr = m_yes.group(0)
            date_basis = f"current_date ({ref_now.date()}) - 1 day"
        elif m_ton:
            resolved_date = ref_now.date()
            orig_expr = m_ton.group(0)
            date_basis = f"current_date evening ({ref_now.date()})"

        # "in X days" / "X days from now" / "two days from now"
        word_to_num = {
            "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
            "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10
        }
        rel_match = re.search(
            r"\b(?:in\s+)?(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(day|days|week|weeks)(?:\s+(?:from\s+now|later|ahead))?\b",
            clean_text
        )
        if rel_match and not resolved_date:
            val_str = rel_match.group(1)
            num = int(val_str) if val_str.isdigit() else word_to_num.get(val_str, 1)
            unit = rel_match.group(2)
            orig_expr = rel_match.group(0)
            if "day" in unit:
                resolved_date = ref_now.date() + timedelta(days=num)
                date_basis = f"current_date ({ref_now.date()}) + {num} days"
            else:
                resolved_date = ref_now.date() + timedelta(weeks=num)
                date_basis = f"current_date ({ref_now.date()}) + {num} weeks"

        # Days of the week
        for w_name, w_idx in cls.WEEKDAYS.items():
            if w_name in clean_text:
                curr_w = ref_now.weekday()
                if "next " + w_name in clean_text:
                    days_ahead = (w_idx - curr_w) % 7
                    if days_ahead == 0:
                        days_ahead = 7
                    days_ahead += 7 if days_ahead < 7 else 0
                    resolved_date = ref_now.date() + timedelta(days=days_ahead)
                    orig_expr = f"next {w_name.capitalize()}"
                    date_basis = f"upcoming {w_name.capitalize()} in next week (+{days_ahead} days from {ref_now.date()})"
                    break
                elif "this " + w_name in clean_text or w_name in clean_text:
                    days_ahead = (w_idx - curr_w) % 7
                    if days_ahead == 0:
                        days_ahead = 7
                    resolved_date = ref_now.date() + timedelta(days=days_ahead)
                    orig_expr = f"this {w_name.capitalize()}"
                    date_basis = f"upcoming {w_name.capitalize()} (+{days_ahead} days from {ref_now.date()})"
                    break

        # "next week" / "this week"
        if not resolved_date:
            if "next week" in clean_text:
                days_until_next_mon = (7 - ref_now.weekday()) % 7 or 7
                resolved_date = ref_now.date() + timedelta(days=days_until_next_mon)
                orig_expr = "next week"
                date_basis = f"Monday of following calendar week (+{days_until_next_mon} days from {ref_now.date()})"
            elif "this week" in clean_text:
                resolved_date = ref_now.date()
                orig_expr = "this week"
                date_basis = f"current calendar week ({ref_now.date()})"

        # Specific day of next month / this month
        # e.g. "6th of next month", "11th of next month", "on the 5th of next month",
        # "next month on the 8th", "next month 11th", "first day of next month", "last day of next month"
        if not resolved_date:
            m_nm_day = re.search(
                r"\b(?:on\s+)?(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+(?:day\s+)?(?:of\s+)?next\s+month\b|\bnext\s+month\s+(?:on\s+)?(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\b",
                clean_text
            )
            m_first_last_nm = re.search(
                r"\b(first|last)\s+day\s+of\s+next\s+month\b",
                clean_text
            )
            m_tm_day = re.search(
                r"\b(?:on\s+)?(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+(?:day\s+)?(?:of\s+)?(?:this|the\s+current)\s+month\b|\bthis\s+month\s+(?:on\s+)?(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\b",
                clean_text
            )
            if m_nm_day:
                day_num = int(m_nm_day.group(1) or m_nm_day.group(2))
                y = ref_now.year + (1 if ref_now.month == 12 else 0)
                m = 1 if ref_now.month == 12 else ref_now.month + 1
                try:
                    resolved_date = date(y, m, day_num)
                    orig_expr = m_nm_day.group(0).strip()
                    date_basis = f"{day_num}th of next month ({y}-{m:02d}-{day_num:02d})"
                except ValueError:
                    pass
            elif m_first_last_nm:
                fl = m_first_last_nm.group(1).lower()
                y = ref_now.year + (1 if ref_now.month == 12 else 0)
                m = 1 if ref_now.month == 12 else ref_now.month + 1
                if fl == "first":
                    resolved_date = date(y, m, 1)
                    orig_expr = "first day of next month"
                    date_basis = f"1st of next month ({y}-{m:02d}-01)"
                else:
                    import calendar as pycal
                    last_day = pycal.monthrange(y, m)[1]
                    resolved_date = date(y, m, last_day)
                    orig_expr = "last day of next month"
                    date_basis = f"last day of next month ({y}-{m:02d}-{last_day:02d})"
            elif m_tm_day:
                day_num = int(m_tm_day.group(1) or m_tm_day.group(2))
                try:
                    resolved_date = date(ref_now.year, ref_now.month, day_num)
                    orig_expr = m_tm_day.group(0).strip()
                    date_basis = f"{day_num}th of current month ({ref_now.year}-{ref_now.month:02d}-{day_num:02d})"
                except ValueError:
                    pass

        # "next month" / "this month"
        if not resolved_date:
            if "next month" in clean_text:
                y = ref_now.year + (1 if ref_now.month == 12 else 0)
                m = 1 if ref_now.month == 12 else ref_now.month + 1
                resolved_date = date(y, m, 1)
                orig_expr = "next month"
                date_basis = f"1st of next month ({y}-{m:02d}-01)"
            elif "this month" in clean_text:
                resolved_date = date(ref_now.year, ref_now.month, 1)
                orig_expr = "this month"
                date_basis = f"current month ({ref_now.year}-{ref_now.month:02d}-01)"

        # "this year" / "next year" / "last year"
        if not resolved_date:
            if "next year" in clean_text:
                resolved_date = date(ref_now.year + 1, 1, 1)
                orig_expr = "next year"
                date_basis = f"calendar year {ref_now.year + 1}"
            elif "last year" in clean_text:
                resolved_date = date(ref_now.year - 1, 1, 1)
                orig_expr = "last year"
                date_basis = f"calendar year {ref_now.year - 1}"
            elif "this year" in clean_text:
                resolved_date = date(ref_now.year, ref_now.month, ref_now.day)
                orig_expr = "this year"
                date_basis = f"calendar year {ref_now.year} ({ref_now.date()})"

        # Explicit date by month name
        for m_name, m_val in cls.MONTHS.items():
            m_pat = re.search(
                rf"(?:(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{m_name}|{m_name}\s+(\d{{1,2}})(?:st|nd|rd|th)?)(?:,?\s*(\d{{4}}))?",
                clean_text
            )
            if m_pat:
                day_num = int(m_pat.group(1) or m_pat.group(2))
                yr_val = int(m_pat.group(3)) if m_pat.group(3) else ref_now.year
                try:
                    resolved_date = date(yr_val, m_val, day_num)
                    orig_expr = m_pat.group(0).strip()
                    date_basis = f"explicit date: {yr_val}-{m_val:02d}-{day_num:02d}"
                    break
                except ValueError:
                    pass

        # Numeric date format parsing (DD/MM/YYYY, MM/DD/YYYY, YYYY-MM-DD)
        if not resolved_date:
            m_iso = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", clean_text)
            m_num = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b", clean_text)
            if m_iso:
                try:
                    resolved_date = date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
                    orig_expr = m_iso.group(0)
                    date_basis = f"explicit ISO date ({resolved_date.isoformat()})"
                except ValueError:
                    pass
            elif m_num:
                p1 = int(m_num.group(1))
                p2 = int(m_num.group(2))
                yr_val = int(m_num.group(3))
                if yr_val < 100:
                    yr_val += 2000
                is_ist = any(k in active_tz_str.lower() for k in ["kolkata", "ist", "asia"])
                try:
                    if is_ist or p1 > 12:
                        resolved_date = date(yr_val, p2, p1)
                    else:
                        resolved_date = date(yr_val, p1, p2)
                    orig_expr = m_num.group(0)
                    date_basis = f"explicit numeric date ({resolved_date.isoformat()})"
                except ValueError:
                    try:
                        resolved_date = date(yr_val, p1, p2)
                        orig_expr = m_num.group(0)
                        date_basis = f"explicit numeric date ({resolved_date.isoformat()})"
                    except ValueError:
                        pass

        if not resolved_date and not resolved_time:
            return None


        # Build original expression preservation
        if not orig_expr:
            orig_expr = time_match.group(0) if time_match else input_text.strip()
        elif time_match and (time_match.group(0) not in orig_expr) and (" at " in clean_text or "morning" in clean_text or "afternoon" in clean_text or "evening" in clean_text):
            tm_str = time_match.group(0).strip()
            if tm_str.lower().startswith("at "):
                orig_expr = f"{orig_expr} {tm_str}".strip()
            elif " at " in clean_text:
                orig_expr = f"{orig_expr} at {tm_str}".strip()
            else:
                orig_expr = f"{orig_expr} {tm_str}".strip()

        orig_expr = re.sub(r"\bat\s+at\b", "at", orig_expr, flags=re.IGNORECASE)

        if len(input_text.strip().split()) <= 4 and any(k in clean_text for k in ["tomorrow", "today", "yesterday", "next", "this", "in "]):
            orig_expr = input_text.strip()

        res_date_str = resolved_date.isoformat() if resolved_date else ref_now.date().isoformat()
        res_time_str = resolved_time.strftime("%H:%M") if resolved_time else "09:00"

        full_dt = datetime.combine(
            resolved_date or ref_now.date(),
            resolved_time or time(9, 0, 0)
        ).replace(tzinfo=tz)

        full_basis = f"reference_now={ref_now.isoformat()}; user_timezone={active_tz_str}; calculation={date_basis}; time={time_basis}".strip("; ")

        eff_date = resolved_date or ref_now.date()
        month_name = eff_date.strftime("%B")
        formatted_explicit = f"{month_name} {eff_date.day}, {eff_date.year}"

        if orig_expr and any(w in orig_expr.lower() for w in ["tomorrow", "today", "yesterday", "tonight", "next", "this", "in "]):
            formatted_natural_explicit = f"{orig_expr}, {formatted_explicit}"
        else:
            formatted_natural_explicit = formatted_explicit

        if has_explicit_time:
            resolved_datetime_str = full_dt.isoformat()
        else:
            resolved_datetime_str = res_date_str

        return TemporalAnchor(
            original_expression=orig_expr,
            resolved_date=res_date_str,
            resolved_time=res_time_str,
            resolved_iso=full_dt.isoformat(),
            resolved_datetime=resolved_datetime_str,
            timezone=active_tz_str,
            resolution_basis=full_basis or "deterministic temporal compilation",
            formatted_explicit=formatted_explicit,
            formatted_natural_explicit=formatted_natural_explicit,
            local_date=res_date_str,
            start_local=res_time_str,
            is_ambiguous=False
        )
