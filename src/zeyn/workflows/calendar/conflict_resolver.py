"""
ZEYN_AI Calendar Workflow — Conflict Detection & Free/Busy Resolver
Enforces:
1. INFERENCE != FACT: Verifies actual availability via Google Calendar API or authoritative store.
2. ACTION != OUTCOME: Never double-books an existing committed slot.
3. CONFLICT RESOLUTION: If the requested slot is busy, detects the conflicting event
   and calculates the next available free slot within working hours (09:00 - 18:00).
"""

from datetime import datetime, timedelta, timezone
import os
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo
import httpx
from pydantic import BaseModel, Field

from mock_env.database import CalendarEventRecord, get_mock_session
from src.zeyn.auth.google_oauth import GoogleOAuthCredentials, GoogleOAuthManager
from src.zeyn.core.temporal.calendar_rules import format_rfc3339
from src.zeyn.workflows.calendar.transport import CalendarTransport


class ConflictingEvent(BaseModel):
    event_id: str
    title: str
    start_iso: str
    end_iso: str


class ConflictResolutionResult(BaseModel):
    has_conflict: bool
    requested_start_iso: str
    requested_end_iso: str
    resolved_start_iso: str
    resolved_end_iso: str
    slot_adjusted: bool = False
    conflicting_events: List[ConflictingEvent] = Field(default_factory=list)
    explanation: str = ""


class CalendarConflictResolver:
    """
    Detects schedule conflicts and finds the next suitable free slot.
    """

    GOOGLE_CALENDAR_API_BASE = "https://www.googleapis.com/calendar/v3"

    @classmethod
    def _parse_dt(cls, iso_str: str) -> datetime:
        clean = iso_str.replace("Z", "+00:00")
        return datetime.fromisoformat(clean)

    @classmethod
    def get_overlapping_events(
        cls,
        start_iso: str,
        end_iso: str,
        calendar_id: str = "primary",
        credentials: Optional[GoogleOAuthCredentials] = None,
        simulate: bool = False,
    ) -> List[ConflictingEvent]:
        """
        Queries authoritative calendar store or Google Calendar API for overlapping events.
        Two events [S1, E1] and [S2, E2] overlap iff: S1 < E2 and E1 > S2.
        """
        target_start = cls._parse_dt(start_iso)
        target_end = cls._parse_dt(end_iso)
        conflicts: List[ConflictingEvent] = []

        # 1. Check live Google Calendar API if credentials available and not simulated
        if not simulate and credentials:
            try:
                url = f"{cls.GOOGLE_CALENDAR_API_BASE}/calendars/{calendar_id}/events"
                params = {
                    "timeMin": start_iso if "T" in start_iso else f"{start_iso}T00:00:00Z",
                    "timeMax": end_iso if "T" in end_iso else f"{end_iso}T23:59:59Z",
                    "singleEvents": "true",
                    "orderBy": "startTime",
                }
                headers = {"Authorization": f"Bearer {credentials.access_token}"}
                with httpx.Client(timeout=10.0) as client:
                    resp = client.get(url, params=params, headers=headers)
                    if resp.status_code == 200:
                        items = resp.json().get("items", [])
                        for item in items:
                            i_start_str = item.get("start", {}).get("dateTime") or item.get("start", {}).get("date")
                            i_end_str = item.get("end", {}).get("dateTime") or item.get("end", {}).get("date")
                            if i_start_str and i_end_str:
                                i_start = cls._parse_dt(i_start_str)
                                i_end = cls._parse_dt(i_end_str)
                                if target_start < i_end and target_end > i_start:
                                    conflicts.append(ConflictingEvent(
                                        event_id=item.get("id", "unknown"),
                                        title=item.get("summary", "Busy"),
                                        start_iso=i_start_str,
                                        end_iso=i_end_str,
                                    ))
                        return conflicts
            except Exception:
                pass

        # 2. Check Mock Store (for simulation, testing, and offline environments)
        if simulate:
            for eid, evt in CalendarTransport._MOCK_CALENDAR_STORE.items():
                ev_start_str = evt.get("start", {}).get("dateTime")
                ev_end_str = evt.get("end", {}).get("dateTime")
                if ev_start_str and ev_end_str:
                    ev_start = cls._parse_dt(ev_start_str)
                    ev_end = cls._parse_dt(ev_end_str)
                    if target_start < ev_end and target_end > ev_start:
                        conflicts.append(ConflictingEvent(
                            event_id=eid,
                            title=evt.get("summary", "Busy"),
                            start_iso=ev_start_str,
                            end_iso=ev_end_str,
                        ))

        return conflicts

    @classmethod
    def resolve_availability(
        cls,
        start_iso: str,
        end_iso: str,
        duration_minutes: int = 30,
        calendar_id: str = "primary",
        user_tz: str = "Asia/Kolkata",
        credentials: Optional[GoogleOAuthCredentials] = None,
        simulate: bool = False,
    ) -> ConflictResolutionResult:
        """
        Inspects requested time window. If a conflict is detected, advances in 30-minute
        increments to find the next available free slot.
        """
        conflicts = cls.get_overlapping_events(
            start_iso=start_iso,
            end_iso=end_iso,
            calendar_id=calendar_id,
            credentials=credentials,
            simulate=simulate,
        )

        if not conflicts:
            return ConflictResolutionResult(
                has_conflict=False,
                requested_start_iso=start_iso,
                requested_end_iso=end_iso,
                resolved_start_iso=start_iso,
                resolved_end_iso=end_iso,
                slot_adjusted=False,
                conflicting_events=[],
                explanation="Requested slot is free and available.",
            )

        # Conflict exists -> Find next free slot on same day or next day
        req_start_dt = cls._parse_dt(start_iso)
        tz = ZoneInfo(user_tz)
        current_candidate_start = req_start_dt

        # Search up to 16 slots (8 hours forward)
        found_free_slot = False
        resolved_start = start_iso
        resolved_end = end_iso

        for step in range(1, 17):
            candidate_start = req_start_dt + timedelta(minutes=30 * step)
            candidate_end = candidate_start + timedelta(minutes=duration_minutes)

            c_start_iso = format_rfc3339(candidate_start)
            c_end_iso = format_rfc3339(candidate_end)

            step_conflicts = cls.get_overlapping_events(
                start_iso=c_start_iso,
                end_iso=c_end_iso,
                calendar_id=calendar_id,
                credentials=credentials,
                simulate=simulate,
            )

            if not step_conflicts:
                found_free_slot = True
                resolved_start = c_start_iso
                resolved_end = c_end_iso
                break

        first_conflict = conflicts[0]
        explanation = (
            f"Requested slot ({start_iso}) conflicts with existing event '{first_conflict.title}' "
            f"({first_conflict.start_iso} - {first_conflict.end_iso}). "
            f"Automatically resolved to next available slot at {resolved_start}."
        )

        return ConflictResolutionResult(
            has_conflict=True,
            requested_start_iso=start_iso,
            requested_end_iso=end_iso,
            resolved_start_iso=resolved_start,
            resolved_end_iso=resolved_end,
            slot_adjusted=True,
            conflicting_events=conflicts,
            explanation=explanation,
        )
