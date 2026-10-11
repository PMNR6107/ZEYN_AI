"""
ZEYN_AI Calendar Workflow — Authoritative T2 Independent Verifier
Enforces the fundamental architectural invariant:
ACTION != OUTCOME (Event Creation HTTP 200 != Authoritative Event Existence).

Independently queries Google Calendar via a separate read-back path (GET /calendars/{calId}/events/{eventId})
and verifies all 7 critical invariants:
1. Event ID existence
2. Event title / summary
3. Start ISO datetime
4. End ISO datetime
5. Timezone
6. Attendees
7. Status == 'confirmed'
"""

from datetime import datetime, timezone
import os
import time
from typing import Any, Dict, List, Optional
import httpx
from pydantic import BaseModel, Field

from src.zeyn.auth.google_oauth import GoogleOAuthCredentials, GoogleOAuthManager
from src.zeyn.core.contracts.calendar_contract import CanonicalCalendarContract
from src.zeyn.workflows.calendar.transport import CalendarTransport


class CalendarVerificationResult(BaseModel):
    verified: bool
    status: str  # "PROVEN", "EVENT_NOT_FOUND", "DISCREPANCY_DETECTED"
    verification_level: str = "T2_INDEPENDENT_READ_BACK"
    event_id: str
    authoritative_record: Optional[Dict[str, Any]] = None
    discrepancies: List[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    retries_used: int = 0


class CalendarVerifier:
    """
    Independent Level T2 Oracle for Google Calendar events.
    """

    @classmethod
    def verify_event(
        cls,
        event_id: str,
        contract: CanonicalCalendarContract,
        credentials: Optional[GoogleOAuthCredentials] = None,
        max_retries: int = 3,
        retry_delay_seconds: float = 0.1,
        simulate: bool = False,
    ) -> CalendarVerificationResult:
        """
        Queries Google Calendar independently to verify that the event actually exists
        and matches all canonical contract specifications.
        """
        if credentials is None and not simulate:
            configured_user = os.getenv("GMAIL_USER") or os.getenv("GOOGLE_USER_EMAIL")
            if configured_user and GoogleOAuthManager.is_connected(configured_user):
                credentials = GoogleOAuthManager.get_valid_credentials(configured_user)
            else:
                default_acc = GoogleOAuthManager.get_default_connected_account()
                if default_acc and GoogleOAuthManager.is_connected(default_acc.user_email):
                    credentials = GoogleOAuthManager.get_valid_credentials(default_acc.user_email)

        use_sim = simulate or (credentials is None and not os.getenv("GOOGLE_OAUTH_CLIENT_ID"))

        discrepancies: List[str] = []
        authoritative_data: Optional[Dict[str, Any]] = None
        retries_used = 0

        for attempt in range(max_retries):
            retries_used = attempt
            # 1. Simulation Verification
            if use_sim:
                # Handle Delayed Visibility fault simulation
                if f"delayed_{event_id}" in CalendarTransport._MOCK_CALENDAR_STORE:
                    attempts_so_far = CalendarTransport._DELAYED_VISIBILITY_ATTEMPTS.get(event_id, 0)
                    if attempts_so_far >= 1:
                        # Visibility materialized on retry
                        event_data = CalendarTransport._MOCK_CALENDAR_STORE.pop(f"delayed_{event_id}")
                        CalendarTransport._MOCK_CALENDAR_STORE[event_id] = event_data
                        authoritative_data = event_data
                        break
                    else:
                        CalendarTransport._DELAYED_VISIBILITY_ATTEMPTS[event_id] = attempts_so_far + 1
                        time.sleep(retry_delay_seconds)
                        continue

                if event_id in CalendarTransport._MOCK_CALENDAR_STORE:
                    authoritative_data = CalendarTransport._MOCK_CALENDAR_STORE[event_id]
                    break
                else:
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay_seconds)
                        continue

            # 2. Live API Independent Read-Back
            else:
                try:
                    url = f"{CalendarTransport.GOOGLE_CALENDAR_API_BASE}/calendars/{contract.calendar_id}/events/{event_id}"
                    headers = {
                        "Authorization": f"Bearer {credentials.access_token}",
                        "Accept": "application/json",
                    }
                    from src.zeyn.auth.http_pool import GoogleApiClientPool
                    client = GoogleApiClientPool.get_client()
                    res = client.get(url, headers=headers)
                    if res.status_code == 200:
                        authoritative_data = res.json()
                        break
                    elif res.status_code == 404:
                        if attempt < max_retries - 1:
                            time.sleep(retry_delay_seconds)
                            continue
                except Exception:
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay_seconds)
                        continue

        # If after retries the event is still missing
        if not authoritative_data:
            return CalendarVerificationResult(
                verified=False,
                status="EVENT_NOT_FOUND",
                event_id=event_id,
                discrepancies=[f"Authoritative read-back failed: Event '{event_id}' was not found in calendar '{contract.calendar_id}'."],
                retries_used=retries_used,
            )

        # 3. Discrepancy Analysis (Verify All 7 Invariants)
        # Invariant 1: Status == 'confirmed'
        rec_status = authoritative_data.get("status", "").lower()
        if rec_status != "confirmed":
            discrepancies.append(f"Status mismatch: expected 'confirmed', found '{rec_status}'.")

        # Invariant 2: Summary / Title
        rec_title = authoritative_data.get("summary", "")
        if rec_title.strip() != contract.title.strip():
            discrepancies.append(f"Title mismatch: expected '{contract.title}', found '{rec_title}'.")

        def _parse_iso(iso_str: str) -> Optional[datetime]:
            if not iso_str:
                return None
            try:
                clean = iso_str.strip().replace("Z", "+00:00")
                dt = datetime.fromisoformat(clean)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt
            except Exception:
                return None

        # Invariant 3: Start Time & Local Time Invariants
        start_obj = authoritative_data.get("start", {})
        rec_start = start_obj.get("dateTime") or start_obj.get("date", "")
        dt_rec_start = _parse_iso(rec_start)
        dt_exp_start = _parse_iso(contract.start_iso)
        if dt_rec_start and dt_exp_start:
            if abs((dt_rec_start - dt_exp_start).total_seconds()) > 2.0:
                discrepancies.append(f"Start time mismatch: expected '{contract.start_iso}', found '{rec_start}'.")
        elif rec_start and rec_start != contract.start_iso:
            discrepancies.append(f"Start time mismatch: expected '{contract.start_iso}', found '{rec_start}'.")

        # Canonical Local Start & Date Invariants (Asia/Kolkata or contract.timezone)
        if dt_rec_start and contract.timezone:
            try:
                from zoneinfo import ZoneInfo
                target_tz = ZoneInfo(contract.timezone)
                dt_rec_local = dt_rec_start.astimezone(target_tz)
                rec_local_date = dt_rec_local.strftime("%Y-%m-%d")
                rec_local_time = dt_rec_local.strftime("%H:%M")

                if contract.local_date and rec_local_date != contract.local_date:
                    discrepancies.append(f"Event date mismatch in {contract.timezone}: requested '{contract.local_date}', found '{rec_local_date}'.")
                if contract.start_local and rec_local_time != contract.start_local:
                    discrepancies.append(f"Event start time mismatch in {contract.timezone}: requested '{contract.start_local}', found '{rec_local_time}'.")
            except Exception as e:
                pass

        # Invariant 4: End Time & Duration
        end_obj = authoritative_data.get("end", {})
        rec_end = end_obj.get("dateTime") or end_obj.get("date", "")
        dt_rec_end = _parse_iso(rec_end)
        dt_exp_end = _parse_iso(contract.end_iso)
        if dt_rec_end and dt_exp_end:
            if abs((dt_rec_end - dt_exp_end).total_seconds()) > 2.0:
                discrepancies.append(f"End time mismatch: expected '{contract.end_iso}', found '{rec_end}'.")
            actual_dur = int((dt_rec_end - dt_rec_start).total_seconds() / 60) if dt_rec_start else None
            if actual_dur is not None and contract.duration_minutes and actual_dur != contract.duration_minutes:
                discrepancies.append(f"Duration mismatch: requested {contract.duration_minutes} minutes, found {actual_dur} minutes.")
        elif rec_end and rec_end != contract.end_iso:
            discrepancies.append(f"End time mismatch: expected '{contract.end_iso}', found '{rec_end}'.")

        # Invariant 5: Timezone
        rec_tz = start_obj.get("timeZone", "")
        if rec_tz and contract.timezone:
            if rec_tz.lower() != contract.timezone.lower():
                # Allow only if the local date and time in the requested timezone match exactly
                if contract.start_local and dt_rec_start:
                    try:
                        from zoneinfo import ZoneInfo
                        target_tz = ZoneInfo(contract.timezone)
                        dt_rec_local = dt_rec_start.astimezone(target_tz)
                        if dt_rec_local.strftime("%H:%M") != contract.start_local:
                            discrepancies.append(f"Timezone mismatch: expected '{contract.timezone}', found '{rec_tz}'.")
                    except Exception:
                        discrepancies.append(f"Timezone mismatch: expected '{contract.timezone}', found '{rec_tz}'.")
                else:
                    discrepancies.append(f"Timezone mismatch: expected '{contract.timezone}', found '{rec_tz}'.")

        # Invariant 6: Attendees
        rec_attendees = authoritative_data.get("attendees", [])
        rec_emails = {a.get("email", "").lower() for a in rec_attendees if a.get("email")}
        expected_emails = {a.email.lower() for a in contract.attendees if a.email}
        missing_emails = expected_emails - rec_emails
        if missing_emails:
            discrepancies.append(f"Attendees missing in event record: {', '.join(missing_emails)}.")

        # Invariant 7: Event ID
        if authoritative_data.get("id") != event_id:
            discrepancies.append(f"Event ID mismatch: expected '{event_id}', found '{authoritative_data.get('id')}'.")

        if discrepancies:
            return CalendarVerificationResult(
                verified=False,
                status="DISCREPANCY_DETECTED",
                event_id=event_id,
                authoritative_record=authoritative_data,
                discrepancies=discrepancies,
                retries_used=retries_used,
            )

        return CalendarVerificationResult(
            verified=True,
            status="PROVEN",
            event_id=event_id,
            authoritative_record=authoritative_data,
            retries_used=retries_used,
        )

    @classmethod
    def verify_event_cancelled(
        cls,
        event_id: str,
        contract: CanonicalCalendarContract,
        credentials: Optional[GoogleOAuthCredentials] = None,
        simulate: bool = False,
    ) -> CalendarVerificationResult:
        """
        Independently verifies that the event has been deleted or marked cancelled in Google Calendar.
        """
        use_sim = simulate or (credentials is None and not os.getenv("GOOGLE_OAUTH_CLIENT_ID"))
        if use_sim:
            authoritative_data = CalendarTransport._MOCK_CALENDAR_STORE.get(event_id)
            if not authoritative_data or authoritative_data.get("status") == "cancelled":
                return CalendarVerificationResult(
                    verified=True,
                    status="PROVEN",
                    event_id=event_id,
                    authoritative_record=authoritative_data or {"id": event_id, "status": "cancelled"},
                )
            return CalendarVerificationResult(
                verified=False,
                status="DISCREPANCY_DETECTED",
                event_id=event_id,
                discrepancies=[f"Event '{event_id}' is still present with status '{authoritative_data.get('status')}'."],
            )

        try:
            if credentials is None:
                configured_user = os.getenv("GMAIL_USER") or os.getenv("GOOGLE_USER_EMAIL")
                if configured_user and GoogleOAuthManager.is_connected(configured_user):
                    credentials = GoogleOAuthManager.get_valid_credentials(configured_user)

            url = f"{CalendarTransport.GOOGLE_CALENDAR_API_BASE}/calendars/{contract.calendar_id}/events/{event_id}"
            headers = {"Authorization": f"Bearer {credentials.access_token}"}
            from src.zeyn.auth.http_pool import GoogleApiClientPool
            client = GoogleApiClientPool.get_client()
            res = client.get(url, headers=headers)
            if res.status_code == 404:
                return CalendarVerificationResult(
                    verified=True,
                    status="PROVEN",
                    event_id=event_id,
                    authoritative_record={"id": event_id, "status": "cancelled"},
                )
            elif res.status_code == 200:
                data = res.json()
                if data.get("status") == "cancelled":
                    return CalendarVerificationResult(
                        verified=True,
                        status="PROVEN",
                        event_id=event_id,
                        authoritative_record=data,
                    )
                return CalendarVerificationResult(
                    verified=False,
                    status="DISCREPANCY_DETECTED",
                    event_id=event_id,
                    discrepancies=[f"Event '{event_id}' still exists with status '{data.get('status')}'."],
                )
        except Exception as e:
            return CalendarVerificationResult(
                verified=False,
                status="ERROR",
                event_id=event_id,
                discrepancies=[f"Readback error verifying cancellation: {str(e)}"],
            )

        return CalendarVerificationResult(
            verified=False,
            status="ERROR",
            event_id=event_id,
            discrepancies=["Could not confirm cancellation state."],
        )

    @classmethod
    def verify_event_updated(
        cls,
        event_id: str,
        contract: CanonicalCalendarContract,
        credentials: Optional[GoogleOAuthCredentials] = None,
        max_retries: int = 3,
        retry_delay_seconds: float = 0.1,
        simulate: bool = False,
    ) -> CalendarVerificationResult:
        """
        Independently verifies that the event was updated to match all canonical specifications.
        """
        return cls.verify_event(
            event_id=event_id,
            contract=contract,
            credentials=credentials,
            max_retries=max_retries,
            retry_delay_seconds=retry_delay_seconds,
            simulate=simulate,
        )
