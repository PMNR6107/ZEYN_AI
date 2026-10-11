"""
ZEYN_AI Calendar Workflow — Transport Adapter
Dispatches calendar event creation to Google Calendar REST API v3.
Supports both live Google Workspace OAuth and deterministic testing/simulation.
Enforces the fundamental architectural invariant:
Action Signal (HTTP 200 POST response) != Authoritative State (authoritative event existence).
"""

from datetime import datetime, timezone
import json
import os
import random
import string
from typing import Any, Dict, List, Optional
import httpx
from pydantic import BaseModel

from src.zeyn.auth.google_oauth import GoogleOAuthCredentials, GoogleOAuthManager
from src.zeyn.core.contracts.calendar_contract import CanonicalCalendarContract


class TransportDispatchResult(BaseModel):
    success: bool
    status_code: int
    event_id: Optional[str] = None
    raw_response: Dict[str, Any] = {}
    error_message: Optional[str] = None


class CalendarTransport:
    """
    HTTP client for Google Calendar API v3.
    """

    GOOGLE_CALENDAR_API_BASE = "https://www.googleapis.com/calendar/v3"

    # Simulated Authoritative Google Calendar Backend Store for testing and offline environments
    _MOCK_CALENDAR_STORE: Dict[str, Dict[str, Any]] = {}
    _FAULT_INJECTION_MODE: Optional[str] = None  # None, "SILENT_FAILURE", "DELAYED_VISIBILITY", "HTTP_500", "TIMEOUT"
    _DELAYED_VISIBILITY_ATTEMPTS: Dict[str, int] = {}

    @classmethod
    def reset_mock_store(cls) -> None:
        """Resets the mock store and fault injection hooks."""
        cls._MOCK_CALENDAR_STORE.clear()
        cls._FAULT_INJECTION_MODE = None
        cls._DELAYED_VISIBILITY_ATTEMPTS.clear()

    @classmethod
    def set_fault_injection(cls, mode: Optional[str]) -> None:
        cls._FAULT_INJECTION_MODE = mode

    @classmethod
    def dispatch_create_event(
        cls,
        contract: CanonicalCalendarContract,
        credentials: Optional[GoogleOAuthCredentials] = None,
        simulate: bool = False,
    ) -> TransportDispatchResult:
        """
        Creates an event in the target Google Calendar.
        """
        # Determine execution mode: live vs simulation
        if credentials is None and not simulate:
            configured_user = os.getenv("GMAIL_USER") or os.getenv("GOOGLE_USER_EMAIL")
            if configured_user and GoogleOAuthManager.is_connected(configured_user):
                credentials = GoogleOAuthManager.get_valid_credentials(configured_user)
            else:
                default_acc = GoogleOAuthManager.get_default_connected_account()
                if default_acc and GoogleOAuthManager.is_connected(default_acc.user_email):
                    credentials = GoogleOAuthManager.get_valid_credentials(default_acc.user_email)

        use_sim = simulate or (credentials is None and not os.getenv("GOOGLE_OAUTH_CLIENT_ID"))

        payload = {
            "summary": contract.title,
            "description": contract.description or "",
            "start": {
                "dateTime": contract.start_iso,
                "timeZone": contract.timezone,
            },
            "end": {
                "dateTime": contract.end_iso,
                "timeZone": contract.timezone,
            },
            "attendees": [
                {"email": a.email, "displayName": a.display_name}
                for a in contract.attendees if a.email
            ],
            "reminders": {
                "useDefault": False,
                "overrides": [
                    {"method": "popup", "minutes": m}
                    for m in (contract.reminders_minutes or [10, 20])
                ],
            },
        }

        # 1. Fault Injection Checks
        if cls._FAULT_INJECTION_MODE == "TIMEOUT":
            return TransportDispatchResult(
                success=False,
                status_code=504,
                error_message="Google Calendar API Gateway Timeout after 30000ms",
            )
        elif cls._FAULT_INJECTION_MODE == "HTTP_500":
            return TransportDispatchResult(
                success=False,
                status_code=500,
                error_message="Google Calendar internal server error: Backend lock contention",
            )

        # 2. Simulation Mode
        if use_sim:
            event_id = f"gcal_evt_{''.join(random.choices(string.ascii_lowercase + string.digits, k=16))}"
            response_data = {
                "id": event_id,
                "status": "confirmed",
                "summary": contract.title,
                "start": {"dateTime": contract.start_iso, "timeZone": contract.timezone},
                "end": {"dateTime": contract.end_iso, "timeZone": contract.timezone},
                "attendees": payload["attendees"],
                "created": datetime.now(timezone.utc).isoformat(),
            }

            # Fault: SILENT FAILURE (API claims success, but backend dropped the write)
            if cls._FAULT_INJECTION_MODE == "SILENT_FAILURE":
                # Do NOT write to _MOCK_CALENDAR_STORE
                return TransportDispatchResult(
                    success=True,
                    status_code=200,
                    event_id=event_id,
                    raw_response=response_data,
                )

            # Fault: DELAYED VISIBILITY (Event appears only after subsequent poll attempts)
            if cls._FAULT_INJECTION_MODE == "DELAYED_VISIBILITY":
                cls._DELAYED_VISIBILITY_ATTEMPTS[event_id] = 0
                # Staged in separate holding dict
                cls._MOCK_CALENDAR_STORE[f"delayed_{event_id}"] = response_data
                return TransportDispatchResult(
                    success=True,
                    status_code=200,
                    event_id=event_id,
                    raw_response=response_data,
                )

            # Nominal write to authoritative backend store
            cls._MOCK_CALENDAR_STORE[event_id] = response_data

            # Persist to database CalendarEventRecord
            try:
                from mock_env.database import get_mock_session, CalendarEventRecord
                db_sess = get_mock_session()
                rec = CalendarEventRecord(
                    event_id=event_id,
                    title=contract.title,
                    start_time=contract.start_iso,
                    end_time=contract.end_iso,
                    attendees=", ".join([f"{a.display_name} <{a.email}>" for a in contract.attendees if a.email]),
                    status="CONFIRMED"
                )
                db_sess.add(rec)
                db_sess.commit()
                db_sess.close()
            except Exception:
                pass

            return TransportDispatchResult(
                success=True,
                status_code=200,
                event_id=event_id,
                raw_response=response_data,
            )

        # 3. Live Google Calendar REST API Execution
        try:
            url = f"{cls.GOOGLE_CALENDAR_API_BASE}/calendars/{contract.calendar_id}/events"
            if payload.get("attendees"):
                url += "?sendUpdates=all"
            headers = {
                "Authorization": f"Bearer {credentials.access_token}",
                "Content-Type": "application/json",
            }
            from src.zeyn.auth.http_pool import GoogleApiClientPool
            client = GoogleApiClientPool.get_client()
            res = client.post(url, json=payload, headers=headers)
            if res.status_code in [200, 201]:
                data = res.json()
                try:
                    from mock_env.database import get_mock_session, CalendarEventRecord
                    db_sess = get_mock_session()
                    rec = CalendarEventRecord(
                        event_id=data.get("id"),
                        title=contract.title,
                        start_time=contract.start_iso,
                        end_time=contract.end_iso,
                        attendees=", ".join([f"{a.display_name} <{a.email}>" for a in contract.attendees if a.email]),
                        status="CONFIRMED"
                    )
                    db_sess.add(rec)
                    db_sess.commit()
                    db_sess.close()
                except Exception:
                    pass

                return TransportDispatchResult(
                    success=True,
                    status_code=res.status_code,
                    event_id=data.get("id"),
                    raw_response=data,
                )
            else:
                return TransportDispatchResult(
                    success=False,
                    status_code=res.status_code,
                    error_message=f"Google Calendar API returned error {res.status_code}: {res.text}",
                )
        except Exception as e:
            return TransportDispatchResult(
                success=False,
                status_code=500,
                error_message=f"Network or transport exception connecting to Google Calendar API: {str(e)}",
            )

    @classmethod
    def check_conflicts(
        cls,
        calendar_id: str,
        start_iso: str,
        end_iso: str,
        credentials: Optional[GoogleOAuthCredentials] = None,
        simulate: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Pre-flight conflict probe: detects existing commitments overlapping with [start_iso, end_iso].
        """
        if credentials is None and not simulate:
            configured_user = os.getenv("GMAIL_USER") or os.getenv("GOOGLE_USER_EMAIL")
            if configured_user and GoogleOAuthManager.is_connected(configured_user):
                credentials = GoogleOAuthManager.get_valid_credentials(configured_user)

        use_sim = simulate or (credentials is None and not os.getenv("GOOGLE_OAUTH_CLIENT_ID"))
        conflicts = []

        if use_sim:
            for ev_id, ev_data in cls._MOCK_CALENDAR_STORE.items():
                ev_start = ev_data.get("start", {}).get("dateTime", "")
                ev_end = ev_data.get("end", {}).get("dateTime", "")
                if ev_start and ev_end and start_iso < ev_end and end_iso > ev_start:
                    conflicts.append({"id": ev_id, "summary": ev_data.get("summary", "Existing Event")})
            return conflicts

        try:
            from src.zeyn.auth.http_pool import GoogleApiClientPool
            client = GoogleApiClientPool.get_client()
            url = f"{cls.GOOGLE_CALENDAR_API_BASE}/calendars/{calendar_id}/events"
            headers = {
                "Authorization": f"Bearer {credentials.access_token}",
                "Accept": "application/json",
            }
            params = {
                "timeMin": start_iso,
                "timeMax": end_iso,
                "singleEvents": "true",
            }
            res = client.get(url, headers=headers, params=params)
            if res.status_code == 200:
                data = res.json()
                for item in data.get("items", []):
                    if item.get("status") != "cancelled":
                        conflicts.append({
                            "id": item.get("id"),
                            "summary": item.get("summary", "(No title)"),
                            "start": item.get("start", {}).get("dateTime"),
                            "end": item.get("end", {}).get("dateTime"),
                        })
        except Exception:
            pass
        return conflicts

    @classmethod
    def _resolve_target_event_id(
        cls,
        contract: CanonicalCalendarContract,
        credentials: Optional[GoogleOAuthCredentials] = None,
        simulate: bool = False,
    ) -> Optional[str]:
        """Resolves target event id from contract or by searching existing events."""
        if contract.target_event_id:
            return contract.target_event_id

        # Search mock store or live calendar
        use_sim = simulate or (credentials is None and not os.getenv("GOOGLE_OAUTH_CLIENT_ID"))
        search_term = contract.title.lower().strip() if contract.title else ""
        att_emails = {a.email.lower() for a in contract.attendees if a.email}

        if use_sim:
            for ev_id, ev in cls._MOCK_CALENDAR_STORE.items():
                if ev.get("status") == "cancelled":
                    continue
                ev_summary = ev.get("summary", "").lower()
                # Check summary match
                if search_term and (search_term in ev_summary or ev_summary in search_term):
                    return ev_id
                # Check attendee match
                ev_attendees = {a.get("email", "").lower() for a in ev.get("attendees", [])}
                if att_emails and att_emails.intersection(ev_attendees):
                    return ev_id
            return None

        # Live search
        events = cls.dispatch_search_events(
            calendar_id=contract.calendar_id,
            query=contract.title,
            credentials=credentials,
            simulate=False,
        )
        if events:
            return events[0].get("id")
        return None

    @classmethod
    def dispatch_update_event(
        cls,
        contract: CanonicalCalendarContract,
        credentials: Optional[GoogleOAuthCredentials] = None,
        simulate: bool = False,
    ) -> TransportDispatchResult:
        """
        Updates an existing Google Calendar event.
        """
        if credentials is None and not simulate:
            configured_user = os.getenv("GMAIL_USER") or os.getenv("GOOGLE_USER_EMAIL")
            if configured_user and GoogleOAuthManager.is_connected(configured_user):
                credentials = GoogleOAuthManager.get_valid_credentials(configured_user)

        use_sim = simulate or (credentials is None and not os.getenv("GOOGLE_OAUTH_CLIENT_ID"))
        event_id = cls._resolve_target_event_id(contract, credentials=credentials, simulate=simulate)

        if not event_id:
            return TransportDispatchResult(
                success=False,
                status_code=404,
                error_message=f"Cannot update event: Target event matching '{contract.title}' not found.",
            )

        patch_payload = {
            "summary": contract.title,
            "description": contract.description or "",
            "start": {"dateTime": contract.start_iso, "timeZone": contract.timezone},
            "end": {"dateTime": contract.end_iso, "timeZone": contract.timezone},
            "attendees": [
                {"email": a.email, "displayName": a.display_name}
                for a in contract.attendees if a.email
            ],
        }

        if use_sim:
            record = cls._MOCK_CALENDAR_STORE.get(event_id, {})
            record.update(patch_payload)
            record["id"] = event_id
            record["status"] = "confirmed"
            record["updated"] = datetime.now(timezone.utc).isoformat()
            cls._MOCK_CALENDAR_STORE[event_id] = record

            return TransportDispatchResult(
                success=True,
                status_code=200,
                event_id=event_id,
                raw_response=record,
            )

        try:
            url = f"{cls.GOOGLE_CALENDAR_API_BASE}/calendars/{contract.calendar_id}/events/{event_id}"
            headers = {
                "Authorization": f"Bearer {credentials.access_token}",
                "Content-Type": "application/json",
            }
            from src.zeyn.auth.http_pool import GoogleApiClientPool
            client = GoogleApiClientPool.get_client()
            res = client.patch(url, json=patch_payload, headers=headers)
            if res.status_code in (200, 201):
                data = res.json()
                return TransportDispatchResult(
                    success=True,
                    status_code=res.status_code,
                    event_id=event_id,
                    raw_response=data,
                )
            return TransportDispatchResult(
                success=False,
                status_code=res.status_code,
                error_message=f"Google Calendar update returned {res.status_code}: {res.text}",
            )
        except Exception as e:
            return TransportDispatchResult(
                success=False,
                status_code=500,
                error_message=f"Exception updating calendar event: {str(e)}",
            )

    @classmethod
    def dispatch_cancel_event(
        cls,
        contract: CanonicalCalendarContract,
        credentials: Optional[GoogleOAuthCredentials] = None,
        simulate: bool = False,
    ) -> TransportDispatchResult:
        """
        Cancels / deletes an existing Google Calendar event.
        """
        if credentials is None and not simulate:
            configured_user = os.getenv("GMAIL_USER") or os.getenv("GOOGLE_USER_EMAIL")
            if configured_user and GoogleOAuthManager.is_connected(configured_user):
                credentials = GoogleOAuthManager.get_valid_credentials(configured_user)

        use_sim = simulate or (credentials is None and not os.getenv("GOOGLE_OAUTH_CLIENT_ID"))
        event_id = cls._resolve_target_event_id(contract, credentials=credentials, simulate=simulate)

        if not event_id:
            return TransportDispatchResult(
                success=False,
                status_code=404,
                error_message=f"Cannot cancel event: Target event matching '{contract.title}' not found.",
            )

        if use_sim:
            if event_id in cls._MOCK_CALENDAR_STORE:
                cls._MOCK_CALENDAR_STORE[event_id]["status"] = "cancelled"
                cls._MOCK_CALENDAR_STORE[event_id]["updated"] = datetime.now(timezone.utc).isoformat()
            return TransportDispatchResult(
                success=True,
                status_code=200,
                event_id=event_id,
                raw_response={"id": event_id, "status": "cancelled"},
            )

        try:
            url = f"{cls.GOOGLE_CALENDAR_API_BASE}/calendars/{contract.calendar_id}/events/{event_id}"
            headers = {
                "Authorization": f"Bearer {credentials.access_token}",
            }
            from src.zeyn.auth.http_pool import GoogleApiClientPool
            client = GoogleApiClientPool.get_client()
            res = client.delete(url, headers=headers)
            if res.status_code in (200, 204):
                return TransportDispatchResult(
                    success=True,
                    status_code=res.status_code,
                    event_id=event_id,
                    raw_response={"id": event_id, "status": "cancelled"},
                )
            return TransportDispatchResult(
                success=False,
                status_code=res.status_code,
                error_message=f"Google Calendar delete returned {res.status_code}: {res.text}",
            )
        except Exception as e:
            return TransportDispatchResult(
                success=False,
                status_code=500,
                error_message=f"Exception cancelling calendar event: {str(e)}",
            )

    @classmethod
    def dispatch_get_event(
        cls,
        calendar_id: str,
        event_id: str,
        credentials: Optional[GoogleOAuthCredentials] = None,
        simulate: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Retrieves authoritative event details from calendar."""
        use_sim = simulate or (credentials is None and not os.getenv("GOOGLE_OAUTH_CLIENT_ID"))
        if use_sim:
            return cls._MOCK_CALENDAR_STORE.get(event_id)

        try:
            url = f"{cls.GOOGLE_CALENDAR_API_BASE}/calendars/{calendar_id}/events/{event_id}"
            headers = {"Authorization": f"Bearer {credentials.access_token}"}
            from src.zeyn.auth.http_pool import GoogleApiClientPool
            client = GoogleApiClientPool.get_client()
            res = client.get(url, headers=headers)
            if res.status_code == 200:
                return res.json()
        except Exception:
            pass
        return None

    @classmethod
    def dispatch_search_events(
        cls,
        calendar_id: str,
        query: Optional[str] = None,
        time_min: Optional[str] = None,
        time_max: Optional[str] = None,
        credentials: Optional[GoogleOAuthCredentials] = None,
        simulate: bool = False,
    ) -> List[Dict[str, Any]]:
        """Searches events matching query or temporal window."""
        use_sim = simulate or (credentials is None and not os.getenv("GOOGLE_OAUTH_CLIENT_ID"))
        results = []

        if use_sim:
            q_clean = (query or "").lower().strip()
            for ev_id, ev in cls._MOCK_CALENDAR_STORE.items():
                if ev.get("status") == "cancelled":
                    continue
                if q_clean and q_clean not in ev.get("summary", "").lower():
                    continue
                ev_start = ev.get("start", {}).get("dateTime", "")
                if time_min and ev_start and ev_start < time_min:
                    continue
                if time_max and ev_start and ev_start > time_max:
                    continue
                results.append(ev)
            return results

        try:
            url = f"{cls.GOOGLE_CALENDAR_API_BASE}/calendars/{calendar_id}/events"
            headers = {"Authorization": f"Bearer {credentials.access_token}"}
            params: Dict[str, Any] = {"singleEvents": "true", "orderBy": "startTime"}
            if query:
                params["q"] = query
            if time_min:
                params["timeMin"] = time_min
            if time_max:
                params["timeMax"] = time_max
            from src.zeyn.auth.http_pool import GoogleApiClientPool
            client = GoogleApiClientPool.get_client()
            res = client.get(url, headers=headers, params=params)
            if res.status_code == 200:
                for it in res.json().get("items", []):
                    if it.get("status") != "cancelled":
                        results.append(it)
        except Exception:
            pass
        return results
