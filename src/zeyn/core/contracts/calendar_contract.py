"""
ZEYN_AI Core Contracts — Calendar Contract
Canonical, strongly typed specification of a Google Calendar event creation request.
"""

from enum import Enum
import hashlib
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.zeyn.core.entities.models import ResolvedEntity
from src.zeyn.core.grounding.ledger import GroundingLedger
from src.zeyn.core.temporal.schema import TemporalAnchor


class CalendarActionType(str, Enum):
    CREATE_EVENT = "CREATE_EVENT"
    UPDATE_EVENT = "UPDATE_EVENT"
    RESCHEDULE_EVENT = "RESCHEDULE_EVENT"
    CANCEL_EVENT = "CANCEL_EVENT"
    LOOKUP_EVENT = "LOOKUP_EVENT"
    CHECK_AVAILABILITY = "CHECK_AVAILABILITY"


class CalendarValidationStatus(str, Enum):
    VALID = "VALID"
    WAITING_FOR_USER = "WAITING_FOR_USER"
    INVALID = "INVALID"


class CanonicalCalendarContract(BaseModel):
    """
    Authoritative, immutable specification for Google Calendar event execution.
    Acts as the single source of truth across Intent Parsing, Review Gate, Control Plane,
    Transport Dispatch, and T2 Independent Verification.
    """
    action: CalendarActionType = CalendarActionType.CREATE_EVENT
    target_event_id: Optional[str] = None
    calendar_id: str = "primary"
    title: str
    start_iso: str
    end_iso: str
    timezone: str = "Asia/Kolkata"
    duration_minutes: int = 30
    description: Optional[str] = None
    attendees: List[ResolvedEntity] = Field(default_factory=list)
    organizer_email: str = "manju.papasani@gmail.com"
    reminders_minutes: List[int] = Field(default_factory=lambda: [10, 20])
    auto_finalize: bool = True
    raw_goal: str

    local_date: Optional[str] = None
    start_local: Optional[str] = None
    end_local: Optional[str] = None

    temporal_anchor: Optional[TemporalAnchor] = None
    grounding_ledger: GroundingLedger = Field(default_factory=GroundingLedger)

    validation_status: CalendarValidationStatus = CalendarValidationStatus.VALID
    clarification_questions: List[str] = Field(default_factory=list)

    idempotency_key: str = ""

    def model_post_init(self, __context: Any) -> None:
        if not self.local_date and self.start_iso:
            try:
                self.local_date = self.start_iso.split("T")[0]
            except Exception:
                pass
        if not self.start_local and self.start_iso and "T" in self.start_iso:
            try:
                time_part = self.start_iso.split("T")[1]
                self.start_local = time_part[:5]
            except Exception:
                pass
        if not self.end_local and self.end_iso and "T" in self.end_iso:
            try:
                time_part = self.end_iso.split("T")[1]
                self.end_local = time_part[:5]
            except Exception:
                pass

        if not self.idempotency_key:
            # Deterministic idempotency hash based on invariant event properties
            att_emails = sorted([a.email.lower() for a in self.attendees if a.email])
            raw_key = f"{self.calendar_id}|{self.title.strip().lower()}|{self.start_iso}|{self.end_iso}|{','.join(att_emails)}"
            self.idempotency_key = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    def is_executable(self) -> bool:
        return self.validation_status == CalendarValidationStatus.VALID and len(self.clarification_questions) == 0
