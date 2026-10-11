"""
ZEYN_AI Gmail Intelligence Blueprint v1.1 — Canonical Schemas
Defines the authoritative, typed intermediate representation for all email operations.
Guarantees execution code receives structured canonical contracts, not raw natural language.
"""

from datetime import datetime, timezone
from enum import Enum
import hashlib
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class EmailAction(str, Enum):
    SEND_EMAIL = "SEND_EMAIL"
    REPLY_EMAIL = "REPLY_EMAIL"
    FORWARD_EMAIL = "FORWARD_EMAIL"


class ResolutionStatus(str, Enum):
    RESOLVED = "RESOLVED"
    AMBIGUOUS = "AMBIGUOUS"
    UNRESOLVED = "UNRESOLVED"
    INVALID = "INVALID"


class AuthorizationStatus(str, Enum):
    AUTHORIZED = "AUTHORIZED"
    PENDING_APPROVAL = "PENDING_APPROVAL"
    BLOCKED = "BLOCKED"


class ResolvedRecipient(BaseModel):
    """Normalized recipient entity with source tracking and ambiguity state."""
    display_name: str
    email: str
    resolution_status: ResolutionStatus = ResolutionStatus.RESOLVED
    resolution_source: str = "USER_CONTACTS"  # USER_CONTACTS, EXPLICIT_INPUT, ALIAS_MAP
    authorization_status: AuthorizationStatus = AuthorizationStatus.AUTHORIZED
    mailbox_verification_status: str = "UNVERIFIED"  # UNVERIFIED, AUTHORIZED, EXECUTED, VERIFIED
    candidate_matches: List[Dict[str, str]] = Field(default_factory=list)


class BodyFormat(str, Enum):
    PLAIN_TEXT = "plain_text"
    HTML = "html"


class EmailBody(BaseModel):
    """Canonical email body representation."""
    format: BodyFormat = BodyFormat.PLAIN_TEXT
    content: str


class ScheduleType(str, Enum):
    IMMEDIATE = "IMMEDIATE"
    SCHEDULED = "SCHEDULED"
    CONDITIONAL = "CONDITIONAL"
    RECURRING = "RECURRING"


class EmailSchedule(BaseModel):
    """Deterministic scheduling representation."""
    type: ScheduleType = ScheduleType.IMMEDIATE
    datetime: Optional[str] = None  # ISO-8601 string (e.g. 2026-10-04T10:00:00+05:30)
    timezone: str = "Asia/Kolkata"
    condition: Optional[str] = None
    frequency: Optional[str] = None
    day: Optional[str] = None
    time: Optional[str] = None


from src.zeyn.core.temporal.schema import TemporalAnchor


class ResolvedAttachment(BaseModel):
    """Normalized attachment with path resolution and ambiguity tracking."""
    original_query: str
    filename: str
    file_path: Optional[str] = None
    resolution_status: ResolutionStatus = ResolutionStatus.RESOLVED
    mime_type: str = "application/octet-stream"
    candidate_files: List[str] = Field(default_factory=list)


class EmailTone(str, Enum):
    CASUAL = "CASUAL"
    FRIENDLY = "FRIENDLY"
    PROFESSIONAL = "PROFESSIONAL"
    FORMAL = "FORMAL"
    URGENT = "URGENT"
    APOLOGETIC = "APOLOGETIC"
    THANKFUL = "THANKFUL"
    REQUEST = "REQUEST"
    FOLLOW_UP = "FOLLOW_UP"


class EmailPriority(str, Enum):
    NORMAL = "NORMAL"
    HIGH = "HIGH"
    LOW = "LOW"


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class RiskAssessment(BaseModel):
    risk_level: RiskLevel = RiskLevel.LOW
    requires_approval: bool = False
    risk_factors: List[str] = Field(default_factory=list)
    summary: str = "Low risk routine dispatch commanded by user."


class ValidationStatus(str, Enum):
    VALID = "VALID"
    WAITING_FOR_USER = "WAITING_FOR_USER"
    INVALID = "INVALID"
    WAITING_FOR_CONDITION = "WAITING_FOR_CONDITION"


class CanonicalEmailContract(BaseModel):
    """
    Authoritative Canonical Email Object produced by Gmail Intelligence Blueprint v1.1.
    Execution and verification interact strictly with this object.
    """
    contract_id: str
    action: EmailAction = EmailAction.SEND_EMAIL
    sender: ResolvedRecipient
    recipient: ResolvedRecipient
    subject: str
    body: EmailBody
    schedule: EmailSchedule = Field(default_factory=EmailSchedule)
    send_schedule: Optional[EmailSchedule] = None
    temporal_anchor: Optional[TemporalAnchor] = None
    content_temporal_references: List[TemporalAnchor] = Field(default_factory=list)
    attachments: List[ResolvedAttachment] = Field(default_factory=list)
    tone: EmailTone = EmailTone.PROFESSIONAL
    priority: EmailPriority = EmailPriority.NORMAL
    risk_assessment: RiskAssessment = Field(default_factory=RiskAssessment)
    requires_human_approval: bool = False
    validation_status: ValidationStatus = ValidationStatus.VALID
    clarification_questions: List[str] = Field(default_factory=list)
    composed_context: Optional[Any] = None
    raw_goal: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def model_post_init(self, __context: Any) -> None:
        if self.send_schedule is None:
            self.send_schedule = self.schedule
        elif self.schedule is None:
            self.schedule = self.send_schedule

    def compute_payload_hash(self) -> str:
        """Deterministic SHA-256 fingerprint for tamper detection and token authorization."""
        content_key = (
            f"{self.contract_id}:{self.sender.email}:{self.recipient.email}:"
            f"{self.subject.strip()}:{self.body.content.strip()}:"
            f"{self.schedule.type.value}:{self.schedule.datetime or ''}"
        )
        return hashlib.sha256(content_key.encode("utf-8")).hexdigest()
