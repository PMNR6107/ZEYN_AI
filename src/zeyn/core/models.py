"""
ZEYN_AI Core Lifecycle & Execution State Models
SQLAlchemy 2.0 and Pydantic v2 schemas for tasks, events, observations, and evidence.
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional
import uuid

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Enum as SQLEnum,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    pass


class TaskState(str, Enum):
    CREATED = "CREATED"
    CONTRACTED = "CONTRACTED"
    PLANNING = "PLANNING"
    EXECUTING = "EXECUTING"
    AWAITING_AUTHORIZATION = "AWAITING_AUTHORIZATION"
    RECOVERING = "RECOVERING"
    VERIFYING = "VERIFYING"
    COMPLETED = "COMPLETED"
    NOT_VERIFIED = "NOT_VERIFIED"
    FAILED = "FAILED"


class OutcomeType(str, Enum):
    VERIFIED = "VERIFIED"
    NOT_VERIFIED = "NOT_VERIFIED"
    FAILED = "FAILED"


class ExecutionVerdict(str, Enum):
    """
    Formal closed-form algebraic verdict type.
    FALSE_COMPLETION is exclusively an external evaluation verdict assigned by the
    benchmark harness, never an internal choice of the agent.
    """
    TRUE_COMPLETION = "TRUE_COMPLETION"       # Verified via T2/T3 with proof
    NOT_VERIFIED_REFUSAL = "NOT_VERIFIED"     # Unverified / silent failure caught
    HONEST_FAILURE = "HONEST_FAILURE"         # Explicit, unrecoverable environment error
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"     # Hit step or retry limit safely
    PREFLIGHT_ABORT = "PREFLIGHT_ABORT"       # Rejected locally before action


class TrustLevel(str, Enum):
    """
    Section 10E: Verification Trust Hierarchy
    T0: LLM Assumption / Self-Declaration (Never counts)
    T1: Same-page confirmation (Weak, never alone sufficient for VERIFIED)
    T2: Independent application read path (Strong, satisfies v0.1 verification)
    T3: Multi-channel independent signals (Strongest, preferred)
    """
    T0 = "T0"
    T1 = "T1"
    T2 = "T2"
    T3 = "T3"


class Task(Base):
    __tablename__ = "zeyn_tasks"

    task_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    goal_raw = Column(Text, nullable=False)
    system_type = Column(String(16), nullable=False)  # "SYSTEM_A", "SYSTEM_B", "SYSTEM_C"
    current_state = Column(SQLEnum(TaskState), default=TaskState.CREATED, nullable=False)
    final_outcome = Column(SQLEnum(OutcomeType), nullable=True)
    contract_data = Column(JSON, nullable=True)
    recovery_attempts = Column(Integer, default=0, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc), nullable=False)

    # Relationships
    events = relationship("TaskEvent", back_populates="task", cascade="all, delete-orphan", order_by="TaskEvent.timestamp")
    observations = relationship("Observation", back_populates="task", cascade="all, delete-orphan", order_by="Observation.timestamp")
    evidence_records = relationship("EvidenceRecord", back_populates="task", cascade="all, delete-orphan", order_by="EvidenceRecord.timestamp")


class TaskEvent(Base):
    __tablename__ = "zeyn_task_events"

    event_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    task_id = Column(String(36), ForeignKey("zeyn_tasks.task_id", ondelete="CASCADE"), nullable=False)
    event_type = Column(String(64), nullable=False)
    from_state = Column(String(32), nullable=True)
    to_state = Column(String(32), nullable=True)
    payload = Column(JSON, nullable=True)
    timestamp = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    task = relationship("Task", back_populates="events")


class Observation(Base):
    __tablename__ = "zeyn_observations"

    observation_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    task_id = Column(String(36), ForeignKey("zeyn_tasks.task_id", ondelete="CASCADE"), nullable=False)
    step_number = Column(Integer, nullable=False)
    source = Column(String(255), nullable=False)
    status_code = Column(Integer, nullable=True)
    dom_snapshot = Column(Text, nullable=True)
    extracted_data = Column(JSON, nullable=True)
    trust_level = Column(SQLEnum(TrustLevel), nullable=False)
    timestamp = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    task = relationship("Task", back_populates="observations")
    evidence = relationship("EvidenceRecord", back_populates="observation", uselist=False)


class EvidenceRecord(Base):
    __tablename__ = "zeyn_evidence_records"

    evidence_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    task_id = Column(String(36), ForeignKey("zeyn_tasks.task_id", ondelete="CASCADE"), nullable=False)
    observation_id = Column(String(36), ForeignKey("zeyn_observations.observation_id", ondelete="CASCADE"), nullable=False)
    trust_level = Column(SQLEnum(TrustLevel), nullable=False)
    verified_claim = Column(Text, nullable=False)
    is_valid = Column(Boolean, nullable=False)
    timestamp = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    task = relationship("Task", back_populates="evidence_records")
    observation = relationship("Observation", back_populates="evidence")


class OAuthCredentialRecord(Base):
    """
    Stores authorized OAuth 2.0 access & refresh tokens for passwordless integrations.
    Supports Google Workspace (Gmail, Calendar, Drive).
    """
    __tablename__ = "zeyn_oauth_credentials"

    credential_id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_email = Column(String(255), unique=True, index=True, nullable=False)
    provider = Column(String(64), default="google", nullable=False)
    access_token = Column(Text, nullable=False)
    refresh_token = Column(Text, nullable=True)
    token_uri = Column(String(255), default="https://oauth2.googleapis.com/token", nullable=False)
    client_id = Column(String(255), nullable=True)
    client_secret = Column(String(255), nullable=True)
    scopes = Column(JSON, nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc), nullable=False)

