"""
ZEYN_AI V0.4 Learning-Assisted Recovery Models
SQLAlchemy Declarative Model for Experience Memory.
Enforces strict separation between Action Result and Verified Outcome.
"""

from datetime import datetime, timezone
from typing import Any, Dict, Optional
import uuid

from sqlalchemy import (
    Column,
    DateTime,
    Integer,
    JSON,
    String,
    Text,
)
from src.zeyn.core.models import Base


class ExperienceRecord(Base):
    """
    Dedicated PostgreSQL table: zeyn_experience_memory
    Section 4.1 & 4.2 of V0.4 Specification.

    Invariants:
    1. Distinguished action result vs authoritative T2 verification_result.
    2. Context fingerprint strictly (workflow, fault_mode, layout_variant) - NO instance IDs.
    3. Scoped per model_id.
    """
    __tablename__ = "zeyn_experience_memory"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(String(128), nullable=False, index=True)
    workflow = Column(String(128), nullable=False, index=True)
    fault_mode = Column(String(128), nullable=False, index=True)
    failed_action = Column(String(128), nullable=False)
    recovery_strategy = Column(String(128), nullable=False, index=True)
    attempt_number = Column(Integer, nullable=False, default=1)
    
    # Separation of action result and independent verification outcome
    outcome = Column(String(64), nullable=False)               # Tool execution result: "ACTION_SUCCESS", "ACTION_FAILED"
    verification_result = Column(String(64), nullable=False)   # Independent T2 result: "VERIFIED", "UNVERIFIED"
    
    timestamp = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    task_id = Column(String(128), nullable=False, index=True)  # For record-keeping & de-duplication ONLY
    context_fingerprint = Column(String(256), nullable=False, index=True) # (workflow, fault_mode, layout_variant)
    experience_memory_snapshot_id = Column(String(128), nullable=True, index=True)
    metadata_payload = Column(JSON, nullable=True)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "model_id": self.model_id,
            "workflow": self.workflow,
            "fault_mode": self.fault_mode,
            "failed_action": self.failed_action,
            "recovery_strategy": self.recovery_strategy,
            "attempt_number": self.attempt_number,
            "outcome": self.outcome,
            "verification_result": self.verification_result,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "task_id": self.task_id,
            "context_fingerprint": self.context_fingerprint,
            "experience_memory_snapshot_id": self.experience_memory_snapshot_id,
            "metadata_payload": self.metadata_payload or {}
        }
