"""
ZEYN_AI — Composition Schemas & Data Contracts (Phase 5)
Defines structured contracts, intent models, and execution reports for
cross-vertical composition spanning Calendar, Google Drive, and Gmail.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class CompoundWorkflowType(str, Enum):
    """Supported cross-vertical workflow types."""
    CALENDAR_AND_EMAIL = "CALENDAR_AND_EMAIL"
    DRIVE_UPLOAD_AND_SHARE = "DRIVE_UPLOAD_AND_SHARE"
    DRIVE_UPLOAD_AND_EMAIL = "DRIVE_UPLOAD_AND_EMAIL"
    DRIVE_DOWNLOAD_AND_EMAIL = "DRIVE_DOWNLOAD_AND_EMAIL"
    DRIVE_SHARE_AND_EMAIL = "DRIVE_SHARE_AND_EMAIL"
    DRIVE_AND_CALENDAR = "DRIVE_AND_CALENDAR"
    CALENDAR_DRIVE_AND_EMAIL = "CALENDAR_DRIVE_AND_EMAIL"
    UNKNOWN = "UNKNOWN"


class CompoundVerdict(str, Enum):
    """Final verdict states for composed workflows."""
    TRUE_COMPLETION = "TRUE_COMPLETION"
    HONEST_FAILURE = "HONEST_FAILURE"
    PARTIAL_FAILURE = "PARTIAL_FAILURE"
    CANCELLED = "CANCELLED"
    AUTHORIZATION_DENIED = "AUTHORIZATION_DENIED"
    ALREADY_EXECUTED = "ALREADY_EXECUTED"


class CompoundIntent(BaseModel):
    """Structured intent representing a multi-vertical operation."""
    workflow_type: CompoundWorkflowType
    raw_goal: str
    recipient_email: str = ""
    recipient_name: Optional[str] = None
    
    # Drive parameters
    file_name: str = ""
    file_path: Optional[str] = None
    resource_id: Optional[str] = None
    resource_type: str = "file"  # "file" or "folder"
    share_role: str = "viewer"  # "viewer", "commenter", "editor"
    parent_folder: str = "root"
    
    # Gmail parameters
    email_subject: Optional[str] = None
    email_body: Optional[str] = None
    
    # Calendar parameters
    meeting_title: Optional[str] = None
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    attendees: List[str] = Field(default_factory=list)
    location: Optional[str] = None
    
    # Parsing metadata
    ambiguous: bool = False
    ambiguity_reasons: List[str] = Field(default_factory=list)
    parameters: Dict[str, Any] = Field(default_factory=dict)


class CompoundApprovalToken(BaseModel):
    """
    Cryptographically signed approval token binding multi-vertical parameters.
    Upholds the invariant MODEL != AUTHORITY.
    """
    token_id: str
    task_id: str
    user_email: str
    decision: str = "APPROVED"  # "APPROVED" or "REJECTED"
    workflow_type: str
    file_name: Optional[str] = None
    resource_id: Optional[str] = None
    resource_type: Optional[str] = "file"
    recipient_email: Optional[str] = None
    meeting_title: Optional[str] = None
    idempotency_key: str
    signature: str
    issued_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class CompoundStepReport:
    """Per-stage execution report within a composed workflow."""
    step_name: str  # "CALENDAR_STAGE", "DRIVE_STAGE", "GMAIL_STAGE"
    action_type: str
    status: str     # "SUCCESS", "FAILED", "SKIPPED", "ROLLED_BACK"
    verified: bool
    resource_id: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)
    proof: Optional[Dict[str, Any]] = None


@dataclass
class CompoundExecutionReport:
    """
    Consolidated execution report for multi-workflow composition.
    Provides verifiable proof chains from all verticals involved.
    """
    task_id: str
    goal: str
    authorized_user: str
    workflow_type: str
    overall_success: bool
    overall_verdict: str  # From CompoundVerdict
    calendar_report: Optional[Any] = None
    drive_report: Optional[Any] = None
    gmail_report: Optional[Any] = None
    step_reports: List[CompoundStepReport] = field(default_factory=list)
    combined_proof_chain: List[Dict[str, Any]] = field(default_factory=list)
    idempotency_key: str = ""
    compensation_log: List[str] = field(default_factory=list)
    summary: str = ""
    simulated: bool = False
    executed_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
