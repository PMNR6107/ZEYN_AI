"""
ZEYN_AI Core Entity Engine — Models
Defines normalized entity representation, resolution status, and authorization boundaries.
"""

from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class EntityResolutionStatus(str, Enum):
    RESOLVED = "RESOLVED"
    AMBIGUOUS = "AMBIGUOUS"
    UNRESOLVED = "UNRESOLVED"


class EntityAuthorizationStatus(str, Enum):
    AUTHORIZED = "AUTHORIZED"
    BLOCKED = "BLOCKED"
    PENDING_REVIEW = "PENDING_REVIEW"


class ResolvedEntity(BaseModel):
    """
    Normalized person/contact/attendee entity with provenance and disambiguation state.
    """
    display_name: str
    email: str
    role: Optional[str] = None
    resolution_status: EntityResolutionStatus = EntityResolutionStatus.RESOLVED
    resolution_source: str = "VERIFIED_DIRECTORY"  # VERIFIED_DIRECTORY, EXPLICIT_INPUT, ALIAS_MAP
    authorization_status: EntityAuthorizationStatus = EntityAuthorizationStatus.AUTHORIZED
    candidate_matches: List[Dict[str, str]] = Field(default_factory=list)
    clarification_question: Optional[str] = None
