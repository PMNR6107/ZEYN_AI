"""
ZEYN_AI Core Entity Engine
Canonical cross-workflow entity and contact resolution.
"""

from src.zeyn.core.entities.models import (
    EntityAuthorizationStatus,
    EntityResolutionStatus,
    ResolvedEntity,
)
from src.zeyn.core.entities.resolver import EntityResolver

__all__ = [
    "EntityAuthorizationStatus",
    "EntityResolutionStatus",
    "ResolvedEntity",
    "EntityResolver",
]
