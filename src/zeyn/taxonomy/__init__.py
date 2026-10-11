"""
ZEYN_AI Failure Taxonomy & Composition Engine (V0.2)
Defines the 4 failure categories, granular mistake types, and L1-L6 composition levels.
"""

from src.zeyn.taxonomy.failure_types import (
    FailureCategory,
    MistakeType,
    CATEGORY_MISTAKE_MAP,
    TAXONOMY_REGISTRY,
)
from src.zeyn.taxonomy.composition import (
    FailureCompositionLevel,
    FaultStepPlan,
    FaultCascadeController,
)

__all__ = [
    "FailureCategory",
    "MistakeType",
    "CATEGORY_MISTAKE_MAP",
    "TAXONOMY_REGISTRY",
    "FailureCompositionLevel",
    "FaultStepPlan",
    "FaultCascadeController",
]
