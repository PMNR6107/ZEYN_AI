"""
ZEYN_AI Grounding Engine — Provenance Ledger
Enforces the fundamental architectural principle: INFERENCE != FACT.
Tracks the explicit source, mathematical derivation, or policy default for every field in an execution contract.
"""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class GroundingSource(str, Enum):
    USER_EXPLICIT = "USER_EXPLICIT"            # Directly supplied in the prompt
    CALCULATED_TEMPORAL = "CALCULATED_TEMPORAL"  # Mathematically resolved from clock + phrase
    VERIFIED_DIRECTORY = "VERIFIED_DIRECTORY"    # Looked up in authorized contact directory
    SYSTEM_POLICY_DEFAULT = "SYSTEM_POLICY_DEFAULT"  # Documented fallback (e.g. 30 min duration)
    INFERRED = "INFERRED"                        # Model guess (must be flagged/audited)


class GroundingEntry(BaseModel):
    """Provenance record for a single contract field."""
    field_name: str
    value: Any
    source: GroundingSource
    raw_snippet: Optional[str] = None
    derivation_notes: Optional[str] = None


class GroundingLedger(BaseModel):
    """
    Complete audit trail of all factual grounding across an action.
    Guarantees zero silent hallucination.
    """
    entries: Dict[str, GroundingEntry] = Field(default_factory=dict)

    def record(
        self,
        field_name: str,
        value: Any,
        source: GroundingSource,
        raw_snippet: Optional[str] = None,
        derivation_notes: Optional[str] = None,
    ) -> None:
        self.entries[field_name] = GroundingEntry(
            field_name=field_name,
            value=value,
            source=source,
            raw_snippet=raw_snippet,
            derivation_notes=derivation_notes,
        )

    def get_entry(self, field_name: str) -> Optional[GroundingEntry]:
        return self.entries.get(field_name)

    def has_unverified_inferences(self) -> bool:
        return any(e.source == GroundingSource.INFERRED for e in self.entries.values())
