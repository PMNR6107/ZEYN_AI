"""
ZEYN_AI Grounding Engine — Validator
Enforces that contracts are grounded in reality and user intent before review or dispatch.
"""

from typing import List, Optional, Tuple
from src.zeyn.core.grounding.ledger import GroundingLedger, GroundingSource


class GroundingValidator:
    """
    Validates factual integrity and flags missing or ungrounded fields.
    """

    @classmethod
    def validate_calendar_grounding(
        cls,
        ledger: GroundingLedger,
        has_time: bool,
        has_date: bool,
        raw_goal: str,
    ) -> Tuple[bool, List[str]]:
        """
        Validates calendar action grounding.
        Returns: (is_valid, list_of_clarifications_or_errors)
        """
        issues: List[str] = []

        if not has_date:
            issues.append("What date would you like to schedule this event for?")

        if not has_time:
            issues.append("What time of day should this event start? (e.g. 10:00 AM)")

        # Verify no ungrounded inferences
        if ledger.has_unverified_inferences():
            for name, entry in ledger.entries.items():
                if entry.source == GroundingSource.INFERRED:
                    issues.append(f"Field '{name}' was inferred rather than explicitly provided or resolved.")

        return len(issues) == 0, issues
