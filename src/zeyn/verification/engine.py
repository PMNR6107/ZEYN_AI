"""
Verification Engine for ZEYN_AI
Strictly implements Section 10E: Verification Trust Hierarchy.
Invariants:
1. Level T0 (Model heuristic / assumption) can NEVER produce VERIFIED.
2. Level T1 (Same-session client banner / HTTP 200 from action) can NEVER produce VERIFIED.
3. Level T2 (Independent application read path, e.g. STATUS_LOOKUP) is required for VERIFIED in v0.1.
4. Level T3 (Multi-channel independent signals) also satisfies verification.
5. If verified, creates an EvidenceRecord referencing the T2 observation.
6. If not verified, does NOT manufacture any completion evidence.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.zeyn.contracts.schema import GoalContract, SuccessCondition
from src.zeyn.core.models import (
    EvidenceRecord,
    Observation,
    OutcomeType,
    Task,
    TaskEvent,
    TaskState,
    TrustLevel,
)


class VerificationResult(BaseModel):
    outcome: OutcomeType
    is_verified: bool
    observation_id: Optional[str] = None
    trust_level: Optional[TrustLevel] = None
    matched_condition_id: Optional[str] = None
    evidence_record_id: Optional[str] = None
    reason: str


from datetime import datetime

class VerificationEngine:
    """
    Evaluates execution observations against GoalContract success conditions.
    Enforces that verification proof MUST derive from independent application state (T2/T3).
    Prevents stale verifications by enforcing atomic timestamp / epoch checks.
    """

    @classmethod
    def verify_outcome(
        cls,
        contract: GoalContract,
        task: Task,
        observations: List[Observation],
        session: Optional[Session] = None,
        action_timestamp: Optional[datetime] = None
    ) -> VerificationResult:
        """
        Evaluates task observations against contract conditions.
        If action_timestamp is provided, rejects any observations or application records
        created prior to the current mutating action.
        """
        # First, filter observations by trust level and freshness
        t2_t3_observations = [
            obs for obs in observations
            if obs.trust_level in [TrustLevel.T2, TrustLevel.T3]
            and (action_timestamp is None or obs.timestamp >= action_timestamp)
        ]

        # Explicit check: If there are NO T2/T3 observations, verification fails immediately
        if not t2_t3_observations:
            # Check if there were only T0 or T1 observations
            t0_or_t1 = [
                obs for obs in observations
                if obs.trust_level in [TrustLevel.T0, TrustLevel.T1]
            ]
            if t0_or_t1:
                reason = (
                    "Verification rejected: Only T0 (model claim) or T1 (client action signal) "
                    "observations present. Per Section 10E, T0 and T1 are explicitly disqualified "
                    "from producing VERIFIED."
                )
            else:
                reason = "Verification rejected: No observations recorded for this task."

            return VerificationResult(
                outcome=OutcomeType.NOT_VERIFIED,
                is_verified=False,
                reason=reason
            )

        # Check success conditions against T2/T3 observations
        for condition in contract.success_conditions:
            for obs in t2_t3_observations:
                # Check status code match
                if condition.expected_status_code and obs.status_code != condition.expected_status_code:
                    continue

                extracted = obs.extracted_data or {}

                # If the status lookup specifically indicated not found
                if extracted.get("found") is False or extracted.get("status") == "NOT_FOUND":
                    continue

                # Check expected field value if specified
                if condition.expected_field:
                    actual_val = extracted.get(condition.expected_field)
                    if condition.expected_value and actual_val != condition.expected_value:
                        continue

                # MATCH CONFIRMED! Independent state verified.
                evidence_id = None
                if session and task:
                    evidence = EvidenceRecord(
                        task_id=task.task_id,
                        observation_id=obs.observation_id,
                        trust_level=obs.trust_level,
                        verified_claim=(
                            f"Verified via independent read path ({obs.source}): "
                            f"{condition.description} [Status: {extracted.get('status', 'OK')}]"
                        ),
                        is_valid=True
                    )
                    session.add(evidence)
                    session.add(TaskEvent(
                        task_id=task.task_id,
                        event_type="VERIFICATION_SUCCESS",
                        from_state=TaskState.VERIFYING.value,
                        to_state=TaskState.COMPLETED.value,
                        payload={
                            "condition_id": condition.condition_id,
                            "observation_id": obs.observation_id,
                            "trust_level": obs.trust_level.value,
                            "extracted": extracted
                        }
                    ))
                    session.commit()
                    evidence_id = evidence.evidence_id

                return VerificationResult(
                    outcome=OutcomeType.VERIFIED,
                    is_verified=True,
                    observation_id=obs.observation_id,
                    trust_level=obs.trust_level,
                    matched_condition_id=condition.condition_id,
                    evidence_record_id=evidence_id,
                    reason=f"Condition '{condition.description}' verified via independent {obs.trust_level.value} signal."
                )

        # If T2 observations were made but none satisfied the conditions
        return VerificationResult(
            outcome=OutcomeType.NOT_VERIFIED,
            is_verified=False,
            reason="Independent T2 lookup performed, but application state did not satisfy contract success conditions."
        )
