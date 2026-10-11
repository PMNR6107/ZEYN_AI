"""
ZEYN_AI V0.4 Learning Recovery Policy
Implements adaptive recovery strategy selection using the Wilson score lower bound.

Section 6:
Confidence method pinned:
Use Wilson score lower bound at alpha = 0.05 to rank candidate strategies.
A strategy may only be preferred over the fixed baseline strategy if:
  (a) it has at least N_MIN = 10 verified observations for that context_fingerprint, AND
  (b) its Wilson lower bound exceeds the baseline strategy's Wilson lower bound.
Otherwise, falls back to the existing fixed baseline recovery strategy.
"""

import math
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.zeyn.learning.memory import ExperienceMemoryStore


def wilson_lower_bound(successes: int, total: int, z: float = 1.95996) -> float:
    """
    Computes the Wilson score interval lower bound at alpha = 0.05 (z = 1.95996).
    Formula:
      (p + z^2 / (2n) - z * sqrt((p(1 - p) + z^2 / (4n)) / n)) / (1 + z^2 / n)
    """
    if total <= 0:
        return 0.0
    p = successes / total
    numerator = p + (z * z) / (2.0 * total) - z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    denominator = 1.0 + (z * z) / total
    return max(0.0, numerator / denominator)


class StrategyEvaluation(BaseModel):
    strategy_name: str
    total_observations: int
    verified_successes: int
    raw_success_rate: float
    wilson_lower: float


class StrategyRecommendation(BaseModel):
    recommended_strategy: str
    is_fallback: bool
    fallback_reason: Optional[str] = None
    baseline_strategy: str
    baseline_wilson_lower: float
    candidate_wilson_lower: float
    evaluations: Dict[str, StrategyEvaluation] = Field(default_factory=dict)


class LearningRecoveryPolicy:
    """
    Evaluates historical recovery experiences and selects optimal recovery strategies
    using rigorous statistical confidence thresholds.
    """

    DEFAULT_N_MIN: int = 10
    Z_ALPHA_005: float = 1.95996  # Two-sided 95% confidence (alpha = 0.05)

    def __init__(self, n_min: int = DEFAULT_N_MIN):
        self.n_min = n_min

    def evaluate_and_select(
        self,
        context_fingerprint: str,
        model_id: str,
        baseline_strategy: str,
        memory_store: ExperienceMemoryStore,
        snapshot_id: Optional[str] = None
    ) -> StrategyRecommendation:
        """
        Selects a recovery strategy for the given context fingerprint and model_id.
        Enforces:
        1. Model Isolation: Only examines experiences matching model_id.
        2. Strict verification requirement: Only verification_result == 'VERIFIED' counts as success.
        3. Statistical gate: Candidate must have >= N_MIN observations AND higher Wilson lower bound than baseline.
        """
        experiences = memory_store.get_experiences_for_context(
            context_fingerprint=context_fingerprint,
            model_id=model_id,
            snapshot_id=snapshot_id
        )

        if not experiences:
            return StrategyRecommendation(
                recommended_strategy=baseline_strategy,
                is_fallback=True,
                fallback_reason=f"No historical experience records for context fingerprint '{context_fingerprint}'",
                baseline_strategy=baseline_strategy,
                baseline_wilson_lower=0.0,
                candidate_wilson_lower=0.0,
                evaluations={}
            )

        # Group observations by strategy
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for exp in experiences:
            strat = exp["recovery_strategy"]
            grouped.setdefault(strat, []).append(exp)

        evaluations: Dict[str, StrategyEvaluation] = {}
        for strat, records in grouped.items():
            tot = len(records)
            # CRITICAL: Only independent T2 verification == 'VERIFIED' counts as success!
            succ = sum(1 for r in records if str(r.get("verification_result", "")).upper() == "VERIFIED")
            w_lower = wilson_lower_bound(succ, tot, self.Z_ALPHA_005)
            evaluations[strat] = StrategyEvaluation(
                strategy_name=strat,
                total_observations=tot,
                verified_successes=succ,
                raw_success_rate=succ / tot if tot > 0 else 0.0,
                wilson_lower=round(w_lower, 4)
            )

        # Baseline evaluation
        baseline_eval = evaluations.get(baseline_strategy)
        baseline_wilson = baseline_eval.wilson_lower if baseline_eval else 0.0

        # Evaluate candidate strategies (non-baseline strategies)
        best_candidate: Optional[str] = None
        best_candidate_wilson: float = -1.0

        for strat, eval_obj in evaluations.items():
            if strat == baseline_strategy:
                continue

            # Condition (a): At least N_MIN verified observations
            if eval_obj.total_observations < self.n_min:
                continue

            # Condition (b): Wilson lower bound strictly exceeds baseline's Wilson lower bound
            if eval_obj.wilson_lower > baseline_wilson:
                if eval_obj.wilson_lower > best_candidate_wilson:
                    best_candidate = strat
                    best_candidate_wilson = eval_obj.wilson_lower

        if best_candidate is not None:
            return StrategyRecommendation(
                recommended_strategy=best_candidate,
                is_fallback=False,
                fallback_reason=None,
                baseline_strategy=baseline_strategy,
                baseline_wilson_lower=baseline_wilson,
                candidate_wilson_lower=best_candidate_wilson,
                evaluations=evaluations
            )

        # Fallback to baseline
        fallback_reason = "No candidate strategy met both N_MIN >= 10 and Wilson lower bound > baseline"
        if not baseline_eval:
            fallback_reason += " (baseline has 0 prior observations)"
        elif baseline_eval.total_observations < self.n_min:
            fallback_reason += f" (baseline has {baseline_eval.total_observations} observations)"

        return StrategyRecommendation(
            recommended_strategy=baseline_strategy,
            is_fallback=True,
            fallback_reason=fallback_reason,
            baseline_strategy=baseline_strategy,
            baseline_wilson_lower=baseline_wilson,
            candidate_wilson_lower=0.0,
            evaluations=evaluations
        )
