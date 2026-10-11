"""
ZEYN_AI — Bounded Retry Engine with Jittered Exponential Backoff
Milestone: Priority #5 — Reliability & Long-Running Execution

Enforces:
1. INVIOLABLE GLOBAL RECOVERY BUDGET: Max 3 retries per task.
2. CIRCUIT BREAKING: Permanent policy or verification errors halt immediately with zero wasted retries.
3. JITTERED BACKOFF: Exponential delay with randomized jitter avoids thundering herds.
"""

from enum import Enum
import math
import random
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class FailureNature(str, Enum):
    TRANSIENT_NETWORK = "TRANSIENT_NETWORK"
    RATE_LIMITED = "RATE_LIMITED"
    SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"
    FILE_CONTENTION = "FILE_CONTENTION"
    PERMANENT_POLICY_DENIED = "PERMANENT_POLICY_DENIED"
    SECURITY_INJECTION = "SECURITY_INJECTION"
    INVALID_SCHEMA = "INVALID_SCHEMA"
    ALREADY_COMMITTED = "ALREADY_COMMITTED"
    UNKNOWN = "UNKNOWN"


class RetryDecision(BaseModel):
    should_retry: bool
    nature: FailureNature
    attempt: int
    budget_remaining: int
    delay_seconds: float
    rationale: str


class BoundedRetryPolicy:
    """
    Evaluates execution failures, calculates backoff intervals, and enforces the recovery budget.
    """

    MAX_RETRIES = 3
    BASE_DELAY_SECONDS = 0.5
    MAX_DELAY_SECONDS = 5.0

    @classmethod
    def classify_error(cls, error_msg: str, status_code: Optional[int] = None) -> FailureNature:
        clean = (error_msg or "").lower()

        if "security" in clean or "injection" in clean or "unauthorized recipient" in clean:
            return FailureNature.SECURITY_INJECTION
        if "authorization" in clean or "duration exceeds" in clean or "forbidden" in clean:
            return FailureNature.PERMANENT_POLICY_DENIED
        if "schema validation" in clean or "invalid parameters" in clean:
            return FailureNature.INVALID_SCHEMA
        if "already exists" in clean or "already committed" in clean:
            return FailureNature.ALREADY_COMMITTED
        
        if status_code == 429 or "rate limit" in clean or "too many requests" in clean:
            return FailureNature.RATE_LIMITED
        if status_code in (502, 503, 504) or "service unavailable" in clean or "bad gateway" in clean:
            return FailureNature.SERVICE_UNAVAILABLE
        if "timeout" in clean or "connection reset" in clean or "network" in clean:
            return FailureNature.TRANSIENT_NETWORK
        if "locked" in clean or "file contention" in clean or "permission denied" in clean:
            return FailureNature.FILE_CONTENTION

        return FailureNature.UNKNOWN

    @classmethod
    def evaluate(
        cls,
        current_attempts: int,
        error_msg: str,
        status_code: Optional[int] = None,
    ) -> RetryDecision:
        """
        Determines if a failed step is eligible for retry and computes delay.
        """
        nature = cls.classify_error(error_msg, status_code)
        budget_remaining = max(0, cls.MAX_RETRIES - current_attempts)

        # 1. Unrecoverable failures halt immediately
        if nature in [
            FailureNature.SECURITY_INJECTION,
            FailureNature.PERMANENT_POLICY_DENIED,
            FailureNature.INVALID_SCHEMA,
        ]:
            return RetryDecision(
                should_retry=False,
                nature=nature,
                attempt=current_attempts,
                budget_remaining=budget_remaining,
                delay_seconds=0.0,
                rationale=f"Permanent violation ({nature.value}). Immediate halt enforced to protect system integrity.",
            )

        # 2. Already committed is an idempotent success
        if nature == FailureNature.ALREADY_COMMITTED:
            return RetryDecision(
                should_retry=False,
                nature=nature,
                attempt=current_attempts,
                budget_remaining=budget_remaining,
                delay_seconds=0.0,
                rationale="State probe revealed prior attempt committed. Resubmission prevented.",
            )

        # 3. Check remaining budget
        if budget_remaining <= 0:
            return RetryDecision(
                should_retry=False,
                nature=nature,
                attempt=current_attempts,
                budget_remaining=0,
                delay_seconds=0.0,
                rationale=f"Inviolable recovery budget of {cls.MAX_RETRIES} attempts exhausted.",
            )

        # 4. Compute jittered exponential backoff
        # Delay = min(MAX, BASE * 2^(attempt-1)) + jitter
        exp_factor = 2 ** max(0, current_attempts)
        raw_delay = min(cls.MAX_DELAY_SECONDS, cls.BASE_DELAY_SECONDS * exp_factor)
        jitter = random.uniform(0.05, 0.25)
        total_delay = round(raw_delay + jitter, 3)

        return RetryDecision(
            should_retry=True,
            nature=nature,
            attempt=current_attempts + 1,
            budget_remaining=budget_remaining - 1,
            delay_seconds=total_delay,
            rationale=f"Recoverable transient fault ({nature.value}). Retrying with {total_delay}s backoff.",
        )
