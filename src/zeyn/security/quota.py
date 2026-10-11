"""
ZEYN_AI — Multi-User Quota Management & Tenant Isolation Subsystem.

Enforces strict per-tenant resource governance for Private Beta:
1. Per-user request rate limits (rolling 1-minute and 1-hour windows).
2. Per-user mutation quotas (emails sent, calendar events created, folders created).
3. Max concurrent execution bounds per tenant to prevent resource starvation.
4. Complete tenant quota isolation: User A's consumption never impacts User B.
"""

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import threading
from typing import Any, Deque, Dict, Optional


class QuotaExceededError(Exception):
    """Raised when a tenant exceeds their authorized resource or rate quota."""
    def __init__(self, tenant_email: str, quota_type: str, limit: int, retry_after_seconds: int = 60):
        self.tenant_email = tenant_email
        self.quota_type = quota_type
        self.limit = limit
        self.retry_after_seconds = retry_after_seconds
        super().__init__(
            f"QUOTA_EXCEEDED: Tenant '{tenant_email}' exceeded {quota_type} quota of {limit}. "
            f"Retry after {retry_after_seconds}s."
        )


@dataclass
class TenantQuotaConfig:
    """Configurable quota thresholds per tenant tier."""
    max_requests_per_minute: int = 30
    max_requests_per_hour: int = 300
    max_mutations_per_hour: int = 50
    max_concurrent_operations: int = 5


@dataclass
class TenantUsageBucket:
    """Tracks sliding-window timestamps for an isolated tenant."""
    request_timestamps: Deque[float] = field(default_factory=deque)
    mutation_timestamps: Deque[float] = field(default_factory=deque)
    active_operations: int = 0


class UserQuotaManager:
    """
    Thread-safe multi-tenant quota manager.
    Provides strict tenant isolation and rate-limiting enforcement.
    """
    _lock = threading.RLock()
    _tenant_buckets: Dict[str, TenantUsageBucket] = {}
    _custom_configs: Dict[str, TenantQuotaConfig] = {}
    _default_config = TenantQuotaConfig()

    @classmethod
    def set_tenant_config(cls, tenant_email: str, config: TenantQuotaConfig) -> None:
        """Sets custom quota limits for a specific tenant."""
        with cls._lock:
            cls._custom_configs[tenant_email.strip().lower()] = config

    @classmethod
    def get_tenant_config(cls, tenant_email: str) -> TenantQuotaConfig:
        with cls._lock:
            return cls._custom_configs.get(tenant_email.strip().lower(), cls._default_config)

    @classmethod
    def _get_or_create_bucket(cls, tenant_email: str) -> TenantUsageBucket:
        email_clean = tenant_email.strip().lower()
        if email_clean not in cls._tenant_buckets:
            cls._tenant_buckets[email_clean] = TenantUsageBucket()
        return cls._tenant_buckets[email_clean]

    @classmethod
    def check_and_record_request(cls, tenant_email: str) -> None:
        """
        Validates request rate limits against 1-minute and 1-hour sliding windows.
        Raises QuotaExceededError if limit is reached.
        """
        now = datetime.now(timezone.utc).timestamp()
        email_clean = tenant_email.strip().lower()

        with cls._lock:
            config = cls.get_tenant_config(email_clean)
            bucket = cls._get_or_create_bucket(email_clean)

            # Clean stale timestamps older than 1 hour (3600s)
            while bucket.request_timestamps and now - bucket.request_timestamps[0] > 3600:
                bucket.request_timestamps.popleft()

            # Check 1-minute window
            one_min_count = sum(1 for ts in bucket.request_timestamps if now - ts <= 60)
            if one_min_count >= config.max_requests_per_minute:
                raise QuotaExceededError(
                    tenant_email=email_clean,
                    quota_type="REQUESTS_PER_MINUTE",
                    limit=config.max_requests_per_minute,
                    retry_after_seconds=int(60 - (now - bucket.request_timestamps[-config.max_requests_per_minute])) + 1
                )

            # Check 1-hour window
            if len(bucket.request_timestamps) >= config.max_requests_per_hour:
                raise QuotaExceededError(
                    tenant_email=email_clean,
                    quota_type="REQUESTS_PER_HOUR",
                    limit=config.max_requests_per_hour,
                    retry_after_seconds=int(3600 - (now - bucket.request_timestamps[0])) + 1
                )

            # Record this request
            bucket.request_timestamps.append(now)

    @classmethod
    def check_and_record_mutation(cls, tenant_email: str) -> None:
        """
        Validates mutation quota (writes/dispatches) against 1-hour sliding window.
        Raises QuotaExceededError if limit is reached.
        """
        now = datetime.now(timezone.utc).timestamp()
        email_clean = tenant_email.strip().lower()

        with cls._lock:
            config = cls.get_tenant_config(email_clean)
            bucket = cls._get_or_create_bucket(email_clean)

            # Clean stale mutations older than 1 hour (3600s)
            while bucket.mutation_timestamps and now - bucket.mutation_timestamps[0] > 3600:
                bucket.mutation_timestamps.popleft()

            if len(bucket.mutation_timestamps) >= config.max_mutations_per_hour:
                raise QuotaExceededError(
                    tenant_email=email_clean,
                    quota_type="MUTATIONS_PER_HOUR",
                    limit=config.max_mutations_per_hour,
                    retry_after_seconds=int(3600 - (now - bucket.mutation_timestamps[0])) + 1
                )

            # Record this mutation
            bucket.mutation_timestamps.append(now)

    @classmethod
    def acquire_concurrency(cls, tenant_email: str) -> None:
        """Acquires a concurrency slot for active execution."""
        email_clean = tenant_email.strip().lower()
        with cls._lock:
            config = cls.get_tenant_config(email_clean)
            bucket = cls._get_or_create_bucket(email_clean)
            if bucket.active_operations >= config.max_concurrent_operations:
                raise QuotaExceededError(
                    tenant_email=email_clean,
                    quota_type="CONCURRENT_OPERATIONS",
                    limit=config.max_concurrent_operations,
                    retry_after_seconds=5
                )
            bucket.active_operations += 1

    @classmethod
    def release_concurrency(cls, tenant_email: str) -> None:
        """Releases a concurrency slot."""
        email_clean = tenant_email.strip().lower()
        with cls._lock:
            bucket = cls._get_or_create_bucket(email_clean)
            if bucket.active_operations > 0:
                bucket.active_operations -= 1

    @classmethod
    def get_tenant_status(cls, tenant_email: str) -> Dict[str, Any]:
        """Returns real-time usage metrics and remaining budget for a tenant."""
        now = datetime.now(timezone.utc).timestamp()
        email_clean = tenant_email.strip().lower()

        with cls._lock:
            config = cls.get_tenant_config(email_clean)
            bucket = cls._get_or_create_bucket(email_clean)

            # Calculate active counts
            reqs_1m = sum(1 for ts in bucket.request_timestamps if now - ts <= 60)
            reqs_1h = sum(1 for ts in bucket.request_timestamps if now - ts <= 3600)
            muts_1h = sum(1 for ts in bucket.mutation_timestamps if now - ts <= 3600)

            return {
                "tenant_email": email_clean,
                "requests_last_minute": reqs_1m,
                "requests_last_minute_limit": config.max_requests_per_minute,
                "requests_last_hour": reqs_1h,
                "requests_last_hour_limit": config.max_requests_per_hour,
                "mutations_last_hour": muts_1h,
                "mutations_last_hour_limit": config.max_mutations_per_hour,
                "active_concurrent_operations": bucket.active_operations,
                "max_concurrent_operations": config.max_concurrent_operations,
                "is_rate_limited": (
                    reqs_1m >= config.max_requests_per_minute
                    or reqs_1h >= config.max_requests_per_hour
                    or muts_1h >= config.max_mutations_per_hour
                )
            }

    @classmethod
    def reset_all(cls) -> None:
        """Resets all usage metrics across all tenants (for test isolation)."""
        with cls._lock:
            cls._tenant_buckets.clear()
            cls._custom_configs.clear()
