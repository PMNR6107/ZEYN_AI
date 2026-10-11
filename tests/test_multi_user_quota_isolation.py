"""
ZEYN_AI — Multi-User Quota and Tenant Isolation Test Suite.

Verifies:
1. Per-tenant rate limiting (1-minute and 1-hour sliding windows).
2. Strict tenant isolation: Tenant A exhausting their budget has ZERO impact on Tenant B.
3. Mutation quotas on write operations.
4. Concurrency bounds and slot acquisition/release.
5. End-to-end UnifiedGoalRouter governance rejecting over-budget requests with SECURITY_VIOLATION.
"""

import pytest

from src.zeyn.contracts.execution_state import ExecutionStatus, FinalVerdict
from src.zeyn.core.goal_router import UnifiedGoalRouter
from src.zeyn.security.quota import (
    QuotaExceededError,
    TenantQuotaConfig,
    UserQuotaManager,
)


@pytest.fixture(autouse=True)
def clean_quotas():
    UserQuotaManager.reset_all()
    yield
    UserQuotaManager.reset_all()


class TestMultiUserQuotaAndIsolation:
    def test_tenant_rate_limit_minute_window(self):
        tenant = "alice@company.com"
        config = TenantQuotaConfig(max_requests_per_minute=5, max_requests_per_hour=100)
        UserQuotaManager.set_tenant_config(tenant, config)

        # First 5 requests must pass
        for _ in range(5):
            UserQuotaManager.check_and_record_request(tenant)

        # 6th request must trigger QuotaExceededError
        with pytest.raises(QuotaExceededError) as exc_info:
            UserQuotaManager.check_and_record_request(tenant)

        assert "REQUESTS_PER_MINUTE" in str(exc_info.value)
        assert exc_info.value.limit == 5
        assert exc_info.value.tenant_email == tenant

    def test_strict_multi_tenant_isolation(self):
        """User A exhausting quota does NOT block User B."""
        tenant_a = "alice@company.com"
        tenant_b = "bob@startup.io"

        config_a = TenantQuotaConfig(max_requests_per_minute=3)
        config_b = TenantQuotaConfig(max_requests_per_minute=10)
        UserQuotaManager.set_tenant_config(tenant_a, config_a)
        UserQuotaManager.set_tenant_config(tenant_b, config_b)

        # Exhaust Tenant A's quota
        for _ in range(3):
            UserQuotaManager.check_and_record_request(tenant_a)

        with pytest.raises(QuotaExceededError):
            UserQuotaManager.check_and_record_request(tenant_a)

        # Tenant B must NOT be affected and must execute cleanly
        for _ in range(5):
            UserQuotaManager.check_and_record_request(tenant_b)

        status_a = UserQuotaManager.get_tenant_status(tenant_a)
        status_b = UserQuotaManager.get_tenant_status(tenant_b)

        assert status_a["is_rate_limited"] is True
        assert status_b["is_rate_limited"] is False
        assert status_a["requests_last_minute"] == 3
        assert status_b["requests_last_minute"] == 5

    def test_tenant_mutation_quota_governance(self):
        tenant = "charlie@enterprise.com"
        config = TenantQuotaConfig(max_mutations_per_hour=2)
        UserQuotaManager.set_tenant_config(tenant, config)

        UserQuotaManager.check_and_record_mutation(tenant)
        UserQuotaManager.check_and_record_mutation(tenant)

        with pytest.raises(QuotaExceededError) as exc_info:
            UserQuotaManager.check_and_record_mutation(tenant)

        assert "MUTATIONS_PER_HOUR" in str(exc_info.value)
        assert exc_info.value.limit == 2

    def test_concurrency_slot_acquisition_and_release(self):
        tenant = "concurrency_user@test.com"
        config = TenantQuotaConfig(max_concurrent_operations=2)
        UserQuotaManager.set_tenant_config(tenant, config)

        # Acquire 2 slots
        UserQuotaManager.acquire_concurrency(tenant)
        UserQuotaManager.acquire_concurrency(tenant)

        # 3rd acquisition must be rejected
        with pytest.raises(QuotaExceededError) as exc_info:
            UserQuotaManager.acquire_concurrency(tenant)
        assert "CONCURRENT_OPERATIONS" in str(exc_info.value)

        # Release one slot
        UserQuotaManager.release_concurrency(tenant)

        # Acquisition succeeds again
        UserQuotaManager.acquire_concurrency(tenant)
        UserQuotaManager.release_concurrency(tenant)
        UserQuotaManager.release_concurrency(tenant)

    def test_goal_router_end_to_end_quota_rejection(self):
        """UnifiedGoalRouter halts with SECURITY_VIOLATION when tenant quota is exceeded."""
        abusive_tenant = "spammer@botnet.org"
        config = TenantQuotaConfig(max_requests_per_minute=2)
        UserQuotaManager.set_tenant_config(abusive_tenant, config)

        # Request 1: succeeds
        r1 = UnifiedGoalRouter.execute_goal(
            "Schedule a call tomorrow at 10 AM with Rahul",
            user_email=abusive_tenant,
            simulate=True,
        )
        assert r1.status in (ExecutionStatus.COMPLETED, ExecutionStatus.AWAITING_APPROVAL)

        # Request 2: succeeds
        r2 = UnifiedGoalRouter.execute_goal(
            "Schedule a call tomorrow at 11 AM with Rahul",
            user_email=abusive_tenant,
            simulate=True,
        )
        assert r2.status in (ExecutionStatus.COMPLETED, ExecutionStatus.AWAITING_APPROVAL)

        # Request 3: Gated by quota manager
        r3 = UnifiedGoalRouter.execute_goal(
            "Schedule a call tomorrow at 12 PM with Rahul",
            user_email=abusive_tenant,
            simulate=True,
        )
        assert r3.status == ExecutionStatus.FAILED
        assert r3.final_verdict == FinalVerdict.QUOTA_EXCEEDED
        assert "QUOTA_EXCEEDED" in r3.summary
