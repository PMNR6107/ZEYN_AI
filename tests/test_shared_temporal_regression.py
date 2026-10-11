"""
Regression test for relative temporal phrase resolution in email composition.

Bug:
When composing an email referencing a relative date (e.g. 'tomorrow', 'next Monday'),
the system previously wrote the literal word 'tomorrow' into the body text instead of
resolving and substituting the actual calendar date (e.g. 'October 5, 2026').

This test verifies that:
1. The email body substitutes the literal relative phrase with the resolved date.
2. The literal word 'tomorrow' does NOT appear in the final content.
3. The shared temporal resolver resolves 'next Monday', 'next Friday', etc. accurately.
"""

from datetime import datetime
import pytest
from zoneinfo import ZoneInfo

from mock_env.database import init_mock_db, reset_mock_db
from src.zeyn.workflows.gmail.compiler import GmailGoalCompiler


@pytest.fixture(autouse=True)
def clean_database():
    init_mock_db()
    reset_mock_db()
    yield
    reset_mock_db()


@pytest.fixture
def frozen_oct4_2026():
    """Fixed reference date: Sunday, October 4, 2026 at 10:00 AM IST."""
    return datetime(2026, 10, 4, 10, 0, 0, tzinfo=ZoneInfo("Asia/Kolkata"))


def test_regression_tomorrow_substituted_with_resolved_date(frozen_oct4_2026):
    """
    Exact real-world bug scenario:
    User requests an email mentioning 'tomorrow' in the body.
    Must output 'October 5, 2026', NOT the literal word 'tomorrow'.
    """
    raw_goal = "Send Rahul an email saying the project report will be submitted tomorrow."
    contract = GmailGoalCompiler.compile_canonical(raw_goal, now=frozen_oct4_2026)

    body = contract.body.content

    # The email content MUST contain the resolved calendar date
    assert "October 5, 2026" in body

    # The email content MUST NOT contain the literal relative word 'tomorrow'
    assert "tomorrow" not in body.lower()


def test_regression_next_monday_substituted_with_resolved_date(frozen_oct4_2026):
    """
    Verifies that 'next Monday' is resolved to 'October 12, 2026'
    and substituted in the final composed body.
    """
    raw_goal = "Send Rahul an email saying our review session is scheduled for next Monday."
    contract = GmailGoalCompiler.compile_canonical(raw_goal, now=frozen_oct4_2026)

    body = contract.body.content

    # The email content MUST contain the resolved calendar date
    assert "October 12, 2026" in body

    # The email content MUST NOT contain the literal relative words 'next monday'
    assert "next monday" not in body.lower()
