"""
ZEYN V1.0 â€” Email Intent Preservation & Quality Gate Regression Suite
Tests the generalized fixes for:
1. EMAIL_002 and varied review request paraphrases (preserves request, no broken fragments)
2. Inquiries and question modality (never asserts ungrounded facts or flips questions to statements)
3. Direct meeting reschedule proposals (proposes new time instead of falsely claiming action already happened)
4. Communicative perspective adaptation (converts 'tell you' to 'let me know')
5. Hard Pre-Send Quality Gates (rejects instruction leakage, conjunction fragments, perspective leaks)
"""

import pytest
from src.zeyn.workflows.gmail.compiler import GmailGoalCompiler
from src.zeyn.workflows.gmail.completeness_validator import (
    EmailCompletenessValidator,
    EmailCompositionPlan,
)
from src.zeyn.workflows.gmail.recipient_resolver import ResolvedRecipient, ResolutionStatus
from src.zeyn.workflows.gmail.schema import ValidationStatus, EmailTone


def get_dummy_recipient():
    return ResolvedRecipient(
        email="test@svce.edu.in",
        display_name="Rahul",
        resolution_status=ResolutionStatus.RESOLVED
    )


class TestEmailIntentPreservation:
    """Tests that user intent, requests, and questions are accurately preserved."""

    def test_email_002_review_request_preserved(self):
        prompt = "Ask the recipient to review the latest ZEYN project update and tell you if anything needs changing. Keep it formal and natural."
        draft = GmailGoalCompiler.compile_draft(prompt, recipient_override="test@svce.edu.in")

        assert draft.canonical_contract.validation_status == ValidationStatus.VALID
        # Request must be preserved
        assert "review" in draft.body.lower()
        assert "zeyn" in draft.body.lower()
        assert "needs changing" in draft.body.lower()
        # Must not contain broken conjunction fragments
        assert not any(line.strip().lower().startswith("and ") for line in draft.body.splitlines())
        # Must not contain instruction leakage
        assert "keep it formal" not in draft.body.lower()
        assert "natural" not in draft.body.lower()
        # Must not contain perspective leakage
        assert "tell you" not in draft.body.lower()
        assert "let me know" in draft.body.lower()

    def test_review_request_paraphrases(self):
        variations = [
            "Request feedback on the latest project design and ask if any changes are needed.",
            "Ask the team to review our implementation update and let you know their thoughts.",
            "Please ask Rahul to check the draft and confirm if anything needs to be changed.",
        ]
        for p in variations:
            draft = GmailGoalCompiler.compile_draft(p, recipient_override="test@svce.edu.in")
            assert draft.canonical_contract.validation_status == ValidationStatus.VALID
            assert not any(line.strip().lower().startswith(("and ", "but ", "or ")) for line in draft.body.splitlines())
            assert "tell you" not in draft.body.lower()
            assert any(w in draft.body.lower() for w in ["review", "feedback", "check", "thoughts", "confirm"])

    def test_inquiry_modality_preserved_no_fact_invention(self):
        # Must ask whether timeline remains unchanged, NEVER state that it is unchanged
        prompt = "Ask whether the submission timeline remains unchanged. Use a formal tone."
        draft = GmailGoalCompiler.compile_draft(prompt, recipient_override="test@svce.edu.in")

        assert draft.canonical_contract.validation_status == ValidationStatus.VALID
        # Must be a question
        assert "?" in draft.body
        assert "confirm whether" in draft.body.lower() or "inquire whether" in draft.body.lower()
        # Must not falsely assert as a bare declarative sentence
        assert "The submission timeline remains unchanged." not in draft.body

    def test_reschedule_request_proposes_time(self):
        prompt = "Ask the recipient to reschedule the meeting to next Friday at 3 PM."
        draft = GmailGoalCompiler.compile_draft(prompt, recipient_override="test@svce.edu.in")

        assert draft.canonical_contract.validation_status == ValidationStatus.VALID
        assert "reschedule" in draft.body.lower()
        assert "3 pm" in draft.body.lower()
        # Must be a proposal, not claiming it already happened
        assert "could we please reschedule" in draft.body.lower()

    def test_action_request_preserves_action(self):
        prompt = "Ask the team to check whether the deployment was successful."
        draft = GmailGoalCompiler.compile_draft(prompt, recipient_override="test@svce.edu.in")

        assert draft.canonical_contract.validation_status == ValidationStatus.VALID
        assert "check whether the deployment was successful" in draft.body.lower()
        assert not any(line.strip().lower().startswith("team to check") for line in draft.body.splitlines())


class TestPreSendQualityGates:
    """Tests that hard pre-send quality gates reject malformed, leaked, or fragmentary content."""

    def test_rejects_conjunction_led_fragment(self):
        recipient = get_dummy_recipient()
        plan = EmailCompositionPlan(
            recipient=recipient,
            main_information="And tell you if anything needs changing.",
            tone=EmailTone.FORMAL,
        )
        bad_body = "Hi Rahul,\n\nI wanted to provide an update.\n\nAnd tell you if anything needs changing.\n\nBest,\nManju"
        res = EmailCompletenessValidator.validate_plan_and_content(
            plan=plan,
            subject="Project Update",
            body=bad_body
        )
        assert not res.is_complete
        assert any("conjunction" in om.lower() for om in res.omissions)

    def test_rejects_instruction_leakage(self):
        recipient = get_dummy_recipient()
        plan = EmailCompositionPlan(
            recipient=recipient,
            main_information="Review update.",
            tone=EmailTone.FORMAL,
        )
        bad_body = "Hi Rahul,\n\nCould you review the update? Keep it formal and natural.\n\nBest,\nManju"
        res = EmailCompletenessValidator.validate_plan_and_content(
            plan=plan,
            subject="Project Update",
            body=bad_body
        )
        assert not res.is_complete
        assert any("keep it formal" in li.lower() for li in res.leaked_instructions)

    def test_rejects_perspective_leakage(self):
        recipient = get_dummy_recipient()
        plan = EmailCompositionPlan(
            recipient=recipient,
            main_information="Review update.",
            tone=EmailTone.FORMAL,
        )
        bad_body = "Hi Rahul,\n\nPlease review and tell you what is needed.\n\nBest,\nManju"
        res = EmailCompletenessValidator.validate_plan_and_content(
            plan=plan,
            subject="Project Update",
            body=bad_body
        )
        assert not res.is_complete
        assert any("tell you" in li.lower() for li in res.leaked_instructions)
