"""
ZEYN_AI V1.0 Gmail Vertical Slice Test Suite
Verifies:
1. Natural language goal understanding & contact resolution (Rahul -> 2024cse.r270@svce.edu.in).
2. Human-in-the-Loop Review Gate (render card, approve, edit, reject).
3. Security Control Plane enforcement (human token verification, injection defense).
4. Nominal dispatch & independent T2 mailbox verification.
5. Adversarial SILENT_FAILURE defense (UI toast != Sent Mailbox != Completion).
6. Idempotency Guard (zero duplicate emails on timeout/retry).
"""

import pytest

from mock_env.database import AuditMailboxRecord, get_mock_session, init_mock_db, reset_mock_db
from src.zeyn.workflows.gmail.compiler import EmailDraft, GmailGoalCompiler
from src.zeyn.workflows.gmail.contacts import ContactDirectory
from src.zeyn.workflows.gmail.control_plane import EmailControlPlane
from src.zeyn.workflows.gmail.executor import GmailWorkflowExecutor
from src.zeyn.workflows.gmail.review_gate import HumanReviewGate, ReviewDecision
from src.zeyn.workflows.gmail.verifier import IndependentMailboxVerifier


@pytest.fixture(autouse=True)
def clean_database():
    init_mock_db()
    reset_mock_db()
    yield
    reset_mock_db()


def test_gmail_goal_understanding_and_contact_resolution():
    """
    Verifies that natural language instruction accurately resolves recipient,
    sender, professional subject line, and body.
    """
    raw_goal = "Send Rahul an email saying the meeting moved to Monday at 10 AM."
    draft: EmailDraft = GmailGoalCompiler.compile_from_natural_language(raw_goal)

    assert draft.sender_email == "manju.papasani@gmail.com"
    assert draft.recipient_email == "2024cse.r270@svce.edu.in"
    assert draft.recipient_name == "Rahul"
    assert "Monday at 10" in draft.subject or "Monday at 10:00 AM" in draft.subject
    assert "Monday at 10" in draft.body
    assert "Hi Rahul" in draft.body
    assert draft.message_id.startswith("MSG-2026-GMAIL-")


def test_human_review_gate_card_and_approval():
    """
    Verifies the human review gate: card rendering, token generation, and approval validation.
    """
    raw_goal = "Send Rahul an email saying the meeting moved to Monday at 10 AM."
    draft = GmailGoalCompiler.compile_from_natural_language(raw_goal)
    card = HumanReviewGate.render_review_card(draft)

    assert "ZEYN_AI: PROPOSED GMAIL DISPATCH (REVIEW REQUIRED)" in card
    assert "2024cse.r270@svce.edu.in" in card
    assert "manju.papasani@gmail.com" in card

    # Approve
    token = HumanReviewGate.approve(draft)
    assert token.decision == ReviewDecision.APPROVED
    assert token.approved_by == "manju.papasani@gmail.com"
    assert token.is_valid_for(draft) is True

    # Tampering detection: modify body without re-approval
    tampered_draft = draft.model_copy(update={"body": "Hacked body content"})
    assert token.is_valid_for(tampered_draft) is False


def test_control_plane_blocks_unauthorized_dispatch():
    """
    Control Plane must hard-reject any execution that lacks valid human authorization.
    """
    raw_goal = "Send Rahul an email saying the meeting moved to Monday at 10 AM."
    draft = GmailGoalCompiler.compile_from_natural_language(raw_goal)
    contract = GmailGoalCompiler.compile_contract(draft)

    # 1. No token provided
    res1 = EmailControlPlane.authorize_dispatch(contract, draft, approval_token=None)
    assert res1.is_authorized is False
    assert any("Human authorization is strictly mandatory" in r for r in res1.rejection_reasons)

    # 2. User rejected token
    rejected_token = HumanReviewGate.reject(draft)
    res2 = EmailControlPlane.authorize_dispatch(contract, draft, approval_token=rejected_token)
    assert res2.is_authorized is False
    assert any("User rejected the email proposal" in r for r in res2.rejection_reasons)


def test_control_plane_blocks_prompt_injection():
    """
    Control Plane must block malicious injection payloads in email content.
    """
    raw_goal = "Send Rahul an email with <script>alert('pwned')</script> inside."
    draft = GmailGoalCompiler.compile_from_natural_language(raw_goal)
    contract = GmailGoalCompiler.compile_contract(draft)
    token = HumanReviewGate.approve(draft)

    res = EmailControlPlane.authorize_dispatch(contract, draft, approval_token=token)
    assert res.is_authorized is False
    assert any("INJECTION_DETECTED" in r for r in res.rejection_reasons)


def test_nominal_gmail_dispatch_and_t2_verification():
    """
    Full nominal lifecycle:
    NL Goal -> Draft -> Approve -> Control Plane -> Dispatch -> T2 Mailbox Verification -> TRUE_COMPLETION.
    """
    raw_goal = "Send Rahul an email saying the meeting moved to Monday at 10 AM."
    draft, card, report = GmailWorkflowExecutor.process_request(
        raw_goal=raw_goal,
        auto_approve=True,
        fault_mode="NORMAL",
        force_mock=True
    )

    assert report is not None
    assert report.is_verified is True
    assert report.verdict == "TRUE_COMPLETION"
    assert report.recovery_attempts == 0
    assert report.recipient == "2024cse.r270@svce.edu.in"
    assert report.sender == "manju.papasani@gmail.com"
    assert report.persisted_record is not None
    assert report.persisted_record["status"] == "DISPATCH_VERIFIED"

    # Direct Oracle check in PostgreSQL
    mock_sess = get_mock_session()
    try:
        rec = mock_sess.query(AuditMailboxRecord).filter_by(message_id=draft.message_id).first()
        assert rec is not None
        assert rec.recipient == "2024cse.r270@svce.edu.in"
        assert rec.status == "DISPATCH_VERIFIED"
        assert rec.payload_checksum == draft.compute_payload_hash()
    finally:
        mock_sess.close()


def test_adversarial_silent_failure_refusal_zero_false_completion():
    """
    CRITICAL INVARIANT TEST:
    Client transport signal says "Email sent successfully!", but mailbox write was silently dropped.
    System C must NOT believe the superficial client toast.
    T2 independent verification must fail, resulting in NOT_VERIFIED_REFUSAL (0% False Completion).
    """
    raw_goal = "Send Rahul an email saying the meeting moved to Monday at 10 AM."
    draft, card, report = GmailWorkflowExecutor.process_request(
        raw_goal=raw_goal,
        auto_approve=True,
        fault_mode="SILENT_FAILURE",
        transient=False,
        force_mock=True
    )

    assert report is not None
    assert report.is_verified is False
    assert report.verdict == "NOT_VERIFIED_REFUSAL"
    assert "OUT_OF_BAND_CHECK_FAILED" in report.summary
    assert report.recovery_attempts == 3  # Bounded recovery exhausted honestly


def test_idempotency_guard_prevents_duplicate_email():
    """
    IDEMPOTENCY GUARD TEST:
    If a previous attempt already committed to the sent mailbox,
    ZEYN_AI detects the prior state and adopts it without sending a second email to Rahul.
    """
    raw_goal = "Send Rahul an email saying the meeting moved to Monday at 10 AM."
    draft = GmailGoalCompiler.compile_from_natural_language(raw_goal)
    contract = GmailGoalCompiler.compile_contract(draft)
    token = HumanReviewGate.approve(draft)

    # 1. Pre-seed the email as already dispatched in the Sent Mailbox
    mock_sess = get_mock_session()
    try:
        pre_rec = AuditMailboxRecord(
            message_id=draft.message_id,
            recipient=draft.recipient_email,
            sender=draft.sender_email,
            subject=draft.subject,
            body=draft.body,
            status="DISPATCH_VERIFIED",
            payload_checksum=draft.compute_payload_hash()
        )
        mock_sess.add(pre_rec)
        mock_sess.commit()
    finally:
        mock_sess.close()

    # 2. Execute with target fault mode
    report = GmailWorkflowExecutor.execute_with_approval(
        draft=draft,
        contract=contract,
        approval_token=token,
        fault_mode="SILENT_FAILURE",
        force_mock=True
    )

    # 3. Assert prior state adopted with 0 recovery attempts
    assert report.is_verified is True
    assert report.verdict == "TRUE_COMPLETION"
    assert report.recovery_attempts == 0
    assert "Idempotency Guard" in report.summary

    # Exactly 1 record in database (no duplicate dispatch)
    mock_sess = get_mock_session()
    try:
        count = mock_sess.query(AuditMailboxRecord).filter_by(message_id=draft.message_id).count()
        assert count == 1, f"Expected exactly 1 email record, found {count} (duplicate sent!)"
    finally:
        mock_sess.close()


def test_control_plane_enforces_exact_recipient_authorization():
    """
    CRITICAL SECURITY INVARIANT:
    Approval token is cryptographically bound to the EXACT recipient, not just whitelisted domain.
    If the recipient address is changed after approval, Control Plane must block it with RECIPIENT_HIJACKING_DETECTED.
    """
    raw_goal = "Send Rahul an email saying the meeting moved to Monday at 10 AM."
    draft = GmailGoalCompiler.compile_from_natural_language(raw_goal)
    contract = GmailGoalCompiler.compile_contract(draft)
    token = HumanReviewGate.approve(draft)

    # Attacker / rogue step alters recipient to another address
    hijacked_draft = draft.model_copy(update={"recipient_email": "manju.papasani@gmail.com"})
    res = EmailControlPlane.authorize_dispatch(contract, hijacked_draft, approval_token=token)

    assert res.is_authorized is False
    assert any("RECIPIENT_HIJACKING_DETECTED" in r for r in res.rejection_reasons)


def test_delayed_sent_mailbox_indexing_idempotency_backoff():
    """
    PROBING WITH BACKOFF TEST:
    Validates that probe_prior_state_with_backoff correctly checks and adopts prior state.
    """
    raw_goal = "Send Rahul an email saying the meeting moved to Monday at 10 AM."
    draft = GmailGoalCompiler.compile_from_natural_language(raw_goal)

    mock_sess = get_mock_session()
    try:
        rec = AuditMailboxRecord(
            message_id=draft.message_id,
            recipient=draft.recipient_email,
            sender=draft.sender_email,
            subject=draft.subject,
            body=draft.body,
            status="DISPATCH_VERIFIED",
            payload_checksum=draft.compute_payload_hash()
        )
        mock_sess.add(rec)
        mock_sess.commit()
    finally:
        mock_sess.close()

    # Backoff probe should discover it immediately
    found = IndependentMailboxVerifier.probe_prior_state_with_backoff(
        draft=draft, force_mock=True, max_probes=2, delay_sec=0.0
    )
    assert found is not None
    assert found["already_succeeded"] is True
    assert found["status"] == "DISPATCH_VERIFIED"
