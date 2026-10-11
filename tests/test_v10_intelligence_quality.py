"""
ZEYN_AI â€” Test Suite for V1.0 Intelligence & Execution Quality Hardening
Verifies:
1. Typo Normalization (regading -> regarding, uplod -> upload, shre -> share, etc.)
2. Intent Understanding & Sentence Fragment Elimination (no awkward "Getting an offer...")
3. Grounding Ledger & Zero Hallucination (no unrequested facts like salary or fake claims)
4. Semantic Post-Execution Verification (T2 + Semantics = TRUE_COMPLETION)
5. Prevention of 'at From' bug (internship on google -> at Google)
6. Canonical Backend / API session continuation
"""

import pytest
from src.zeyn.contracts.execution_state import ExecutionStatus, FinalVerdict, WorkflowType
from src.zeyn.core.goal_router import UnifiedGoalRouter
from src.zeyn.intelligence.text_normalizer import TextNormalizer
from src.zeyn.verification.semantic_verifier import SemanticVerifier
from src.zeyn.workflows.gmail.compiler import GmailGoalCompiler
from src.zeyn.workflows.gmail.email_compiler import EmailContentCompiler
from src.zeyn.workflows.gmail.intent_parser import IntentParser
from src.zeyn.workflows.gmail.schema import EmailTone, ResolvedRecipient


def test_typo_normalizer_corrections():
    """Confirms user spelling mistakes are normalized without destroying email addresses."""
    prompt = "send mail to 2024cse.r270@svce.edu.in from manju.papasani@gmail.com regading getting an offr leter from microsoft compnay"
    normalized = TextNormalizer.normalize(prompt)

    assert "regarding" in normalized
    assert "offer" in normalized
    assert "letter" in normalized
    assert "company" in normalized
    # Preserves emails intact
    assert "2024cse.r270@svce.edu.in" in normalized
    assert "manju.papasani@gmail.com" in normalized


def test_drive_typo_normalizer():
    """Confirms Drive typo normalization."""
    prompt = "uplod project.pdf and shre with Rahul"
    normalized = TextNormalizer.normalize(prompt)
    assert "upload" in normalized
    assert "share" in normalized


def test_offer_letter_intent_and_quality():
    """
    Direct test for the user screenshot bug:
    'send mail to 2024cse.r270@svce.edu.in from manju.papasani@gmail.com regading getting an offer letter from microsoft company'
    """
    raw_goal = "send mail to 2024cse.r270@svce.edu.in from manju.papasani@gmail.com regading getting an offer letter from microsoft company"

    draft = GmailGoalCompiler.compile_draft(raw_goal)

    # 1. Subject should clearly reflect the Offer Letter from Microsoft
    assert "Offer Letter" in draft.subject
    assert "Microsoft" in draft.subject

    # 2. Body MUST NOT be a raw sentence fragment like 'Getting an offer letter from microsoft company.'
    assert "Getting an offer letter" not in draft.body
    assert "microsoft company" not in draft.body.lower()

    # 3. Body must be articulate and professional
    assert "Microsoft" in draft.body
    assert "I wanted to share an update regarding an offer letter from Microsoft." in draft.body
    assert "Hi Rahul," in draft.body
    assert "Best regards," in draft.body
    assert "Manju Papasani" in draft.body

    # 4. Zero hallucinated claims (user did not say 'I received', so it should not assert 'I have received')
    assert "I have received" not in draft.body


def test_internship_extraction_consistency():
    """
    Tests the previous regression:
    'send email to 2024cse.r270@svce.edu.in from manju.papasani@gmail.com to tell he received internship on google'
    Must extract 'Google' and NOT 'From'.
    """
    raw_goal = "send email to 2024cse.r270@svce.edu.in from manju.papasani@gmail.com to tell he received internship on google"
    draft = GmailGoalCompiler.compile_draft(raw_goal)

    assert draft.subject == "Internship Opportunity - Google"
    assert "internship at Google" in draft.body
    assert "at From" not in draft.body


def test_semantic_verifier_approves_quality_email():
    """Semantic verifier returns TRUE_COMPLETION when content and invariants match."""
    raw_goal = "send mail to 2024cse.r270@svce.edu.in from manju.papasani@gmail.com regading getting an offer letter from microsoft company"
    recipient = "2024cse.r270@svce.edu.in"
    sender = "manju.papasani@gmail.com"
    subject = "Offer Letter Update - Microsoft"
    body = (
        "Hi Rahul,\n\n"
        "I wanted to share an update regarding an offer letter from Microsoft.\n\n"
        "Please let me know if you would like any additional details.\n\n"
        "Best regards,\nManju Papasani"
    )

    res = SemanticVerifier.verify_gmail_semantics(
        raw_goal=raw_goal,
        recipient=recipient,
        sender=sender,
        subject=subject,
        body=body,
    )
    assert res.is_verified is True
    assert res.verdict == FinalVerdict.TRUE_COMPLETION
    assert len(res.issues) == 0


def test_semantic_verifier_rejects_raw_sentence_fragment():
    """Semantic verifier catches and rejects unrefined sentence fragments."""
    raw_goal = "send mail to 2024cse.r270@svce.edu.in regarding getting an offer letter from microsoft"
    recipient = "2024cse.r270@svce.edu.in"
    sender = "manju.papasani@gmail.com"
    subject = "Offer Letter Update - Microsoft"
    bad_body = (
        "Hi Rahul,\n\n"
        "Getting an offer letter from microsoft company.\n\n"
        "Best regards,\nManju"
    )

    res = SemanticVerifier.verify_gmail_semantics(
        raw_goal=raw_goal,
        recipient=recipient,
        sender=sender,
        subject=subject,
        body=bad_body,
    )
    assert res.is_verified is False
    assert res.quality_acceptable is False
    assert res.verdict == FinalVerdict.SEMANTIC_MISMATCH


def test_semantic_verifier_rejects_hallucinated_facts():
    """Semantic verifier catches invented salary/dollar figures not in raw goal."""
    raw_goal = "send mail to 2024cse.r270@svce.edu.in regarding an offer from Microsoft"
    recipient = "2024cse.r270@svce.edu.in"
    sender = "manju.papasani@gmail.com"
    subject = "Offer Letter Update - Microsoft"
    hallucinated_body = (
        "Hi Rahul,\n\n"
        "I wanted to share that Microsoft offered a package of $180,000 per year.\n\n"
        "Best regards,\nManju"
    )

    res = SemanticVerifier.verify_gmail_semantics(
        raw_goal=raw_goal,
        recipient=recipient,
        sender=sender,
        subject=subject,
        body=hallucinated_body,
    )
    assert res.is_verified is False
    assert res.no_unsupported_facts is False


def test_execute_goal_end_to_end_offer_letter():
    """End-to-end execution of offer letter with simulated backend dispatches and achieves TRUE_COMPLETION."""
    raw_goal = "send mail to 2024cse.r270@svce.edu.in from manju.papasani@gmail.com regading getting an offer letter from microsoft company"
    res = UnifiedGoalRouter.execute_goal(user_goal=raw_goal, simulate=True, token="APPROVE_TEST")

    assert res.status == ExecutionStatus.COMPLETED
    assert res.final_verdict == FinalVerdict.TRUE_COMPLETION
    step = res.steps[0]
    assert step.verified is True
    assert step.details.get("recipient") == "2024cse.r270@svce.edu.in"
    assert "Microsoft" in step.details.get("subject", "")
    assert "Getting an offer" not in step.details.get("body", "")


def test_api_routes_session_continuation():
    """Verifies that API POST /goals and /execute endpoints properly resolve conversation_id sessions."""
    from fastapi.testclient import TestClient
    from src.zeyn.api.app import app
    from src.zeyn.security.session import SessionManager

    client = TestClient(app)
    sess = SessionManager.create_session("manju.papasani@gmail.com")
    client.cookies.set("zeyn_session", sess.session_id)
    headers = {"X-CSRF-Token": sess.csrf_token}
    conv_id = "test_api_conv_42"

    # Turn 1: User gives initial command with recipient
    r1 = client.post("/goals", json={"raw_goal": "send email to 2024cse.r270@svce.edu.in", "conversation_id": conv_id}, headers=headers)
    assert r1.status_code == 200
    g1 = r1.json()
    assert g1["workflow"] == "GMAIL"

    # Turn 2: User provides body text in same session
    r2 = client.post("/goals", json={"raw_goal": "saying the project update is published", "conversation_id": conv_id}, headers=headers)
    assert r2.status_code == 200
    g2 = r2.json()
    assert g2["workflow"] == "GMAIL"
    assert "2024cse.r270@svce.edu.in" in g2["raw_goal"]
    assert "project update is published" in g2["raw_goal"]

    # Turn 3: Execute planned goal
    r3 = client.post(f"/goals/{g2['goal_id']}/execute", json={"simulate": True, "approval_token": "TOK", "conversation_id": conv_id}, headers=headers)
    assert r3.status_code == 200
    exec_res = r3.json()
    assert exec_res["status"] == "COMPLETED"
    assert exec_res["final_verdict"] == "TRUE_COMPLETION"
