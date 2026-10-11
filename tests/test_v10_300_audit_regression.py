"""
ZEYN V1.0 â€” 300-Email Forensic Audit Regression Suite
Tests the permanent fixes derived from the 300-case email audit:
1. Absence with reschedule intent preservation (absence + reschedule inquiry).
2. Absence without fabricated meeting context (exam reason, no ungrounded meeting).
3. Question/statement modality preservation for presentation inquiries (no false schedule announcement).
4. Meta-instruction leakage elimination across all tone, focus, and negative-constraint directives.
5. Action request and inquiry sentence shaping (guidance, confirmation, review).
6. Perspective consistency (no 'you cannot' / 'tell you' leaks).
"""

import pytest
from src.zeyn.workflows.gmail.compiler import GmailGoalCompiler
from src.zeyn.intelligence.proposition_extractor import SemanticPropositionExtractor


class Test300EmailAuditRegression:

    def test_absence_with_reschedule_intent_fulfilled(self):
        prompt = "Say you cannot attend tomorrow's meeting and ask to discuss another time. Use a formal tone."
        draft = GmailGoalCompiler.compile_draft(prompt, recipient_override="colleague@example.com")

        body = draft.body.lower()
        # Must contain absence notification
        assert "won't be able to attend" in body or "cannot attend" in body or "unable to attend" in body
        assert "tomorrow" in body
        # Must contain reschedule / discuss another time inquiry
        assert "reschedule" in body or "another" in body
        # Must NOT leak meta tone instruction
        assert "formal tone" not in body
        assert "use a" not in body

    def test_absence_without_hallucinated_meeting(self):
        prompt = (
            "Say that you will be unavailable tomorrow because of an exam and apologize for the inconvenience. "
            "Use a friendly tone. Do not invent a deadline, meeting time, reason, or commitment."
        )
        draft = GmailGoalCompiler.compile_draft(prompt, recipient_override="colleague@example.com")

        body = draft.body.lower()
        assert "unavailable" in body or "won't be able" in body
        assert "exam" in body
        assert "apologize" in body or "inconvenience" in body
        # Must NOT invent "the meeting" when only unavailability was requested
        assert "the meeting" not in body
        # Must NOT leak negative constraints or tone
        assert "do not invent" not in body
        assert "friendly tone" not in body

    def test_presentation_inquiry_modality_preserved(self):
        prompt = "Ask whether the recipient is available to discuss the project presentation. Do not add any facts that I did not provide."
        draft = GmailGoalCompiler.compile_draft(prompt, recipient_override="colleague@example.com")

        body = draft.body.lower()
        # Must be an inquiry/question about availability
        assert "available" in body or "discuss" in body
        # Must NOT flip into a declarative announcement of a scheduled presentation
        assert "has been scheduled for tomorrow" not in body
        assert "architecture deliverables" not in body
        assert "all presentation materials" not in body
        # Must NOT leak constraint
        assert "do not add any facts" not in body

    @pytest.mark.parametrize("prompt,forbidden_leak", [
        ("Give a short update saying that ZEYN development work is continuing. Keep the message focused only on this request.", "keep the message focused"),
        ("Give a short update saying that ZEYN development work is continuing. Use a polite tone.", "polite tone"),
        ("Give a short update saying that ZEYN development work is continuing. Do not add any facts that I did not provide. The project is ZEYN.", "do not add any facts"),
        ("Give a short update saying that ZEYN development work is continuing. Keep it concise and natural.", "concise and natural"),
        ("Say that ZEYN development is progressing and that you will share the next update after testing. Use a concise tone.", "concise tone"),
        ("Politely ask for guidance regarding an academic project requirement. Use a concise tone. Do not invent a deadline, meeting time, reason, or commitment.", "concise tone"),
    ])
    def test_meta_instruction_leakage_prevented(self, prompt, forbidden_leak):
        draft = GmailGoalCompiler.compile_draft(prompt, recipient_override="colleague@example.com")
        body = draft.body.lower()
        assert forbidden_leak not in body
        assert "the project is zeyn" not in body
        assert "do not invent" not in body

    def test_action_request_and_guidance_shaping(self):
        prompt = "Make a formal request for guidance on the next step of the ZEYN project. Use a concise tone."
        draft = GmailGoalCompiler.compile_draft(prompt, recipient_override="colleague@example.com")

        body = draft.body
        # Must form polite request, not broken noun fragment
        assert "guidance on the next step" in body.lower()
        assert any(p in body.lower() for p in ["could you please", "provide guidance", "request your guidance", "appreciate your guidance"])
        assert "use a concise tone" not in body.lower()

    def test_confirmation_inquiry_shaping(self):
        prompt = "Ask for confirmation of the expected project submission requirements. Use a concise tone."
        draft = GmailGoalCompiler.compile_draft(prompt, recipient_override="colleague@example.com")

        body = draft.body
        assert "confirm" in body.lower() or "confirmation" in body.lower()
        assert "submission requirements" in body.lower()
        assert "use a concise tone" not in body.lower()

    def test_perspective_inversion_eliminated(self):
        prop = SemanticPropositionExtractor.extract(
            "Say you cannot attend tomorrow's meeting and ask to discuss another time."
        )
        assert "you cannot" not in prop.normalized_proposition.lower()
        assert "i cannot" in prop.normalized_proposition.lower() or "won't be able to attend" in prop.normalized_proposition.lower()
