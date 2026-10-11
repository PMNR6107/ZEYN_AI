"""
ZEYN V1.0 REAL-USER TEST FAILURE INVESTIGATION — COMPREHENSIVE REGRESSION SUITE

Verifies the shared architectural pipeline across:
1. Fact Fidelity & Grounding Ledger (Zero fabricated claims, reasons, holidays, or emergency warnings)
2. Semantic Completeness & Instruction-Content Separation (No fragmentary sentences, zero instruction leakage)
3. Send-Time vs Content-Time Separation (20+ unique generalized temporal cases)
4. Calendar Temporal & Timezone Integrity (Canonical contracts, accurate hours, durations, days of next month)
5. Out-of-Band T2 Independent Verification (Catches content fidelity violations and calendar event mismatches)
"""

from datetime import datetime
from zoneinfo import ZoneInfo
import pytest

from mock_env.database import AuditMailboxRecord, get_mock_session
from src.zeyn.core.contracts.calendar_contract import CanonicalCalendarContract
from src.zeyn.core.temporal.resolver import TemporalResolver
from src.zeyn.workflows.calendar.compiler import CalendarGoalCompiler
from src.zeyn.workflows.calendar.transport import CalendarTransport
from src.zeyn.workflows.calendar.verifier import CalendarVerifier
from src.zeyn.workflows.gmail.completeness_validator import (
    EmailCompletenessValidator,
    EmailCompositionPlan,
    EmailCompositionPurpose,
)
from src.zeyn.workflows.gmail.content_ir import InstructionContentSeparator, MessageContentIR
from src.zeyn.workflows.gmail.compiler import EmailDraft, GmailGoalCompiler
from src.zeyn.workflows.gmail.fact_fidelity_validator import (
    EmailGroundingLedger,
    FactFidelityValidator,
    FactProvenanceSource,
)
from src.zeyn.contracts.execution_state import ExecutionStatus, FinalVerdict
from src.zeyn.core.conversation_context import (
    ConversationContextResolver,
    ConversationMessageType,
    ConversationStore,
)
from src.zeyn.workflows.drive.compiler import DriveGoalCompiler
from src.zeyn.workflows.drive.intent_parser import DriveIntentParser, DriveIntentType
from src.zeyn.workflows.gmail.intent_parser import IntentParser
from src.zeyn.workflows.gmail.recipient_resolver import RecipientResolver
from src.zeyn.workflows.gmail.schema import (
    CanonicalEmailContract,
    EmailTone,
    ResolutionStatus,
    ResolvedRecipient,
    ScheduleType,
    ValidationStatus,
)
from src.zeyn.workflows.gmail.verifier import IndependentMailboxVerifier


@pytest.fixture
def frozen_now():
    return datetime(2026, 10, 4, 10, 0, 0, tzinfo=ZoneInfo("Asia/Kolkata"))


# ==============================================================================
# SECTION A: EMAIL FACT FIDELITY & ZERO HALLUCINATION
# ==============================================================================

class TestFactFidelityAndGrounding:
    def test_weather_delay_zero_holiday_or_suspension(self, frozen_now):
        """User states delay due to weather. ZEYN must NEVER invent holidays or suspended classes."""
        raw_goal = "Email 2024cse.r270@svce.edu.in that I may be late tomorrow because of the weather."
        contract = GmailGoalCompiler.compile_canonical(raw_goal, now=frozen_now)
        body = contract.body.content.lower()

        assert "late" in body
        assert "weather" in body
        # Reject fabricated concepts
        for forbidden in ["holiday", "classes suspended", "academic sessions", "indoors", "precaution", "official declaration"]:
            assert forbidden not in body, f"Invented claim '{forbidden}' detected in email body!"

    def test_leave_due_to_exam_preserves_exam_not_sick(self, frozen_now):
        """User requests leave due to exam. Must NOT substitute with feeling unwell or sick."""
        raw_goal = "Send Rahul an email requesting leave tomorrow due to my exam."
        contract = GmailGoalCompiler.compile_canonical(raw_goal, now=frozen_now)
        body = contract.body.content.lower()

        assert "exam" in body
        assert "leave" in body
        assert "unwell" not in body
        assert "sick" not in body
        assert "fever" not in body

    def test_delay_due_to_traffic(self, frozen_now):
        """User reports delay due to traffic. Traffic must be preserved, not altered."""
        raw_goal = "Email Rahul saying I will be 15 minutes late today due to heavy traffic."
        contract = GmailGoalCompiler.compile_canonical(raw_goal, now=frozen_now)
        body = contract.body.content.lower()

        assert "traffic" in body
        assert "late" in body
        assert "accident" not in body
        assert "hospital" not in body

    def test_unavailable_because_of_appointment(self, frozen_now):
        """User reports unavailability due to a doctor appointment."""
        raw_goal = "Send Priya an email saying I am unavailable tomorrow due to a doctor appointment."
        contract = GmailGoalCompiler.compile_canonical(raw_goal, now=frozen_now)
        body = contract.body.content.lower()

        assert "appointment" in body
        assert any(w in body for w in ["unavailable", "unable to attend", "will not be able"])
        assert "holiday" not in body

    def test_meeting_cancellation_negation_preserved(self, frozen_now):
        """Negation must be strictly preserved; cannot claim attendance when canceling."""
        raw_goal = "Send Rahul an email saying I won't be able to attend the sync tomorrow."
        contract = GmailGoalCompiler.compile_canonical(raw_goal, now=frozen_now)
        body = contract.body.content.lower()

        assert any(w in body for w in ["won't be able", "unable to attend", "cannot attend", "will not be able"])
        assert "will attend" not in body
        assert "excited to attend" not in body

    def test_validator_detects_invented_holiday_violation(self):
        """Direct validator unit test catches holiday hallucination."""
        raw_input = "I may be late tomorrow because of the weather."
        hallucinated_text = (
            "Subject: Weather Update\n"
            "Tomorrow has been declared an official holiday. All academic sessions and classes are suspended. "
            "Please stay safe indoors and take all necessary precautions."
        )
        res = FactFidelityValidator.validate_content(
            raw_user_input=raw_input,
            composed_email_text=hallucinated_text,
            recipient_email="test@svce.edu.in"
        )
        assert res.is_valid is False
        assert any("holiday" in v.lower() for v in res.violations)
        assert any("academic suspension" in v.lower() for v in res.violations)


# ==============================================================================
# SECTION B: SEMANTIC COMPLETENESS & INSTRUCTION SEPARATION
# ==============================================================================

class TestSemanticCompletenessAndInstructionSeparation:
    def test_thank_you_email_complete_and_natural(self, frozen_now):
        """Thank-you message must be complete and well-structured, not a sentence fragment."""
        raw_goal = "Send Rahul an email thanking him for his help with the project and wishing him a good day."
        contract = GmailGoalCompiler.compile_canonical(raw_goal, now=frozen_now)
        body = contract.body.content

        assert "Thank you" in body or "thank you" in body.lower()
        assert "project" in body.lower()
        assert "help" in body.lower() or "support" in body.lower()
        assert "day" in body.lower()
        assert "Their help with the project and wishing them a good day" not in body
        assert len(body.splitlines()) >= 3

    def test_instruction_suffix_never_leaks_into_body(self, frozen_now):
        """'Send him an email' instruction suffix must NEVER appear in message content."""
        raw_goal = "I won't be able to attend the meeting tomorrow. Send him an email."
        contract = GmailGoalCompiler.compile_canonical(raw_goal, now=frozen_now)
        body = contract.body.content.lower()

        assert "send him an email" not in body
        assert "send an email" not in body
        assert "attend" in body
        assert any(w in body for w in ["won't be able", "unable to attend", "cannot attend", "will not be able"])

    def test_instruction_prefix_separated_cleanly(self, frozen_now):
        """'Shoot an email to Priya saying...' prefix stripped completely."""
        raw_goal = "Shoot an email to Priya saying the quarterly report is ready for review."
        contract = GmailGoalCompiler.compile_canonical(raw_goal, now=frozen_now)
        body = contract.body.content.lower()

        assert "shoot an email" not in body
        assert "report" in body
        assert "ready" in body

    def test_instruction_separator_unit(self):
        """Unit test for InstructionContentSeparator."""
        action, content = InstructionContentSeparator.separate(
            "I won't be able to attend the meeting tomorrow. Send him an email."
        )
        assert "send him an email" not in content.lower()
        assert "won't be able to attend" in content.lower()

    def test_completeness_validator_rejects_fragmentary_lines(self):
        """EmailCompletenessValidator rejects raw fragments."""
        plan = EmailCompositionPlan(
            purpose=EmailCompositionPurpose.THANK_YOU,
            recipient=ResolvedRecipient(email="r@test.com", display_name="Rahul"),
            main_information="Helping with the project.",
        )
        res = EmailCompletenessValidator.validate_plan_and_content(
            plan=plan,
            subject="Project",
            body="Helping with the project."
        )
        assert res.is_complete is False
        assert any("fragmentary" in o.lower() for o in res.omissions)


# ==============================================================================
# SECTION C: SEND-TIME VS CONTENT-TIME SEPARATION (20 UNIQUE CASES)
# ==============================================================================

class TestSendVsContentTimeSeparation:
    @pytest.mark.parametrize("prompt,expected_schedule_type,expected_content_keyword", [
        # 1. Email now about next week's meeting
        ("Email Rahul and ask whether they are available for a discussion next week.", ScheduleType.IMMEDIATE, "next week"),
        # 2. Email tomorrow about next month's review
        ("Send Rahul an email tomorrow asking about the project review next month.", ScheduleType.SCHEDULED, "next month"),
        # 3. Email next Monday asking about Friday
        ("On next Monday send Priya an email asking if the demo on Friday is ready.", ScheduleType.SCHEDULED, "friday"),
        # 4. Send now asking about availability next week
        ("Send an email to Rahul now asking about his availability next week.", ScheduleType.IMMEDIATE, "next week"),
        # 5. Send tomorrow asking about a meeting next month
        ("Send an email tomorrow to Rahul asking whether the meeting next month is confirmed.", ScheduleType.SCHEDULED, "next month"),
        # 6. Send Rahul an email now saying meeting moved to next Tuesday
        ("Send Rahul an email now saying our meeting has been moved to next Tuesday.", ScheduleType.IMMEDIATE, "next tuesday"),
        # 7. Email Priya today about Friday's presentation
        ("Email Priya today saying I will join the presentation on Friday.", ScheduleType.SCHEDULED, "friday"),
        # 8. Email team now asking if they are free next Wednesday
        ("Email Rahul now asking if he is free next Wednesday for a coffee chat.", ScheduleType.IMMEDIATE, "coffee chat"),
        # 9. Tomorrow at 10 AM email boss saying I will submit the report by Friday
        ("Tomorrow at 10 AM send Rahul an email saying I will submit the report by Friday.", ScheduleType.SCHEDULED, "friday"),
        # 10. Send an email today asking about next month's workshop
        ("Send Rahul an email today asking about the workshop next month.", ScheduleType.SCHEDULED, "next month"),
        # 11. Email client next Tuesday about next Friday's release
        ("Next Tuesday send Rahul an email asking about the release next Friday.", ScheduleType.SCHEDULED, "release"),

        # 12. Ask Rahul about next week's schedule by emailing him now
        ("Email Rahul now and ask about his schedule next week.", ScheduleType.IMMEDIATE, "next week"),
        # 13. Shoot an email to Rahul now asking about Thursday's demo
        ("Shoot an email to Rahul now asking about the demo on Thursday.", ScheduleType.IMMEDIATE, "thursday"),
        # 14. Send email tomorrow morning asking whether they can meet next week
        ("Send Rahul an email tomorrow morning asking whether we can meet next week.", ScheduleType.SCHEDULED, "next week"),
        # 15. Email HR tomorrow regarding leave for next Monday
        ("Send Rahul an email tomorrow requesting leave for next Monday.", ScheduleType.SCHEDULED, "next monday"),
        # 16. On next Friday send Rahul an email saying deployment is ready
        ("On next Friday send Rahul an email saying the deployment is ready.", ScheduleType.SCHEDULED, "deployment"),
        # 17. Email partner today about next quarter's roadmap
        ("Email Rahul today saying we should review the roadmap next month.", ScheduleType.SCHEDULED, "next month"),
        # 18. Send email now about availability next Monday
        ("Send an email now to Rahul asking if he is available next Monday.", ScheduleType.IMMEDIATE, "next monday"),
        # 19. Write to manager today asking if review is postponed to next month
        ("Email Rahul today asking whether our review is postponed to next month.", ScheduleType.SCHEDULED, "next month"),
        # 20. Send an email tomorrow at 11 AM saying I will attend next week's workshop
        ("Tomorrow at 11 AM send Rahul an email saying I will attend next week's workshop.", ScheduleType.SCHEDULED, "next week"),
    ])
    def test_20_unique_temporal_role_cases(self, prompt, expected_schedule_type, expected_content_keyword, frozen_now):
        contract = GmailGoalCompiler.compile_canonical(prompt, now=frozen_now)
        assert contract.send_schedule.type == expected_schedule_type, (
            f"Failed for prompt: '{prompt}'. Expected {expected_schedule_type}, got {contract.send_schedule.type}"
        )
        assert expected_content_keyword.lower() in contract.body.content.lower(), (
            f"Content temporal keyword '{expected_content_keyword}' missing from email body: {contract.body.content}"
        )


# ==============================================================================
# SECTION D: CALENDAR TEMPORAL & TIMEZONE CANONICAL INTEGRITY
# ==============================================================================

class TestCalendarTemporalIntegrity:
    @pytest.mark.parametrize("prompt,expected_day,expected_hour,expected_minute,expected_duration", [
        # C1: 6th of next month at 10 AM for 30 minutes
        ("Schedule a meeting on the 6th of next month at 10 AM for 30 minutes.", 6, 10, 0, 30),
        # C2: 11th of next month at 3 PM for 45 minutes
        ("Set up a call on the 11th of next month at 3 PM for 45 minutes.", 11, 15, 0, 45),
        # Generalized 1: 15th of next month at 9 AM for 60 minutes
        ("Create an event on the 15th of next month at 9 AM for 60 minutes.", 15, 9, 0, 60),
        # Generalized 2: 22nd of next month at 11:30 AM for 30 minutes
        ("Book a meeting on the 22nd of next month at 11:30 AM for 30 minutes.", 22, 11, 30, 30),
        # Generalized 3: 8th of next month at 2 PM for 45 minutes
        ("Schedule a discussion on the 8th of next month at 2 PM for 45 minutes.", 8, 14, 0, 45),
        # Generalized 4: 18th of next month at 4:30 PM for 90 minutes
        ("Schedule a workshop on the 18th of next month at 4:30 PM for 90 minutes.", 18, 16, 30, 90),
    ])
    def test_calendar_exact_date_time_duration_contract(
        self, prompt, expected_day, expected_hour, expected_minute, expected_duration, frozen_now
    ):
        contract = CalendarGoalCompiler.compile(prompt, now=frozen_now, user_tz="Asia/Kolkata")
        assert contract.duration_minutes == expected_duration
        assert contract.timezone == "Asia/Kolkata"

        # Check local canonical fields
        expected_time_str = f"{expected_hour:02d}:{expected_minute:02d}"
        assert contract.start_local == expected_time_str, (
            f"Start local time mismatch: expected {expected_time_str}, got {contract.start_local}"
        )
        assert contract.local_date == f"2026-11-{expected_day:02d}", (
            f"Local date mismatch: expected 2026-11-{expected_day:02d}, got {contract.local_date}"
        )

        # Check ISO parsing in local zone
        dt_start = datetime.fromisoformat(contract.start_iso)
        dt_local = dt_start.astimezone(ZoneInfo("Asia/Kolkata"))
        assert dt_local.day == expected_day
        assert dt_local.month == 11
        assert dt_local.year == 2026
        assert dt_local.hour == expected_hour
        assert dt_local.minute == expected_minute

    def test_calendar_t2_verifier_catches_local_time_discrepancy(self, frozen_now):
        """If an external Google event starts at 09:30 instead of requested 15:00, T2 verifier must reject."""
        prompt = "Set up a call on the 11th of next month at 3 PM for 45 minutes."
        contract = CalendarGoalCompiler.compile(prompt, now=frozen_now, user_tz="Asia/Kolkata")
        event_id = "test_discrepancy_event_001"

        # Mock event store has corrupted start time (09:30 AM instead of 3 PM / 15:00)
        CalendarTransport._MOCK_CALENDAR_STORE[event_id] = {
            "id": event_id,
            "status": "confirmed",
            "summary": contract.title,
            "start": {"dateTime": "2026-11-11T09:30:00+05:30", "timeZone": "Asia/Kolkata"},
            "end": {"dateTime": "2026-11-11T10:15:00+05:30", "timeZone": "Asia/Kolkata"},
            "attendees": []
        }

        ver_res = CalendarVerifier.verify_event(
            event_id=event_id,
            contract=contract,
            simulate=True
        )

        assert ver_res.verified is False
        assert ver_res.status == "DISCREPANCY_DETECTED"
        assert any("mismatch" in d.lower() for d in ver_res.discrepancies)


# ==============================================================================
# SECTION E: OUT-OF-BAND T2 VERIFICATION & FIDELITY LAYER
# ==============================================================================

class TestOutOfBandMailboxFidelityVerification:
    def test_t2_verifier_rejects_hallucinated_email_body_in_mailbox(self, frozen_now):
        """
        Even if the email was successfully dispatched and saved in Sent Mailbox (HTTP 200),
        T2 readback must fail if the content contains ungrounded holiday claims.
        """
        raw_goal = "Email 2024cse.r270@svce.edu.in that I may be late tomorrow because of the weather."
        draft = EmailDraft(
            proposal_id="PROP-TST-001",
            message_id="msg_test_hallucinated_001",
            sender_email="manju.papasani@svce.edu.in",
            recipient_email="2024cse.r270@svce.edu.in",
            sender_name="Manju Papasani",
            recipient_name="Rahul",
            subject="Weather Notice",
            body="Tomorrow has been declared an official holiday. Academic sessions are suspended.",
            raw_goal=raw_goal
        )

        # Persist corrupted email to mock mailbox store
        sess = get_mock_session()
        try:
            sess.query(AuditMailboxRecord).filter_by(message_id=draft.message_id).delete()
            record = AuditMailboxRecord(
                message_id=draft.message_id,
                recipient=draft.recipient_email,
                sender=draft.sender_email,
                subject=draft.subject,
                body=draft.body,
                status="DISPATCH_VERIFIED",
                payload_checksum=draft.compute_payload_hash()
            )
            sess.add(record)
            sess.commit()
        finally:
            sess.close()

        # Run independent out-of-band verification
        ver_res = IndependentMailboxVerifier.verify(
            contract=None,
            draft=draft,
            force_mock=True
        )

        assert ver_res.is_verified is False
        assert ver_res.content_verified is False
        assert any("holiday" in iss.lower() for iss in ver_res.fidelity_issues)
        assert "CONTENT_FIDELITY_FAILURE" in ver_res.reason

    def test_t2_verifier_accepts_grounded_email(self, frozen_now):
        """Authoritative readback succeeds when sent body is faithful to user facts."""
        raw_goal = "Email 2024cse.r270@svce.edu.in that I may be late tomorrow because of the weather."
        contract = GmailGoalCompiler.compile_canonical(raw_goal, now=frozen_now)
        draft = EmailDraft(
            proposal_id="PROP-TST-002",
            message_id="msg_test_faithful_002",
            sender_email="manju.papasani@svce.edu.in",
            recipient_email="2024cse.r270@svce.edu.in",
            sender_name="Manju Papasani",
            recipient_name="Rahul",
            subject=contract.subject,
            body=contract.body.content,
            raw_goal=raw_goal
        )


        sess = get_mock_session()
        try:
            sess.query(AuditMailboxRecord).filter_by(message_id=draft.message_id).delete()
            record = AuditMailboxRecord(
                message_id=draft.message_id,
                recipient=draft.recipient_email,
                sender=draft.sender_email,
                subject=draft.subject,
                body=draft.body,
                status="DISPATCH_VERIFIED",
                payload_checksum=draft.compute_payload_hash()
            )
            sess.add(record)
            sess.commit()
        finally:
            sess.close()

        ver_res = IndependentMailboxVerifier.verify(
            contract=contract,
            draft=draft,
            force_mock=True
        )

        assert ver_res.is_verified is True
        assert ver_res.content_verified is True
        assert len(ver_res.fidelity_issues) == 0


# ==============================================================================
# SECTION F: DRIVE FILENAME EXTRACTION (FAILURE 6)
# ==============================================================================

class TestDriveFilenameExtraction:
    def test_original_failure_find_gate2027_ib_pdf_file(self):
        """The original observed failure: 'find GATE2027-IB.pdf file' must extract GATE2027-IB.pdf."""
        intent = DriveIntentParser.parse("find GATE2027-IB.pdf file")
        assert intent.intent_type == DriveIntentType.SEARCH_FILES
        assert intent.exact_filename == "GATE2027-IB.pdf"
        assert intent.file_name == "GATE2027-IB.pdf"
        assert intent.mime_type_filter == "application/pdf"
        assert intent.is_semantic_search is False

    @pytest.mark.parametrize("query,expected_filename,expected_mime", [
        ("find report.pdf", "report.pdf", "application/pdf"),
        ("find the report.pdf file", "report.pdf", "application/pdf"),
        ("locate report.pdf", "report.pdf", "application/pdf"),
        ("search for report.pdf", "report.pdf", "application/pdf"),
        ("look for report.pdf in Drive", "report.pdf", "application/pdf"),
        ("can you find report.pdf", "report.pdf", "application/pdf"),
        ("show me report.pdf", "report.pdf", "application/pdf"),
        ("where is report.pdf", "report.pdf", "application/pdf"),
        ("locate budget_2026.xlsx in my drive", "budget_2026.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        ("find 'Q4_Strategy.docx'", "Q4_Strategy.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    ])
    def test_generalized_filename_extractions(self, query, expected_filename, expected_mime):
        """Generalization across diverse query phrasings and file extensions."""
        intent = DriveIntentParser.parse(query)
        assert intent.intent_type == DriveIntentType.SEARCH_FILES
        assert intent.exact_filename == expected_filename
        assert intent.file_name == expected_filename
        assert intent.mime_type_filter == expected_mime
        assert intent.is_semantic_search is False

    def test_semantic_search_preserved_when_no_exact_filename(self):
        """'Find my GATE preparation report' must remain a semantic search without hardcoding."""
        intent = DriveIntentParser.parse("Find my GATE preparation report")
        assert intent.intent_type == DriveIntentType.SEARCH_FILES
        assert intent.exact_filename is None
        assert intent.is_semantic_search is True
        assert intent.search_query.lower() == "gate preparation report"

    def test_drive_goal_compiler_binds_exact_filename(self):
        """Compiler must embed exact_filename into the sealed DriveOperationContract."""
        intent = DriveIntentParser.parse("find GATE2027-IB.pdf file")
        contract = DriveGoalCompiler.compile(intent, authorized_user="manju.papasani@gmail.com")
        assert len(contract.operations) == 1
        op = contract.operations[0]
        assert op.action_type == "DRIVE_SEARCH_FILES"
        assert op.parameters["exact_filename"] == "GATE2027-IB.pdf"
        assert op.parameters["is_semantic_search"] is False

    def test_end_to_end_search_finds_registered_file(self):
        """Registered file in Drive mock store is successfully resolved and verified."""
        from src.zeyn.core.goal_router import UnifiedGoalRouter
        from src.zeyn.security.drive_security import DriveTenantStore

        DriveTenantStore.reset()
        DriveTenantStore.register_file(
            owner_email="manju.papasani@gmail.com",
            file_id="FILE-GATE-2027",
            file_name="GATE2027-IB.pdf",
            mime_type="application/pdf",
            size_bytes=1048576,
        )

        res = UnifiedGoalRouter.execute_goal(
            user_goal="find GATE2027-IB.pdf file",
            user_email="manju.papasani@gmail.com",
            simulate=True,
        )

        assert res.status == ExecutionStatus.COMPLETED
        assert res.final_verdict == FinalVerdict.TRUE_COMPLETION
        assert "GATE2027-IB.pdf" in res.summary

    def test_missing_file_reports_clean_target_not_full_prompt(self):
        """Missing file reports 'No file matching GATE2027-IB.pdf was found', never raw prompt string."""
        from src.zeyn.core.goal_router import UnifiedGoalRouter
        from src.zeyn.security.drive_security import DriveTenantStore

        DriveTenantStore.reset()
        res = UnifiedGoalRouter.execute_goal(
            user_goal="find GATE2027-IB.pdf file",
            user_email="manju.papasani@gmail.com",
            simulate=True,
        )

        assert res.status == ExecutionStatus.COMPLETED
        assert "GATE2027-IB.pdf" in res.summary
        assert "find GATE2027-IB.pdf file" not in res.summary


# ==============================================================================
# SECTION G: RECIPIENT GROUNDING: NAME != EMAIL (FAILURE 7)
# ==============================================================================

class TestRecipientGroundingStrictness:
    def test_exact_email_preserved_exactly(self, frozen_now):
        """2024cse.r270@svce.edu.in must be used exactly without alteration."""
        contract = GmailGoalCompiler.compile_canonical(
            "Send an email to 2024cse.r270@svce.edu.in saying the documentation is updated.",
            now=frozen_now,
        )
        assert contract.recipient.email == "2024cse.r270@svce.edu.in"
        assert contract.recipient.resolution_status == ResolutionStatus.RESOLVED

    def test_unknown_name_never_infers_gmail_address(self, frozen_now):
        """NAME != EMAIL: System must never guess 'Vikram -> vikram@gmail.com'."""
        recipient, clarification = RecipientResolver.resolve("Vikram")
        assert recipient.resolution_status == ResolutionStatus.UNRESOLVED
        assert recipient.email == ""
        assert clarification is not None
        assert "vikram@gmail.com" not in recipient.email
        assert "email address for 'Vikram'" in clarification

    @pytest.mark.parametrize("name", ["Alex", "Sarah", "David", "Prof. Peterson", "Sneha"])
    def test_generalized_unmapped_names_require_clarification(self, name, frozen_now):
        """Any unmapped person strictly triggers ASK_CLARIFICATION, never guessing."""
        contract = GmailGoalCompiler.compile_canonical(
            f"Send {name} an email saying the meeting is confirmed.",
            now=frozen_now,
        )
        assert contract.recipient.resolution_status == ResolutionStatus.UNRESOLVED
        assert contract.validation_status == ValidationStatus.WAITING_FOR_USER
        assert any(name in q for q in contract.clarification_questions)
        assert not any("@gmail.com" in contract.recipient.email for _ in [1])

    def test_trusted_directory_mapping_resolves_grounded_email(self, frozen_now):
        """Rahul maps to 2024cse.r270@svce.edu.in only because it exists in trusted directory."""
        contract = GmailGoalCompiler.compile_canonical(
            "Send Rahul an email saying the tests pass.",
            now=frozen_now,
        )
        assert contract.recipient.email == "2024cse.r270@svce.edu.in"
        assert contract.recipient.resolution_status == ResolutionStatus.RESOLVED


# ==============================================================================
# SECTION H: CONTEXT ISOLATION & CORRECTION SANITIZATION (FAILURE 8)
# ==============================================================================

class TestContextContaminationDefense:
    def setup_method(self):
        ConversationStore.reset()

    def test_parameter_correction_overwrites_recipient_cleanly(self):
        """Turn 1 recipient must not contaminate Turn 2 after 'instead' correction."""
        conv_id = "conv_test_isolation_001"

        # Turn 1: Email Rahul
        res1 = ConversationContextResolver.resolve_message(
            conversation_id=conv_id,
            message="Send an email to 2024cse.r270@svce.edu.in asking about project feedback.",
        )
        assert res1.message_type == ConversationMessageType.NEW_GOAL

        # Turn 2: User corrects recipient using 'actually send to priya.sharma@svce.edu.in instead'
        res2 = ConversationContextResolver.resolve_message(
            conversation_id=conv_id,
            message="actually send to priya.sharma@svce.edu.in instead",
        )
        assert res2.is_continuation is True
        assert res2.message_type == ConversationMessageType.PARAMETER_CORRECTION
        # Stale recipient must NOT remain in effective goal
        assert "2024cse.r270@svce.edu.in" not in res2.effective_goal_str
        assert "priya.sharma@svce.edu.in" in res2.effective_goal_str

    def test_parameter_correction_overwrites_time_cleanly(self):
        """Turn 1 time (10 AM) must not linger when corrected to 3 PM."""
        conv_id = "conv_test_isolation_002"

        res1 = ConversationContextResolver.resolve_message(
            conversation_id=conv_id,
            message="Schedule a meeting tomorrow at 10 AM with Rahul",
        )
        assert res1.message_type == ConversationMessageType.NEW_GOAL

        res2 = ConversationContextResolver.resolve_message(
            conversation_id=conv_id,
            message="actually make it 3 PM",
        )
        assert res2.is_continuation is True
        assert "10 AM" not in res2.effective_goal_str
        assert "3 PM" in res2.effective_goal_str

    def test_independent_subsequent_request_creates_fresh_goal(self):
        """Subsequent independent workspace command must not inherit Turn 1 context."""
        conv_id = "conv_test_isolation_003"

        # Turn 1: Calendar command
        res1 = ConversationContextResolver.resolve_message(
            conversation_id=conv_id,
            message="Schedule a review with Rahul tomorrow at 10 AM",
        )
        assert res1.message_type == ConversationMessageType.NEW_GOAL

        # Turn 2: Independent Gmail command
        res2 = ConversationContextResolver.resolve_message(
            conversation_id=conv_id,
            message="Send an email to lokeshmamidi2512@gmail.com about annual leave",
        )
        assert res2.message_type == ConversationMessageType.NEW_GOAL
        assert res2.is_continuation is False
        assert "Rahul" not in res2.effective_goal_str
        assert "10 AM" not in res2.effective_goal_str

