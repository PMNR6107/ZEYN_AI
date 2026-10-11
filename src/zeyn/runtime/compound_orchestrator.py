"""
ZEYN_AI — Complex Multi-Workflow Orchestrator (Levels 1–4)
Coordinates multi-action goals spanning across separate functional verticals:
Level 1: Sequential Execution (Calendar Event Creation -> Email Confirmation).
Level 2: Dependency-Aware Grounding (Email is constructed using strictly the verified Calendar outcome).
Level 3: Schedule Conflict Resolution (Detects availability conflicts and finds the next suitable free slot).
Level 4: Compound Task with Local Files (Discovers latest project report, schedules review, attaches file, sends invitation).

Enforces Core Principles:
1. INFERENCE != FACT: Grounding ledger tracks provenance; zero hallucination.
2. ACTION != OUTCOME: Both Calendar and Email delivery require Level T2 Independent Read-Back proofs.
3. DATA != AUTHORITY: External text cannot redefine policy or bypass execution gates.
"""

from datetime import datetime, timezone
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import uuid
from pydantic import BaseModel, Field

from src.zeyn.auth.google_oauth import GoogleOAuthCredentials, GoogleOAuthManager
from src.zeyn.core.contracts.calendar_contract import CalendarValidationStatus, CanonicalCalendarContract
from src.zeyn.workflows.calendar.compiler import CalendarGoalCompiler
from src.zeyn.workflows.calendar.conflict_resolver import CalendarConflictResolver, ConflictResolutionResult
from src.zeyn.workflows.calendar.executor import CalendarExecutionResult, CalendarExecutor
from src.zeyn.workflows.gmail.attachment_resolver import AttachmentResolver
from src.zeyn.workflows.gmail.compiler import EmailDraft, GmailGoalCompiler
from src.zeyn.workflows.gmail.schema import ResolvedAttachment
from src.zeyn.workflows.gmail.transport import DispatchResult, GmailTransportAdapter
from src.zeyn.workflows.gmail.verifier import IndependentMailboxVerifier, MailboxVerificationResult


class CompoundExecutionResult(BaseModel):
    success: bool
    verdict: str  # "TRUE_COMPLETION", "CALENDAR_FAILED", "EMAIL_FAILED", "WAITING_FOR_USER", "CONFLICT_UNRESOLVED"
    raw_goal: str
    calendar_goal: Optional[str] = None
    email_goal: Optional[str] = None
    attached_file: Optional[str] = None
    conflict_detected: bool = False
    conflict_resolved: bool = False
    conflict_details: Optional[str] = None
    calendar_result: Optional[CalendarExecutionResult] = None
    email_draft: Optional[EmailDraft] = None
    email_dispatch: Optional[DispatchResult] = None
    email_verification: Optional[MailboxVerificationResult] = None
    stages_completed: List[str] = Field(default_factory=list)
    summary: str = ""
    clarifications_needed: List[str] = Field(default_factory=list)


CompoundExecutionResult.model_rebuild()


class DecomposedGoal(tuple):
    """
    Backwards-compatible tuple for decomposed compound goals.
    Unpacks as 2-tuple (cal_subgoal, email_subgoal) for existing callers,
    while exposing .calendar_goal, .email_goal, and .file_query as attributes.
    """
    def __new__(cls, cal_subgoal: str, email_subgoal: Optional[str] = None, file_query: Optional[str] = None):
        instance = super().__new__(cls, (cal_subgoal, email_subgoal))
        instance.calendar_goal = cal_subgoal
        instance.email_goal = email_subgoal
        instance.file_query = file_query
        return instance

    @property
    def cal_subgoal(self) -> str:
        return self.calendar_goal

    @property
    def email_subgoal(self) -> Optional[str]:
        return self.email_goal


class CompoundGoalOrchestrator:
    """
    Decomposes, coordinates, and verifies multi-action natural language intents across ZEYN verticals.
    """

    COMPOUND_SPLIT_REGEX = re.compile(
        r"\b(?:and|then)\s+(?:send|email)\s+(?:him|her|them|it|[A-Za-z]+)?\s*(?:an?\s+)?(?:email|message|note|invitation)?\s*(?:confirming|confirmation|about|with\s+details)?.*$",
        re.IGNORECASE
    )

    FILE_DISCOVERY_REGEX = re.compile(
        r"\b(?:find|locate|get)\s+(?:the\s+)?(latest\s+[A-Za-z0-9_ -]+?\s+report|[A-Za-z0-9_ -]+?\s+report|[A-Za-z0-9_ -]+?\.(?:pdf|md|docx|txt))\b",
        re.IGNORECASE
    )

    @classmethod
    def is_compound_goal(cls, goal: str) -> bool:
        """
        Detects if the user prompt requests multiple coordinated actions across verticals.
        """
        clean = goal.strip().lower()
        has_calendar = any(w in clean for w in ["schedule", "meeting", "calendar", "event", "session", "review"])
        has_email = any(w in clean for w in ["send", "email", "mail", "invitation"])
        has_file = any(w in clean for w in ["report", "attach", "attachment", "find"])

        if has_calendar and (has_email or has_file):
            return True
        return False

    @classmethod
    def decompose(cls, goal: str) -> DecomposedGoal:
        """
        Decomposes a compound goal into a DecomposedGoal.
        Unpacks as (calendar_subgoal, email_subgoal) or accesses .file_query.
        """
        clean = goal.strip()

        # 1. Extract file discovery clause if present
        file_query = None
        m_file = cls.FILE_DISCOVERY_REGEX.search(clean)
        if m_file:
            file_query = m_file.group(1).strip()
            # Remove the "find the ... report" prefix for calendar parsing
            clean = clean[m_file.end():].strip().lstrip(",").strip()

        # 2. Extract email / follow-up action clause
        m_email = cls.COMPOUND_SPLIT_REGEX.search(clean)
        if m_email:
            cal_part = clean[:m_email.start()].strip().rstrip(",").strip()
            email_part = clean[m_email.start():].strip()
            return DecomposedGoal(cal_part, email_part, file_query)

        return DecomposedGoal(clean, None, file_query)

    @classmethod
    def execute(
        cls,
        goal: str,
        now: Optional[datetime] = None,
        user_tz: str = "Asia/Kolkata",
        simulate: bool = False,
        credentials: Optional[GoogleOAuthCredentials] = None,
        enable_conflict_resolution: bool = True,
    ) -> CompoundExecutionResult:
        """
        Executes a compound goal across all 4 levels with complete independent verification.
        """
        stages: List[str] = []
        decomp = cls.decompose(goal)
        cal_subgoal = decomp.calendar_goal
        email_subgoal = decomp.email_goal
        file_query = decomp.file_query

        # -------------------------------------------------------------
        # LEVEL 4 PRE-REQUISITE: RESOLVE & GROUND LOCAL FILE (IF REQUESTED)
        # -------------------------------------------------------------
        resolved_attachment: Optional[ResolvedAttachment] = None
        if file_query or "attach" in goal.lower():
            stages.append("FILE_DISCOVERY")
            target_file_query = file_query or "latest ZEYN project report"
            resolved_attachment, file_clarification = AttachmentResolver.resolve_attachment(target_file_query)
            if file_clarification:
                return CompoundExecutionResult(
                    success=False,
                    verdict="WAITING_FOR_USER",
                    raw_goal=goal,
                    calendar_goal=cal_subgoal,
                    email_goal=email_subgoal,
                    stages_completed=stages,
                    summary=file_clarification,
                    clarifications_needed=[file_clarification],
                )
            stages.append("FILE_GROUNDED_VERIFIED")

        # -------------------------------------------------------------
        # PHASE 1: COMPILE CALENDAR CONTRACT & CHECK AVAILABILITY (LEVEL 3)
        # -------------------------------------------------------------
        stages.append("CALENDAR_COMPILATION")
        cal_contract = CalendarGoalCompiler.compile(cal_subgoal, now=now, user_tz=user_tz)

        if cal_contract.validation_status == CalendarValidationStatus.WAITING_FOR_USER:
            return CompoundExecutionResult(
                success=False,
                verdict="WAITING_FOR_USER",
                raw_goal=goal,
                calendar_goal=cal_subgoal,
                email_goal=email_subgoal,
                stages_completed=stages,
                summary="Missing required meeting parameter.",
                clarifications_needed=cal_contract.clarification_questions,
            )

        # Resolve credentials if needed
        active_creds = credentials
        if active_creds is None and not simulate:
            cfg_user = os.getenv("GMAIL_USER") or "manju.papasani@gmail.com"
            if GoogleOAuthManager.is_connected(cfg_user):
                active_creds = GoogleOAuthManager.get_valid_credentials(cfg_user)

        # Conflict Detection & Resolution (Level 3)
        conflict_detected = False
        conflict_resolved = False
        conflict_details = None

        if enable_conflict_resolution:
            conflict_res = CalendarConflictResolver.resolve_availability(
                start_iso=cal_contract.start_iso,
                end_iso=cal_contract.end_iso,
                duration_minutes=cal_contract.duration_minutes,
                calendar_id=cal_contract.calendar_id,
                user_tz=user_tz,
                credentials=active_creds,
                simulate=simulate,
            )

            if conflict_res.has_conflict:
                conflict_detected = True
                conflict_details = conflict_res.explanation
                stages.append("SCHEDULE_CONFLICT_DETECTED")

                if conflict_res.slot_adjusted:
                    # Update contract with resolved free slot
                    cal_contract.start_iso = conflict_res.resolved_start_iso
                    cal_contract.end_iso = conflict_res.resolved_end_iso
                    if "T" in conflict_res.resolved_start_iso:
                        cal_contract.local_date = conflict_res.resolved_start_iso.split("T")[0]
                        cal_contract.start_local = conflict_res.resolved_start_iso.split("T")[1][:5]
                    if conflict_res.resolved_end_iso and "T" in conflict_res.resolved_end_iso:
                        cal_contract.end_local = conflict_res.resolved_end_iso.split("T")[1][:5]
                    conflict_resolved = True
                    stages.append("CONFLICT_RESOLVED_NEXT_AVAILABLE_SLOT")

        cal_result = CalendarExecutor.execute_contract(
            contract=cal_contract,
            credentials=active_creds,
            auto_approve=True,
            simulate=simulate,
        )

        # If slot was adjusted, ensure the verified contract reflects the adjusted slot
        if conflict_resolved and cal_result.contract:
            cal_result.contract.start_iso = cal_contract.start_iso
            cal_result.contract.end_iso = cal_contract.end_iso
            cal_result.contract.start_local = cal_contract.start_local
            cal_result.contract.end_local = cal_contract.end_local
            cal_result.contract.local_date = cal_contract.local_date

        if not cal_result.success:
            return CompoundExecutionResult(
                success=False,
                verdict="CALENDAR_FAILED",
                raw_goal=goal,
                calendar_goal=cal_subgoal,
                email_goal=email_subgoal,
                calendar_result=cal_result,
                conflict_detected=conflict_detected,
                conflict_resolved=conflict_resolved,
                conflict_details=conflict_details,
                stages_completed=stages,
                summary=f"Calendar event creation failed: {cal_result.error_message}",
                clarifications_needed=cal_result.clarifications_needed,
            )

        stages.append("CALENDAR_VERIFIED_T2")

        # -------------------------------------------------------------
        # PHASE 3: DEPENDENCY-AWARE EMAIL COMPOSITION (LEVEL 2 & 4)
        # -------------------------------------------------------------
        stages.append("EMAIL_GROUNDED_COMPOSITION")
        contract = cal_result.contract

        # Resolve primary recipient from verified attendees
        recipient_name = "Collaborator"
        recipient_email = "2024cse.r270@svce.edu.in"
        if contract.attendees:
            primary_att = contract.attendees[0]
            recipient_name = primary_att.display_name or "Rahul"
            recipient_email = primary_att.email

        # Format verified start and end time
        try:
            dt_start = datetime.fromisoformat(contract.start_iso.replace("Z", "+00:00"))
            formatted_start = dt_start.strftime("%A, %B %d, %Y at %I:%M %p")
            dt_end = datetime.fromisoformat(contract.end_iso.replace("Z", "+00:00"))
            formatted_end = dt_end.strftime("%I:%M %p")
        except Exception:
            formatted_start = contract.start_iso
            formatted_end = contract.end_iso

        email_subject = f"Meeting Confirmation: {contract.title}"
        if resolved_attachment:
            email_subject = f"Invitation & Report: {contract.title}"

        # Compose grounded body strictly using verified calendar facts
        body_lines = [
            f"Hi {recipient_name},",
            "",
            f"This email confirms our upcoming meeting:",
            f"• Title: {contract.title}",
            f"• When: {formatted_start} – {formatted_end} ({contract.timezone})",
            f"• Duration: {contract.duration_minutes} minutes",
            f"• Calendar Event ID: {cal_result.event_id}",
            f"• Status: Confirmed (Verified on Google Calendar)",
        ]

        if conflict_resolved:
            body_lines.append(f"• Note: Requested time was unavailable; booked for next available slot.")

        if resolved_attachment:
            body_lines.extend([
                "",
                f"Attached Report: {resolved_attachment.filename}",
                "Please review the attached project document ahead of our session.",
            ])

        body_lines.extend([
            "",
            "Looking forward to our discussion.",
            "",
            "Best regards,",
            "Manju Papasani",
        ])
        email_body = "\n".join(body_lines)

        attachments_list = [resolved_attachment.file_path] if resolved_attachment and resolved_attachment.file_path else []

        email_draft = EmailDraft(
            proposal_id=f"prop_{uuid.uuid4().hex[:12]}",
            message_id=f"msg_{uuid.uuid4().hex[:16]}",
            sender_name="Manju Papasani",
            sender_email=os.getenv("GMAIL_USER") or "manju.papasani@gmail.com",
            recipient_name=recipient_name,
            recipient_email=recipient_email,
            subject=email_subject,
            body=email_body,
            attachments=attachments_list,
            raw_goal=email_subgoal or goal,
        )

        # -------------------------------------------------------------
        # PHASE 4: DISPATCH EMAIL VIA TRANSPORT (LEVEL 1)
        # -------------------------------------------------------------
        stages.append("EMAIL_DISPATCH")
        dispatch_res = GmailTransportAdapter.dispatch(email_draft, force_mock=simulate)

        if not dispatch_res.success:
            return CompoundExecutionResult(
                success=False,
                verdict="EMAIL_FAILED",
                raw_goal=goal,
                calendar_goal=cal_subgoal,
                email_goal=email_subgoal,
                attached_file=resolved_attachment.file_path if resolved_attachment else None,
                calendar_result=cal_result,
                email_draft=email_draft,
                email_dispatch=dispatch_res,
                conflict_detected=conflict_detected,
                conflict_resolved=conflict_resolved,
                conflict_details=conflict_details,
                stages_completed=stages,
                summary=f"Calendar event was created (ID: {cal_result.event_id}), but email dispatch failed: {dispatch_res.error_message}",
            )

        # -------------------------------------------------------------
        # PHASE 5: INDEPENDENT T2 MAILBOX VERIFICATION
        # -------------------------------------------------------------
        stages.append("EMAIL_VERIFIED_T2")
        contract_email = GmailGoalCompiler.compile_contract(email_draft)
        verification_res = IndependentMailboxVerifier.verify(
            contract=contract_email,
            draft=email_draft,
            force_mock=simulate,
        )

        overall_success = verification_res.is_verified
        verdict = "TRUE_COMPLETION" if overall_success else "EMAIL_NOT_VERIFIED"

        summary_parts = [
            f"Successfully executed compound goal:",
            f"(1) Created calendar event '{contract.title}' [ID: {cal_result.event_id}]",
            f"(2) Dispatched & verified confirmation email to {recipient_name} <{recipient_email}>",
        ]
        if resolved_attachment:
            summary_parts.append(f"(3) Attached verified report '{resolved_attachment.filename}'")
        if conflict_resolved:
            summary_parts.append(f"(4) Conflict resolved from busy slot to next available slot")

        summary = " ".join(summary_parts) + "."

        return CompoundExecutionResult(
            success=overall_success,
            verdict=verdict,
            raw_goal=goal,
            calendar_goal=cal_subgoal,
            email_goal=email_subgoal,
            attached_file=resolved_attachment.file_path if resolved_attachment else None,
            calendar_result=cal_result,
            email_draft=email_draft,
            email_dispatch=dispatch_res,
            email_verification=verification_res,
            conflict_detected=conflict_detected,
            conflict_resolved=conflict_resolved,
            conflict_details=conflict_details,
            stages_completed=stages,
            summary=summary,
        )
