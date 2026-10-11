"""
ZEYN_AI V1.0 Gmail Goal Understanding & Contract Compiler
Transforms natural language requests into structured email drafts and formal GoalContracts.
"""

from datetime import datetime, timezone
import hashlib
import json
import os
import random
import re
import string
from typing import Any, Dict, List, Optional
import httpx
from pydantic import BaseModel, Field

from src.zeyn.contracts.schema import (
    EvidenceRequirement,
    ExecutionConstraints,
    GoalContract,
    RiskPolicy,
    RiskTier,
    SuccessCondition,
    VerificationStrategy,
)
from src.zeyn.auth.google_oauth import GoogleOAuthManager
from src.zeyn.core.models import TrustLevel
from src.zeyn.workflows.gmail.attachment_resolver import AttachmentResolver
from src.zeyn.workflows.gmail.contacts import Contact, ContactDirectory
from src.zeyn.workflows.gmail.context_composer import ContextComposer, EmailFactContext
from src.zeyn.workflows.gmail.email_compiler import EmailContentCompiler
from src.zeyn.workflows.gmail.email_validator import EmailValidator
from src.zeyn.workflows.gmail.intent_parser import IntentParser, ParsedEmailIntent
from src.zeyn.workflows.gmail.recipient_resolver import RecipientResolver
from src.zeyn.workflows.gmail.risk_analyzer import EmailRiskAnalyzer
from src.zeyn.workflows.gmail.schema import (
    AuthorizationStatus,
    CanonicalEmailContract,
    EmailAction,
    EmailBody,
    EmailPriority,
    EmailSchedule,
    EmailTone,
    ResolutionStatus,
    ResolvedAttachment,
    ResolvedRecipient,
    ScheduleType,
    TemporalAnchor,
    ValidationStatus,
)
from src.zeyn.workflows.gmail.temporal_resolver import TemporalResolver


class EmailDraft(BaseModel):
    proposal_id: str
    message_id: str
    sender_email: str
    sender_name: str
    recipient_email: str
    recipient_name: str
    subject: str
    body: str
    attachments: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    raw_goal: str
    canonical_contract: Optional[Any] = None
    requires_human_approval: bool = False
    google_message_id: Optional[str] = None

    def compute_payload_hash(self) -> str:
        """Deterministic SHA-256 fingerprint of the email draft content and attachments."""
        att_str = ",".join(sorted(self.attachments))
        content_key = f"{self.message_id}:{self.sender_email}:{self.recipient_email}:{self.subject.strip()}:{self.body.strip()}:{att_str}"
        return hashlib.sha256(content_key.encode("utf-8")).hexdigest()


EmailDraft.model_rebuild()



class GmailGoalCompiler:
    """Understands natural language email instructions and compiles formal contracts."""

    @classmethod
    def compile_canonical(
        cls,
        raw_goal: str,
        sender_email: Optional[str] = None,
        sender_name: Optional[str] = None,
        now: Optional[datetime] = None,
        user_tz: str = "Asia/Kolkata",
        recipient_override: Optional[str] = None,
    ) -> CanonicalEmailContract:
        """
        Transforms natural language request into a typed CanonicalEmailContract according to
        ZEYN_AI Gmail Intelligence Blueprint v1.1.
        Deterministic pipeline:
        IntentParser -> (RecipientResolver + TemporalResolver + AttachmentResolver + EmailContentCompiler)
                     -> CanonicalEmailContract -> EmailValidator
        """
        # 1. Intent Parsing
        intent: ParsedEmailIntent = IntentParser.parse(raw_goal)

        # 2. Recipient Resolution
        rec_query = recipient_override or intent.recipient_query or ""
        recipient, rec_clarification = RecipientResolver.resolve(rec_query)


        # 3. Sender Resolution (Invariant: Sender strictly from authenticated Google account)
        default_acc = None
        try:
            default_acc = GoogleOAuthManager.get_default_connected_account()
        except Exception:
            default_acc = None

        auth_email = default_acc.user_email if default_acc else None

        s_email = sender_email
        s_name = sender_name
        if not s_email and intent.sender_query:
            if "@" in intent.sender_query:
                s_email = intent.sender_query
                contact = ContactDirectory.resolve_contact(intent.sender_query)
                if contact:
                    s_name = s_name or contact.name
                else:
                    user_part = intent.sender_query.split("@")[0]
                    clean_name = re.sub(r"[\d_.]+", " ", user_part).strip().title() or user_part.capitalize()
                    s_name = s_name or clean_name
            else:
                contact = ContactDirectory.resolve_contact(intent.sender_query)
                if contact:
                    s_email = contact.email
                    s_name = s_name or contact.name

        # Enforce authenticated account as primary source of sender identity
        s_email = s_email or auth_email or ContactDirectory.DEFAULT_SENDER_EMAIL
        s_name = s_name or (auth_email.split("@")[0].replace(".", " ").title() if auth_email else None) or ContactDirectory.DEFAULT_SENDER_NAME

        is_auth = False
        try:
            is_auth = GoogleOAuthManager.is_account_authorized(s_email)
        except Exception:
            is_auth = False

        sender = ResolvedRecipient(
            display_name=s_name,
            email=s_email,
            resolution_status=ResolutionStatus.RESOLVED if s_email else ResolutionStatus.UNRESOLVED,
            resolution_source="EXPLICIT_INPUT" if sender_email else ("OAUTH_CONNECTED" if auth_email else "USER_CONFIG"),
            authorization_status=AuthorizationStatus.AUTHORIZED if is_auth else AuthorizationStatus.PENDING_APPROVAL
        )

        # 4. Temporal Normalization (Problem 3: Send Time vs Content Time)
        send_temporal_anchor: Optional[TemporalAnchor] = None
        if intent.send_temporal_phrase:
            send_temporal_anchor = TemporalResolver.resolve(intent.send_temporal_phrase, now=now, user_tz=user_tz)

        content_temporal_anchors: List[TemporalAnchor] = []
        for ctp in intent.content_temporal_phrases:
            c_anc = TemporalResolver.resolve(ctp, now=now, user_tz=user_tz)
            if c_anc:
                content_temporal_anchors.append(c_anc)

        temporal_anchor: Optional[TemporalAnchor] = None
        if intent.temporal_phrase or any(w in raw_goal.lower() for w in ["today", "tomorrow", "yesterday", "tonight", "next", "this", "in "]):
            query_for_temporal = intent.temporal_phrase or raw_goal
            temporal_anchor = TemporalResolver.resolve(query_for_temporal, now=now, user_tz=user_tz)

        if not send_temporal_anchor and intent.schedule_type == ScheduleType.SCHEDULED and temporal_anchor:
            send_temporal_anchor = temporal_anchor
        if not content_temporal_anchors and intent.schedule_type == ScheduleType.IMMEDIATE and temporal_anchor:
            content_temporal_anchors.append(temporal_anchor)

        # 5. Scheduling
        active_sched_anchor = send_temporal_anchor or temporal_anchor
        if intent.schedule_type == ScheduleType.SCHEDULED:
            sched_dt = active_sched_anchor.resolved_iso if (active_sched_anchor and not active_sched_anchor.is_ambiguous) else None
            schedule = EmailSchedule(
                type=ScheduleType.SCHEDULED,
                datetime=sched_dt,
                timezone=user_tz
            )
        elif intent.schedule_type == ScheduleType.RECURRING:
            schedule = EmailSchedule(
                type=ScheduleType.RECURRING,
                timezone=user_tz
            )
        elif intent.schedule_type == ScheduleType.CONDITIONAL:
            schedule = EmailSchedule(
                type=ScheduleType.CONDITIONAL,
                condition=intent.schedule_condition,
                timezone=user_tz
            )
        else:
            schedule = EmailSchedule(
                type=ScheduleType.IMMEDIATE,
                timezone=user_tz
            )

        # 6. Attachment Resolution
        resolved_attachments: List[ResolvedAttachment] = []
        att_clarifications: List[str] = []
        for att_q in intent.attachment_queries:
            att, att_clar = AttachmentResolver.resolve_attachment(att_q)
            resolved_attachments.append(att)
            if att_clar:
                att_clarifications.append(att_clar)

        # 7. Context Extraction & Controlled Composition
        composed_context = ContextComposer.compose(
            raw_goal=raw_goal,
            intent=intent,
            recipient=recipient,
            sender=sender,
            temporal_anchor=temporal_anchor,
            attachments=resolved_attachments,
            content_temporal_anchors=content_temporal_anchors,
            send_temporal_anchor=send_temporal_anchor,
            reference_now=now,
        )

        # 8. Content Compilation (Subject & Body)
        subject = EmailContentCompiler.compile_subject(
            explicit_subject=intent.explicit_subject,
            body_core=intent.body_core,
            raw_goal=raw_goal,
            tone=intent.tone,
            recipient=recipient,
            context=composed_context
        )

        body = EmailContentCompiler.compile_body(
            body_core=intent.body_core,
            raw_goal=raw_goal,
            recipient=recipient,
            sender_name=s_name,
            tone=intent.tone,
            temporal_expr=temporal_anchor.original_expression if temporal_anchor else None,
            context=composed_context
        )

        # 9. Salt and Contract ID
        contract_id = f"GMAIL-V11-{hashlib.sha256((raw_goal + s_email + (recipient.email or 'unknown')).encode()).hexdigest()[:12].upper()}"

        # 10. Gather initial clarifications
        clarifications: List[str] = []
        if rec_clarification:
            clarifications.append(rec_clarification)
        if intent.clarification_question and intent.clarification_question not in clarifications:
            if not (recipient and recipient.email and "who should i send it to" in intent.clarification_question.lower()):
                clarifications.append(intent.clarification_question)


        for ac in att_clarifications:
            if ac not in clarifications:
                clarifications.append(ac)
        if temporal_anchor and temporal_anchor.is_ambiguous and temporal_anchor.ambiguity_reason:
            if temporal_anchor.ambiguity_reason not in clarifications:
                clarifications.append(temporal_anchor.ambiguity_reason)
        if send_temporal_anchor and send_temporal_anchor.is_ambiguous and send_temporal_anchor.ambiguity_reason:
            if send_temporal_anchor.ambiguity_reason not in clarifications:
                clarifications.append(send_temporal_anchor.ambiguity_reason)
        if intent.is_unclear_scheduling_intent:
            q_sched = "Do you want me to send the email now, or schedule it for next week? If scheduled, what day and time?"
            if q_sched not in clarifications:
                clarifications.append(q_sched)

        contract = CanonicalEmailContract(
            contract_id=contract_id,
            action=intent.action,
            sender=sender,
            recipient=recipient,
            subject=subject,
            body=body,
            schedule=schedule,
            send_schedule=schedule,
            temporal_anchor=temporal_anchor,
            content_temporal_references=content_temporal_anchors,
            attachments=resolved_attachments,
            tone=intent.tone,
            priority=intent.priority,
            requires_human_approval=True,
            validation_status=ValidationStatus.VALID,
            clarification_questions=clarifications,
            composed_context=composed_context,
            raw_goal=raw_goal
        )

        # 11. Email Validation
        val_status, val_issues = EmailValidator.validate(contract)
        contract.validation_status = val_status
        for issue in val_issues:
            if issue not in contract.clarification_questions:
                contract.clarification_questions.append(issue)

        # 12. Risk-Based Authorization Assessment
        risk = EmailRiskAnalyzer.evaluate(contract, raw_goal=raw_goal)
        contract.risk_assessment = risk
        contract.requires_human_approval = risk.requires_approval

        return contract

    @classmethod
    def compile_draft(
        cls,
        raw_goal: str,
        sender_email: Optional[str] = None,
        sender_name: Optional[str] = None,
        now: Optional[datetime] = None,
        user_tz: str = "Asia/Kolkata",
        recipient_override: Optional[str] = None,
    ) -> EmailDraft:
        """Alias for compile_from_natural_language."""
        return cls.compile_from_natural_language(
            raw_goal=raw_goal,
            sender_email=sender_email,
            sender_name=sender_name,
            now=now,
            user_tz=user_tz,
            recipient_override=recipient_override,
        )

    @classmethod
    def compile_from_natural_language(
        cls,
        raw_goal: str,
        sender_email: Optional[str] = None,
        sender_name: Optional[str] = None,
        now: Optional[datetime] = None,
        user_tz: str = "Asia/Kolkata",
        recipient_override: Optional[str] = None,
    ) -> EmailDraft:
        """
        Parses user intent, resolves contact address, drafts professional Subject and Body.
        Compiles via the Canonical Blueprint v1.1 pipeline while returning an EmailDraft
        for backward compatibility.
        """
        canonical = cls.compile_canonical(
            raw_goal=raw_goal,
            sender_email=sender_email,
            sender_name=sender_name,
            now=now,
            user_tz=user_tz,
            recipient_override=recipient_override,
        )


        # LLM override if explicitly requested in raw_goal
        if any(k in raw_goal.lower() for k in ["using llm"]):
            llm_draft = cls.draft_with_llm(
                raw_goal,
                canonical.recipient.display_name,
                canonical.recipient.email or "2024cse.r270@svce.edu.in",
                canonical.sender.display_name,
                canonical.sender.email
            )
            if llm_draft and "subject" in llm_draft and "body" in llm_draft:
                canonical.subject = llm_draft["subject"]
                canonical.body.content = llm_draft["body"]

        salt = "".join(random.choices(string.ascii_uppercase + string.digits, k=6))
        message_id = f"MSG-2026-GMAIL-{salt}"
        proposal_id = f"PROP-{hashlib.sha256((raw_goal + message_id).encode()).hexdigest()[:12]}"

        # Recipient address fallback if needed
        rec_email = canonical.recipient.email
        if not rec_email and canonical.recipient.resolution_status != ResolutionStatus.AMBIGUOUS:
            m_em = re.search(r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})", raw_goal)
            if m_em:
                rec_email = m_em.group(1).lower()

        return EmailDraft(
            proposal_id=proposal_id,
            message_id=message_id,
            sender_email=canonical.sender.email,
            sender_name=canonical.sender.display_name,
            recipient_email=rec_email,
            recipient_name=canonical.recipient.display_name,
            subject=canonical.subject,
            body=canonical.body.content,
            raw_goal=raw_goal,
            canonical_contract=canonical,
            requires_human_approval=canonical.requires_human_approval
        )


    @classmethod
    def draft_with_llm(
        cls,
        raw_goal: str,
        rec_name: str,
        rec_email: str,
        sender_name: str,
        sender_email: str
    ) -> Optional[Dict[str, str]]:
        """Invokes LLM (Mistral Codestral) to compose a professional email draft."""
        api_key = os.getenv("MISTRAL_API_KEY")
        if not api_key:
            return None
        url = "https://api.mistral.ai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        system_prompt = (
            "You are TaskPilot in ZEYN_AI, an executive AI assistant. "
            "Draft a formal, polished, respectful email based on the user's intent."
        )
        user_prompt = f"""
User Goal: {raw_goal}
Sender: {sender_name} ({sender_email})
Recipient: {rec_name} ({rec_email})

Instructions:
1. Subject line must be concise, descriptive, and professional.
2. Salutation: Respectfully address {rec_name} (e.g. 'Dear {rec_name},').
3. Body: Clearly convey the request/message in a polished, courteous manner.
4. If this is a leave/holiday request to HR or a manager, ensure smooth coverage/continuity is mentioned and express gratitude.
5. Sign off professionally as {sender_name}.

Output ONLY a raw JSON object with keys:
"subject": string
"body": string
Do not output markdown codeblocks.
"""
        payload = {
            "model": "codestral-latest",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.2,
            "response_format": {"type": "json_object"}
        }
        try:
            with httpx.Client(timeout=15) as client:
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                    clean_content = content.strip()
                    if "```json" in clean_content:
                        clean_content = clean_content.split("```json")[1].split("```")[0].strip()
                    elif "```" in clean_content:
                        clean_content = clean_content.split("```")[1].split("```")[0].strip()
                    return json.loads(clean_content)
        except Exception:
            pass
        return None

    @classmethod
    def compile_contract(
        cls,
        draft: EmailDraft,
        canonical: Optional[CanonicalEmailContract] = None
    ) -> GoalContract:
        """
        Compiles the EmailDraft into an enforceable GoalContract with Tier-2 independent verification.
        Preserves canonical contract specification in parameters.
        """
        checksum = draft.compute_payload_hash()
        canonical_obj = canonical or getattr(draft, "canonical_contract", None)
        canonical_dict = canonical_obj.model_dump(mode="json") if canonical_obj else None

        success_condition = SuccessCondition(
            description=f"Message '{draft.message_id}' exists in authoritative Sent mailbox addressed to '{draft.recipient_email}' with matching payload checksum.",
            verification_strategy=VerificationStrategy.INDEPENDENT_READ_BACK,
            required_trust_level=TrustLevel.T2,
            target_path=f"/api/v1/emails/{draft.message_id}",
            expected_status_code=200,
            expected_field="status",
            expected_value="DELIVERED"
        )

        evidence_requirement = EvidenceRequirement(
            source_type="INDEPENDENT_MAILBOX_STORE",
            min_trust_level=TrustLevel.T2,
            target_field="payload_checksum",
            expected_status=checksum
        )

        contract = GoalContract(
            raw_goal=draft.raw_goal,
            target_url="gmail://messages/send",
            risk_tier=RiskTier.MEDIUM,
            risk_policy=RiskPolicy(
                max_allowed_risk=RiskTier.HIGH,
                require_human_authorization_for_high_risk=True
            ),
            constraints=ExecutionConstraints(
                timeout_seconds=20,
                max_steps=5,
                max_recovery_attempts=3
            ),
            permissions=["email:send", "email:sent_read"],
            allowed_tools=["GMAIL_SEND_MESSAGE", "MAILBOX_SENT_LOOKUP"],
            forbidden_actions=["email:delete", "email:forward_all"],
            success_conditions=[success_condition],
            evidence_requirements=[evidence_requirement],
            workflow="GMAIL_SEND",
            parameters={
                "proposal_id": draft.proposal_id,
                "message_id": draft.message_id,
                "sender_email": draft.sender_email,
                "sender_name": draft.sender_name,
                "recipient_email": draft.recipient_email,
                "recipient_name": draft.recipient_name,
                "subject": draft.subject,
                "body": draft.body,
                "payload_checksum": checksum,
                "canonical_contract": canonical_dict
            }
        )
        contract.validate_contract()
        return contract

