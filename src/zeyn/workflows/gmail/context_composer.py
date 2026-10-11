"""
ZEYN_AI Gmail Natural-Language Intelligence v1.1 — Context Composer
Bridges Intent Parsing and Email Generation.

Extracts, structures, and preserves all meaningful facts explicitly supplied by the user:
- WHO: Recipient name and identity
- WHY: Purpose of the email (follow-up, project update, meeting coordination, review request, reschedule)
- WHAT: Core accomplishment or statement
- IMPORTANT DETAILS: Relevant technical details, components, completed tests
- DATES/TIMES: Temporal expressions and schedules
- REQUESTS: Explicit requests (review, feedback, meeting availability)
- REASONS: Explicit rationale
- NEXT STEPS: Upcoming milestones (e.g. Calendar integration)
- EXPECTED RESPONSE: Expected feedback or confirmation
- ATTACHMENTS: Resolved attachment files
- TONE: Professional, formal, casual, friendly

Rules:
1. Zero Hallucination: Extract and preserve all meaningful facts explicitly supplied by the user.
2. No Fabrications: Never invent dates, metrics, architecture details, or results.
3. Controlled Elaboration: Context expansion is strictly a natural restatement, organization, or
   elaboration of facts present in user intent and trusted context.
4. Casual Conciseness: For casual emails, remain concise and conversational.
"""

from datetime import datetime
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.zeyn.workflows.gmail.intent_parser import ParsedEmailIntent
from src.zeyn.workflows.gmail.schema import (
    EmailTone,
    ResolvedAttachment,
    ResolvedRecipient,
    ScheduleType,
    TemporalAnchor,
)


class EmailFactContext(BaseModel):
    """
    Structured representation of explicit facts extracted from the user request
    and surrounding trusted execution context.
    """
    who_name: str
    who_display: str
    recipient_email: Optional[str] = None
    sender_name: str = "Manju Papasani"
    project_topic: Optional[str] = None
    why_purpose: str = "general_communication"
    what_core: Optional[str] = None
    completed_work: List[str] = Field(default_factory=list)
    important_details: List[str] = Field(default_factory=list)
    dates_and_times: List[str] = Field(default_factory=list)
    temporal_anchor: Optional[TemporalAnchor] = None
    send_schedule_anchor: Optional[TemporalAnchor] = None
    content_temporal_references: List[TemporalAnchor] = Field(default_factory=list)
    reference_now: Optional[datetime] = None
    resolved_date: Optional[str] = None
    resolved_time: Optional[str] = None
    resolved_datetime: Optional[str] = None
    resolved_iso: Optional[str] = None
    timezone: str = "Asia/Kolkata"
    resolved_explicit_date: Optional[str] = None
    natural_plus_explicit_date: Optional[str] = None
    requests: List[str] = Field(default_factory=list)
    reasons: List[str] = Field(default_factory=list)
    next_steps: List[str] = Field(default_factory=list)
    expected_response: Optional[str] = None
    attachments: List[str] = Field(default_factory=list)
    tone: EmailTone = EmailTone.PROFESSIONAL
    raw_goal: str


class ContextComposer:
    """
    Composes structured factual context between Intent Parsing and Email Generation.
    Guarantees zero factual invention while capturing complete semantic richness.
    """

    @classmethod
    def compose(
        cls,
        raw_goal: str,
        intent: ParsedEmailIntent,
        recipient: ResolvedRecipient,
        sender: Optional[ResolvedRecipient] = None,
        temporal_anchor: Optional[TemporalAnchor] = None,
        attachments: Optional[List[ResolvedAttachment]] = None,
        content_temporal_anchors: Optional[List[TemporalAnchor]] = None,
        send_temporal_anchor: Optional[TemporalAnchor] = None,
        reference_now: Optional[datetime] = None,
    ) -> EmailFactContext:
        lower_goal = raw_goal.strip().lower()
        sender_name = sender.display_name if sender and sender.display_name else "Manju Papasani"

        # 1. WHO
        who_display = recipient.display_name or "there"
        # Extract first name or title
        if any(t in who_display.lower() for t in ["prof", "dr."]):
            who_name = who_display
        else:
            who_name = who_display.split()[0] if who_display else "there"

        # 2. PROJECT / TOPIC
        project_topic: Optional[str] = None
        proj_match = re.search(
            r"\b(?:regarding|about|on|for)\s+(?:the\s+)?([A-Za-z0-9_]+(?:\s+project)?)\b",
            raw_goal,
            re.IGNORECASE,
        )
        if proj_match:
            cand = proj_match.group(1).strip()
            if cand.lower().startswith("a "):
                cand = cand[2:].strip()
            if cand.lower() not in {"an", "a", "the", "tomorrow", "this", "my", "your", "our", "their", "its"}:
                project_topic = cand
        if not project_topic and "zeyn_ai" in lower_goal:
            project_topic = "ZEYN_AI project"
        elif not project_topic and "project" in lower_goal:
            project_topic = "project"
        elif project_topic and not project_topic.lower().endswith("project") and not project_topic.lower().endswith("system"):
            project_topic = f"{project_topic} project"

        # 3. WHY (Purpose)
        why_purpose = "general_communication"
        is_stating_availability = any(w in lower_goal for w in ["i'll be available", "i will be available", "i am available", "i'm available", "im available"])
        is_unavailable = any(w in lower_goal for w in ["unavailable", "unable to attend", "won't be able to attend", "wont be able to attend", "cannot attend", "can't attend"])
        if is_unavailable:
            why_purpose = "absence_notification"
        elif getattr(intent, "communicative_act", None) == "REVIEW_REQUEST" or ("review" in lower_goal or "feedback" in lower_goal or "needs changing" in lower_goal):
            why_purpose = "review_request"
        elif getattr(intent, "communicative_act", None) == "INQUIRY" or any(w in lower_goal for w in ["ask whether", "ask if", "inquire", "confirm whether"]):
            if (re.search(r"\bavailable\b", lower_goal) or "availability" in lower_goal or "discussion" in lower_goal) and not is_stating_availability:
                why_purpose = "meeting_coordination"
            else:
                why_purpose = "inquiry"
        elif getattr(intent, "communicative_act", None) == "RESCHEDULE_REQUEST" or ("moved to" in lower_goal or "reschedul" in lower_goal):
            why_purpose = "meeting_reschedule"
        elif getattr(intent, "communicative_act", None) == "ACTION_REQUEST" or ("check whether" in lower_goal or "check if" in lower_goal):
            why_purpose = "action_request"
        elif "follow-up" in lower_goal or "follow up" in lower_goal:
            why_purpose = "project_follow_up"
        elif (re.search(r"\bavailable\b", lower_goal) or "availability" in lower_goal or "discussion" in lower_goal) and not is_stating_availability:
            why_purpose = "meeting_coordination"
        elif is_stating_availability:
            why_purpose = "availability_update"
        elif "extension" in lower_goal:
            why_purpose = "extension_request"
        elif "internship" in lower_goal:
            why_purpose = "internship_announcement"
        elif "leave" in lower_goal or "sick" in lower_goal:
            why_purpose = "leave_request"
        elif "thank" in lower_goal or "grateful" in lower_goal or "appreciat" in lower_goal:
            why_purpose = "appreciation"
        elif "just testing" in lower_goal or "testing the new" in lower_goal or "testing zeyn_ai" in lower_goal or "gmail test" in lower_goal:
            why_purpose = "system_test_update"
        elif "successfully tested" in lower_goal or "next step" in lower_goal or "integration is complete" in lower_goal or "integration complete" in lower_goal:
            why_purpose = "integration_progress_update"
        elif "progress update" in lower_goal or "project progress" in lower_goal or "progressing" in lower_goal:
            why_purpose = "project_progress_update"
        elif ("project update" in lower_goal or "update" in lower_goal) and not any(w in lower_goal for w in ["ask", "tell you", "review", "feedback"]):
            why_purpose = "project_progress_update"


        # 4. COMPLETED WORK & IMPORTANT DETAILS
        completed_work: List[str] = []
        important_details: List[str] = []
        requests: List[str] = []
        from src.zeyn.intelligence.proposition_extractor import SemanticPropositionExtractor

        # Pattern: "mention that ... [have been completed successfully]"
        mention_match = re.search(
            r"\bmention\s+that\s+(.*?)(?:\s*,?\s*and\s+(?:that\s+)?(?:(?:the\s+)?next\s+step\b|[A-Za-z0-9_\s]+\s+is\s+next\b)|\s*\.?$)",
            raw_goal,
            re.IGNORECASE,
        )
        if mention_match:
            mention_clause = SemanticPropositionExtractor.clean_meta_instructions(mention_match.group(1).strip())
            # Split items joined by comma or 'and'
            parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", mention_clause)
            for p in parts:
                clean_p = re.sub(
                    r"\b(?:have\s+been|has\s+been|are|is)\s+(?:completed|tested|verified|working)\s+(?:successfully|properly)?\b",
                    "",
                    p,
                    flags=re.IGNORECASE,
                ).strip()
                clean_p = re.sub(r"^(?:the|that)\s+", "", clean_p, flags=re.IGNORECASE).strip()
                clean_p = SemanticPropositionExtractor.clean_meta_instructions(clean_p).strip(". ")
                if clean_p and clean_p.lower() not in {"use a professional tone", "keep it professional"}:
                    completed_work.append(clean_p)
            important_details.append(mention_clause)

        # Pattern: "saying [that] ... [is complete / working successfully]"
        saying_match = re.search(
            r"\bsaying\s+(?:that\s+)?(.*?)(?:\s*,?\s*and\s+(?:that\s+)?(?:the\s+)?next\s+step\b|\s*\.?$)",
            raw_goal,
            re.IGNORECASE,
        )
        if saying_match and not completed_work:
            saying_clause = SemanticPropositionExtractor.clean_meta_instructions(saying_match.group(1).strip())
            # Check for multiple milestones joined by 'and'
            sub_clauses = re.split(r",\s*(?:and\s+)?|\s+and\s+(?:that\s+)?", saying_clause)
            for sc in sub_clauses:
                clean_sc = sc.strip()
                clean_sc = re.sub(r"^(?:the|that)\s+", "", clean_sc, flags=re.IGNORECASE).strip()
                clean_sc = SemanticPropositionExtractor.clean_meta_instructions(clean_sc).strip(". ")
                if clean_sc:
                    completed_work.append(clean_sc)
            important_details.append(saying_clause)

        # Pattern: Directives via SemanticPropositionExtractor ('tell him', 'inform them', 'say that', etc.)
        prop_res = SemanticPropositionExtractor.extract(raw_goal)
        if prop_res.has_directive and prop_res.normalized_proposition:
            clean_p = prop_res.normalized_proposition.rstrip(".")
            if why_purpose in ["review_request", "inquiry", "meeting_reschedule", "action_request"]:
                if clean_p not in requests:
                    requests.append(clean_p)
                important_details.append(clean_p)
            elif not completed_work:
                completed_work.append(clean_p)
                important_details.append(clean_p)

        # 5. NEXT STEPS
        next_steps: List[str] = []
        next_step_match = re.search(
            r"\bnext\s+(?:step|phase|milestone)\s+is\s+(?:the\s+)?([^.,]+)",
            raw_goal,
            re.IGNORECASE,
        )
        if not next_step_match:
            next_step_match = re.search(
                r"\b([A-Za-z0-9_\s]+?)\s+is\s+next\b",
                raw_goal,
                re.IGNORECASE,
            )
        if next_step_match:
            ns = next_step_match.group(1).strip()
            ns = re.sub(r"^(?:the|that|and)\s+", "", ns, flags=re.IGNORECASE).strip()
            # Strip trailing directives
            ns = re.sub(r"\b(?:use|keep|with)\s+.*$", "", ns, flags=re.IGNORECASE).strip()
            if ns:
                next_steps.append(ns)

        # 6. REQUESTS & EXPECTED RESPONSE
        expected_response: Optional[str] = None

        if not requests:
            if "review" in lower_goal and "feedback" in lower_goal:
                requests.append("review the latest project implementation")
                expected_response = "share feedback when they have time"
            elif "review" in lower_goal:
                requests.append("review project updates")
        elif "ask whether they are available" in lower_goal or "ask if they are available" in lower_goal:
            requests.append("check availability for a project discussion")
            expected_response = "confirm availability"
        elif why_purpose == "leave_request":
            requests.append("request approval for sick leave")
            expected_response = "grant leave approval"

        # 7. DATES & TIMES (Distinguish Send Time vs Content Time)
        content_refs: List[TemporalAnchor] = content_temporal_anchors or []
        dates_and_times: List[str] = []

        if content_refs:
            for c_anc in content_refs:
                dates_and_times.append(c_anc.original_expression)
            ref_anc = content_refs[0]
            resolved_date = ref_anc.resolved_date
            resolved_time = ref_anc.resolved_time
            resolved_datetime = ref_anc.resolved_datetime
            resolved_iso = ref_anc.resolved_iso
            resolved_tz = ref_anc.timezone
            resolved_explicit_date = ref_anc.formatted_explicit
            natural_plus_explicit_date = ref_anc.formatted_natural_explicit
        elif send_temporal_anchor and not content_refs and intent.schedule_type == ScheduleType.SCHEDULED:
            # The temporal expression belongs strictly to the send schedule, NOT the email body! (Problem 3 / Test 1)
            dates_and_times.append(send_temporal_anchor.original_expression)
            resolved_date = None
            resolved_time = None
            resolved_datetime = None
            resolved_iso = None
            resolved_tz = send_temporal_anchor.timezone if send_temporal_anchor else "Asia/Kolkata"
            resolved_explicit_date = None
            natural_plus_explicit_date = None
        elif temporal_anchor:
            dates_and_times.append(temporal_anchor.original_expression)
            resolved_date = temporal_anchor.resolved_date
            resolved_time = temporal_anchor.resolved_time
            resolved_datetime = temporal_anchor.resolved_datetime
            resolved_iso = temporal_anchor.resolved_iso
            resolved_tz = temporal_anchor.timezone
            resolved_explicit_date = temporal_anchor.formatted_explicit
            natural_plus_explicit_date = temporal_anchor.formatted_natural_explicit
            content_refs = [temporal_anchor]
        else:
            time_m = re.search(
                r"\b(?:tomorrow(?:\s+afternoon|\s+evening|\s+morning|\s+at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?)?|in\s+\d+\s+days?|next\s+week|monday(?:\s+at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?)?)\b",
                raw_goal,
                re.IGNORECASE,
            )
            if time_m:
                dates_and_times.append(time_m.group(0).strip())
            resolved_date = None
            resolved_time = None
            resolved_datetime = None
            resolved_iso = None
            resolved_tz = "Asia/Kolkata"
            resolved_explicit_date = None
            natural_plus_explicit_date = None

        # 8. ATTACHMENTS
        att_filenames: List[str] = []
        if attachments:
            att_filenames = [a.filename for a in attachments if a.filename]

        # 9. REASONS
        reasons: List[str] = []
        if "sick" in lower_goal or "fever" in lower_goal or "unwell" in lower_goal:
            reasons.append("feeling unwell")
        elif "exam" in lower_goal:
            reasons.append("an upcoming exam")
        elif "weather" in lower_goal or "rain" in lower_goal:
            reasons.append("inclement weather")
        elif "traffic" in lower_goal:
            reasons.append("heavy traffic")
        else:
            reason_m = re.search(r"\b(?:because\s+of|due\s+to|because|since)\s+(?:an?\s+|the\s+)?([A-Za-z0-9_\s-]+?)(?:\s+(?:and\s+|with\s+|tomorrow|today|\.|\,)|$)", raw_goal, re.IGNORECASE)
            if reason_m:
                cand_r = reason_m.group(1).strip()
                if cand_r and cand_r.lower() not in {"of", "the", "a", "an"}:
                    reasons.append(cand_r)


        # 10. WHAT CORE (Fallback or Summary)
        what_core = intent.body_core or raw_goal

        return EmailFactContext(
            who_name=who_name,
            who_display=who_display,
            recipient_email=recipient.email,
            sender_name=sender_name,
            project_topic=project_topic,
            why_purpose=why_purpose,
            what_core=what_core,
            completed_work=completed_work,
            important_details=important_details,
            dates_and_times=dates_and_times,
            temporal_anchor=temporal_anchor,
            send_schedule_anchor=send_temporal_anchor,
            content_temporal_references=content_refs,
            resolved_date=resolved_date,
            resolved_time=resolved_time,
            resolved_datetime=resolved_datetime,
            resolved_iso=resolved_iso,
            timezone=resolved_tz,
            resolved_explicit_date=resolved_explicit_date,
            natural_plus_explicit_date=natural_plus_explicit_date,
            requests=requests,
            reasons=reasons,
            next_steps=next_steps,
            expected_response=expected_response,
            attachments=att_filenames,
            tone=intent.tone,
            raw_goal=raw_goal,
            reference_now=reference_now,
        )
