"""
ZEYN_AI Gmail Workflow — Semantic Completeness & Email Composition Plan
Enforces communicative completeness:
An email must be CONCISE + COMPLETE + FACTUAL.

Prevents fragmentary or broken outputs like "Their help with the project and wishing them a good day."
while ensuring no verbose boilerplate is added unnecessarily.
"""

from enum import Enum
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.zeyn.workflows.gmail.schema import EmailTone, ResolvedRecipient


class EmailCompositionPurpose(str, Enum):
    THANK_YOU = "THANK_YOU"
    LEAVE_REQUEST = "LEAVE_REQUEST"
    DELAY_NOTIFICATION = "DELAY_NOTIFICATION"
    DISCUSSION_AVAILABILITY = "DISCUSSION_AVAILABILITY"
    MEETING_RESCHEDULE = "MEETING_RESCHEDULE"
    MEETING_CONFIRMATION = "MEETING_CONFIRMATION"
    MEETING_ABSENCE = "MEETING_ABSENCE"
    REVIEW_REQUEST = "REVIEW_REQUEST"
    STATUS_UPDATE = "STATUS_UPDATE"
    EXTENSION_REQUEST = "EXTENSION_REQUEST"
    GENERAL_COMMUNICATION = "GENERAL_COMMUNICATION"


class EmailCompositionPlan(BaseModel):
    """
    Structured plan outlining required semantic components before composition.
    """
    purpose: EmailCompositionPurpose = EmailCompositionPurpose.GENERAL_COMMUNICATION
    recipient: ResolvedRecipient
    sender_name: str = "Manju Papasani"
    context: Optional[str] = None             # project, meeting, interview
    main_information: str                     # core statement or accomplishment
    important_details: List[str] = Field(default_factory=list) # reason, location
    request: Optional[str] = None             # feedback, confirmation, extension
    next_step: Optional[str] = None           # follow-up, meeting
    date_time: Optional[str] = None           # resolved date or time
    reason: Optional[str] = None              # grounded reason (e.g. elections, weather)
    tone: EmailTone = EmailTone.PROFESSIONAL
    closing: Optional[str] = None             # good wishes, regards

    def get_required_keywords(self) -> List[str]:
        reqs = []
        if self.purpose == EmailCompositionPurpose.THANK_YOU:
            reqs.append("thank")
        elif self.purpose == EmailCompositionPurpose.LEAVE_REQUEST:
            reqs.append("leave")
        elif self.purpose == EmailCompositionPurpose.DELAY_NOTIFICATION:
            reqs.extend(["late", "weather"] if self.reason and "weather" in self.reason else ["late"])
        elif self.purpose == EmailCompositionPurpose.DISCUSSION_AVAILABILITY:
            reqs.extend(["available", "discussion"])
        elif self.purpose == EmailCompositionPurpose.MEETING_RESCHEDULE:
            reqs.append("rescheduled")
        elif self.purpose == EmailCompositionPurpose.REVIEW_REQUEST:
            reqs.append("review")
        return reqs


class CompletenessValidationResult(BaseModel):
    is_complete: bool
    omissions: List[str] = Field(default_factory=list)
    leaked_instructions: List[str] = Field(default_factory=list)
    score: float = 1.0


class EmailCompletenessValidator:
    """
    Verifies that the generated email covers all required semantic components
    without fragmentary sentences or instruction leakage.
    """

    @classmethod
    def validate_plan_and_content(
        cls,
        plan: EmailCompositionPlan,
        subject: str,
        body: str
    ) -> CompletenessValidationResult:
        full_text = f"{subject}\n{body}".lower()
        omissions: List[str] = []
        leaked_instructions: List[str] = []

        # 1. Purpose Preserved
        req_kws = plan.get_required_keywords()
        for kw in req_kws:
            if kw not in full_text:
                omissions.append(f"Purpose keyword '{kw}' missing from email.")

        # 2. Reason Preserved (if grounded in plan)
        if plan.reason:
            clean_reason = plan.reason.lower()
            if "election" in clean_reason and "election" not in full_text:
                omissions.append("Grounded reason 'elections' missing from email.")
            elif "traffic" in clean_reason and "traffic" not in full_text:
                omissions.append("Grounded reason 'traffic' missing from email.")
            elif "weather" in clean_reason and ("weather" not in full_text and "rain" not in full_text):
                omissions.append("Grounded reason 'weather' missing from email.")

        # 3. Fragmentary/Grammatical check
        # An email body must have at least 2 non-empty lines and form coherent sentences
        body_lines = [l.strip() for l in body.split("\n") if l.strip()]
        if len(body_lines) < 2:
            omissions.append("Email body is too brief or fragmentary (less than 2 lines).")

        # Fragmentary sentence check (e.g. conjunction-led fragments or unexpanded clauses)
        for line in body_lines:
            clean_l = line.strip().lower()
            if re.match(r"^(?:and|or|but|because|so)\s+", clean_l):
                omissions.append(f"Detected unexpanded fragmentary sentence starting with conjunction: '{line}'")
            elif re.match(r"^(?:recipient\s+to|team\s+to|him\s+to|her\s+to|them\s+to)\s+", clean_l):
                omissions.append(f"Detected unexpanded imperative fragment: '{line}'")
            elif clean_l in [
                "helping with the project.",
                "their help with the project and wishing them a good day.",
                "an extension on the project.",
                "they received the zeyn report.",
            ]:
                omissions.append(f"Detected unexpanded fragmentary sentence in email body: '{line}'")

        # 4. Instruction text and perspective leakage check
        leakage_patterns = [
            r"\b(?:send\s+him\s+an\s+email|send\s+her\s+an\s+email|send\s+them\s+an\s+email)\b",
            r"\b(?:send\s+an\s+email|send\s+a\s+mail|send\s+email)\b",
            r"\b(?:email\s+him|email\s+her|email\s+them)\b",
            r"\bkeep\s+it\s+(?:formal|casual|natural|professional|short|concise|polite|warm|academic)\b",
            r"\buse\s+(?:an?\s+)?(?:concise|formal|casual|professional|polite|warm|academic)\s+tone\b",
            r"\bdo\s+not\s+(?:add|invent|include)\s+(?:any\s+)?(?:facts|details)\b",
            r"\bfocused\s+only\s+on\s+this\s+request\b",
            r"\bthe\s+project\s+is\s+zeyn\b",
            r"\btell\s+you\b",
            r"\bask\s+you\b",
        ]
        for lp in leakage_patterns:
            m = re.search(lp, full_text)
            if m:
                leaked_instructions.append(f"Instruction text leaked into body: '{m.group(0)}'")

        is_complete = len(omissions) == 0 and len(leaked_instructions) == 0
        score = max(0.0, 1.0 - (len(omissions) * 0.2 + len(leaked_instructions) * 0.3))

        return CompletenessValidationResult(
            is_complete=is_complete,
            omissions=omissions,
            leaked_instructions=leaked_instructions,
            score=score
        )
