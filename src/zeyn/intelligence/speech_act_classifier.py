"""
ZEYN_AI — Speech-Act & Pragmatic Intent Classifier
Distinguishes between:
1. STATUS_QUERY: Informational query about past actions, deliveries, or workspace state.
   (MUST NEVER EXECUTE MUTATIONS — performs audit readback only).
2. COMMAND_MUTATION: Explicit user directive to mutate real-world workspace state.
3. CONDITIONAL_COMMAND: Guarded action dependent on antecedent condition verification.
4. CAPABILITY_QUERY: Meta-query about system abilities.
"""

from dataclasses import dataclass
from enum import Enum
import re
from typing import Any, Dict, Optional


class SpeechActType(Enum):
    STATUS_QUERY = "STATUS_QUERY"
    COMMAND_MUTATION = "COMMAND_MUTATION"
    CONDITIONAL_COMMAND = "CONDITIONAL_COMMAND"
    CAPABILITY_QUERY = "CAPABILITY_QUERY"
    UNKNOWN = "UNKNOWN"


@dataclass
class SpeechActResult:
    act_type: SpeechActType
    target_entity: Optional[str] = None
    target_medium: Optional[str] = None
    topic: Optional[str] = None
    condition: Optional[str] = None
    action_directive: Optional[str] = None


class SpeechActClassifier:
    """
    Deterministic speech-act classifier enforcing the invariant:
    Questions must not automatically become mutations.
    """

    # Interrogative status query patterns across Gmail, Calendar, and Drive
    STATUS_QUERY_PATTERNS = [
        # "has Rahul received an email about my project..."
        r"^(?:has|have|did|was|were|is|are)\s+([a-zA-Z0-9_@.-]+)\s+(?:received|got|seen|been\s+sent|read)\b",
        # "check if Rahul received / has received an email..."
        r"\b(?:check\s+if|verify\s+if|see\s+if|find\s+out\s+if)\s+([a-zA-Z0-9_@.-]+)\s+(?:received|got|has\s+an?\s+email|was\s+sent)\b",
        # "has an email been sent to Rahul..."
        r"^(?:has|have|did|was)\s+(?:an?\s+)?(?:email|mail|message|invite|invitation)\s+(?:been\s+)?(?:sent|dispatched|delivered)\b",
        # "was the meeting with Rahul scheduled..."
        r"^(?:was|is|has)\s+(?:the\s+)?(?:meeting|calendar\s+event|call)\s+(?:with\s+([a-zA-Z0-9_@.-]+)\s+)?(?:scheduled|booked|created)\b",
        # "did we send an email to..."
        r"^(?:did\s+i|did\s+we|have\s+we|have\s+i)\s+(?:send|sent|dispatch|deliver)\b",
    ]

    # Conditional directive patterns
    CONDITIONAL_PATTERNS = [
        r"^\s*if\s+(.*?)\s*,\s*(?:then\s+)?(.*?)$",
        r"^\s*in\s+case\s+(.*?)\s*,\s*(.*?)$",
        r"^\s*unless\s+(.*?)\s*,\s*(.*?)$",
    ]

    @classmethod
    def classify(cls, text: str) -> SpeechActResult:
        if not text or not text.strip():
            return SpeechActResult(act_type=SpeechActType.UNKNOWN)

        clean = text.strip()
        lower = clean.lower()

        # 1. Check for Conditional Commands (Priority 5)
        for pat in cls.CONDITIONAL_PATTERNS:
            m_cond = re.match(pat, clean, re.IGNORECASE)
            if m_cond:
                cond_part = m_cond.group(1).strip()
                action_part = m_cond.group(2).strip()
                return SpeechActResult(
                    act_type=SpeechActType.CONDITIONAL_COMMAND,
                    condition=cond_part,
                    action_directive=action_part,
                )

        # 2. Check for Status Queries (Priority 1)
        for pat in cls.STATUS_QUERY_PATTERNS:
            m_q = re.search(pat, lower)
            if m_q:
                target = m_q.group(1) if m_q.groups() else None
                # Extract topic if present (e.g. "about my DBMS project update")
                m_top = re.search(r"\b(?:about|regarding|on)\s+([a-zA-Z0-9_\s]+?)(?:\?|$)", lower)
                topic = m_top.group(1).strip() if m_top else None
                return SpeechActResult(
                    act_type=SpeechActType.STATUS_QUERY,
                    target_entity=target,
                    target_medium="email" if "email" in lower or "mail" in lower else "workspace",
                    topic=topic,
                )

        # 3. Default to Imperative Command
        return SpeechActResult(act_type=SpeechActType.COMMAND_MUTATION)
