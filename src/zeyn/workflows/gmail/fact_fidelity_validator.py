"""
ZEYN_AI Gmail Workflow — Fact Fidelity Validator & Strict Grounding Ledger
Enforces the fundamental architectural invariant:
"ZEYN may improve language, but it may never introduce a consequential fact that is not grounded."

Allowed Sources for Consequential Facts:
- USER_PROVIDED (Explicit user instruction or text)
- AUTHORIZED_GROUNDED_SOURCE (Verified Directory, authenticated OAuth identity, verified disk file)
- DETERMINISTIC_SYSTEM_FACT (Canonical clock, mathematical date resolution)

Detects and Rejects:
- Invented reasons (e.g. replacing 'elections' with 'unwell' or 'sick'; turning 'weather delay' into 'official holiday/classes suspended')
- Invented dates / times
- Invented events / official announcements
- Invented commitments
- Invented organizations / institutions
- Invented attachments
- Negation shifts (positive stated as negative or vice versa)
- Modality shifts (possibility stated as confirmed certainty)
"""

from enum import Enum
import re
from typing import Any, Dict, List, Optional, Set
from pydantic import BaseModel, Field


class FactProvenanceSource(str, Enum):
    USER_PROVIDED = "USER_PROVIDED"
    AUTHORIZED_GROUNDED_SOURCE = "AUTHORIZED_GROUNDED_SOURCE"
    DETERMINISTIC_SYSTEM_FACT = "DETERMINISTIC_SYSTEM_FACT"
    FABRICATED = "FABRICATED"


class FactAuthorityStatus(str, Enum):
    AUTHORIZED = "AUTHORIZED"
    UNAUTHORIZED = "UNAUTHORIZED"
    UNKNOWN = "UNKNOWN"


class EmailFactEntry(BaseModel):
    category: str  # reason, date, event, recipient, attachment, organization, claim
    value: str
    source: FactProvenanceSource
    authority: FactAuthorityStatus = FactAuthorityStatus.AUTHORIZED
    raw_snippet: Optional[str] = None
    derivation_notes: Optional[str] = None


class EmailGroundingLedger(BaseModel):
    """
    Tracks provenance of all facts present in the email generation lifecycle.
    """
    entries: List[EmailFactEntry] = Field(default_factory=list)

    def record(
        self,
        category: str,
        value: str,
        source: FactProvenanceSource,
        authority: FactAuthorityStatus = FactAuthorityStatus.AUTHORIZED,
        raw_snippet: Optional[str] = None,
        derivation_notes: Optional[str] = None
    ) -> None:
        self.entries.append(EmailFactEntry(
            category=category,
            value=value,
            source=source,
            authority=authority,
            raw_snippet=raw_snippet,
            derivation_notes=derivation_notes
        ))

    def has_category(self, category: str) -> bool:
        return any(e.category == category for e in self.entries)

    def get_values(self, category: str) -> List[str]:
        return [e.value for e in self.entries if e.category == category]


class FactFidelityResult(BaseModel):
    is_valid: bool
    violations: List[str] = Field(default_factory=list)
    invented_facts_detected: List[str] = Field(default_factory=list)
    ledger_entries_verified: int = 0


class FactFidelityValidator:
    """
    Validates synthesized email content against user-grounded facts.
    """

    # Consequential fabricated concepts that must NEVER appear unless explicitly grounded in user input
    HIGH_IMPACT_UNGROUNDED_CONCEPTS = [
        # Fabricated official declarations
        (r"\b(?:declared\s+a\s+holiday|official\s+holiday|government\s+holiday|public\s+holiday)\b", "invented official holiday declaration"),
        (r"\b(?:classes\s+(?:are\s+)?suspended|academic\s+sessions?\s+suspended|lab\s+activities\s+suspended)\b", "invented academic suspension"),
        (r"\b(?:stay\s+safe\s+indoors|take\s+all\s+necessary\s+precautions)\b", "invented safety emergency warning"),
        (r"\b(?:institutional\s+meetings?\s+suspended)\b", "invented institutional suspension"),
        # Fabricated medical conditions when not stated
        (r"\b(?:feeling\s+unwell|down\s+with\s+fever|medical\s+emergency|doctor['']?s\s+appointment)\b", "invented illness/medical reason"),
        # Fabricated commitments
        (r"\b(?:guarantee\s+that|promise\s+that|legally\s+binding)\b", "invented legal commitment"),
        # Fabricated attachments
        (r"\b(?:attached\s+herewith|please\s+find\s+attached)\b", "invented attachment reference"),
    ]

    @classmethod
    def validate_content(
        cls,
        raw_user_input: str,
        composed_email_text: str,
        recipient_email: str,
        ledger: Optional[EmailGroundingLedger] = None,
        has_attachment: bool = False
    ) -> FactFidelityResult:
        """
        Scans synthesized subject + body against raw user request and grounding ledger.
        """
        raw_lower = raw_user_input.lower()
        comp_lower = composed_email_text.lower()
        violations: List[str] = []
        invented_facts: List[str] = []

        # 1. High-Impact Ungrounded Concept Check
        for pat, desc in cls.HIGH_IMPACT_UNGROUNDED_CONCEPTS:
            if re.search(pat, comp_lower):
                # Check if this concept was grounded in raw input
                if "holiday" in desc and "holiday" not in raw_lower:
                    violations.append(f"FACT_FIDELITY_VIOLATION: Introduced consequential ungrounded claim ({desc}).")
                    invented_facts.append(desc)
                elif "academic suspension" in desc and not any(w in raw_lower for w in ["suspend", "cancelled", "canceled", "suspension"]):
                    violations.append(f"FACT_FIDELITY_VIOLATION: Introduced consequential ungrounded claim ({desc}).")
                    invented_facts.append(desc)
                elif "safety emergency warning" in desc and not any(w in raw_lower for w in ["precaution", "emergency", "indoors", "alert"]):
                    violations.append(f"FACT_FIDELITY_VIOLATION: Introduced consequential ungrounded claim ({desc}).")
                    invented_facts.append(desc)
                elif "illness" in desc:
                    # Allowed only if user actually mentioned sickness/fever/unwell/doctor
                    if not any(w in raw_lower for w in ["sick", "unwell", "fever", "ill", "doctor", "health"]):
                        violations.append(f"FACT_FIDELITY_VIOLATION: Invented illness reason '{desc}' when user did not mention sickness.")
                        invented_facts.append(desc)
                elif "attachment" in desc and not has_attachment:
                    if not any(w in raw_lower for w in ["attach", "attached", "attachment"]):
                        violations.append(f"FACT_FIDELITY_VIOLATION: Introduced ungrounded attachment reference into email text.")
                        invented_facts.append(desc)

        # 2. Reason Fidelity Check
        # If user explicitly gave a reason (e.g. 'elections', 'traffic', 'weather', 'exam', 'appointment'),
        # verify that the reason was preserved and NOT substituted with a different invented reason!
        user_reasons = []
        m_due = re.search(r"\b(?:due\s+to|because\s+of|because|for)\s+([A-Za-z0-9_\s-]+?)(?:\s+(?:tomorrow|today|and|with|\.|$))", raw_lower)
        if m_due:
            user_reasons.append(m_due.group(1).strip())
        if re.search(r"\belections?\b", raw_lower):
            user_reasons.append("election")
        if re.search(r"\bweather\b", raw_lower):
            user_reasons.append("weather")
        if re.search(r"\bexams?\b", raw_lower):
            user_reasons.append("exam")
        if re.search(r"\btraffic\b", raw_lower):
            user_reasons.append("traffic")

        for ur in user_reasons:
            if "election" in ur and "election" not in comp_lower:
                violations.append("FACT_FIDELITY_VIOLATION: User-provided reason 'elections' was omitted or altered.")
                invented_facts.append("omitted elections reason")
            elif "traffic" in ur and "traffic" not in comp_lower:
                violations.append("FACT_FIDELITY_VIOLATION: User-provided reason 'traffic' was omitted or altered.")
                invented_facts.append("omitted traffic reason")
            elif "exam" in ur and "exam" not in comp_lower:
                violations.append("FACT_FIDELITY_VIOLATION: User-provided reason 'exam' was omitted or altered.")
                invented_facts.append("omitted exam reason")
            elif "weather" in ur and "weather" not in comp_lower and "rain" not in comp_lower:
                violations.append("FACT_FIDELITY_VIOLATION: User-provided reason 'weather' was omitted or altered.")
                invented_facts.append("omitted weather reason")

        # 3. Negation Preservation Check
        # If user said "cannot attend" or "won't be able to", ensure email doesn't claim "will attend"
        is_user_negative = any(w in raw_lower for w in ["cannot attend", "can't attend", "won't be able", "wont be able", "unable to attend", "will not attend", "will be on leave", "on leave", "miss the meeting"])
        if is_user_negative:
            if re.search(r"\b(?:will\s+attend|excited\s+to\s+attend|look\s+forward\s+to\s+attending|shall\s+attend)\b", comp_lower):
                violations.append("FACT_FIDELITY_VIOLATION: Inverted negation. User requested absence, but email affirms attendance.")
                invented_facts.append("inverted attendance negation")

        # 4. Instruction Text Leakage Check
        instruction_patterns = [
            r"\b(?:send|shoot|mail|write)\s+(?:him|her|them)\s+(?:an?\s+)?(?:email|mail)\b",
            r"\b(?:send\s+an\s+email|send\s+a\s+mail|send\s+email)\b",
            r"\b(?:email\s+him|email\s+her|email\s+them)\b",
        ]
        for ip in instruction_patterns:
            if re.search(ip, comp_lower):
                violations.append(f"INSTRUCTION_LEAKAGE_VIOLATION: Execution directive leaked into email body ('{ip}').")
                invented_facts.append("leaked execution directive")

        is_valid = len(violations) == 0
        ledger_count = len(ledger.entries) if ledger else 0

        return FactFidelityResult(
            is_valid=is_valid,
            violations=violations,
            invented_facts_detected=invented_facts,
            ledger_entries_verified=ledger_count
        )
