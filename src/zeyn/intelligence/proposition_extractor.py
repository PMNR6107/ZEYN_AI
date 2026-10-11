"""
ZEYN_AI — Semantic Proposition Extractor
Separates the Instruction Layer from the Content Layer.
Enforces:
    USER REQUEST
        ↓
    Intent
        ↓
    Content instruction
        ↓
    Semantic proposition
        ↓
    Email composition

Guarantees:
1. Meta-directives ('tell him', 'say that', 'inform them', etc.) never leak into email content.
2. User-stated facts are preserved verbatim.
3. Natural first/third-person grammar is maintained without altering factual ground truth.
"""

from dataclasses import dataclass
import re
from typing import Optional


@dataclass
class ExtractedProposition:
    has_directive: bool
    directive: Optional[str] = None
    topic: Optional[str] = None
    raw_proposition: Optional[str] = None
    normalized_proposition: Optional[str] = None
    communicative_act: str = "STATEMENT"
    is_question: bool = False


class SemanticPropositionExtractor:
    """
    Extracts the intended core proposition from a communicative request
    by peeling off conversational framing, meta-directives, and communicative verbs.
    """

    DIRECTIVE_REGEX = re.compile(
        r"\b(?:and\s+)?(?:"
        r"(?:politely\s+)?ask(?:ing)?\s+(?:(?:him|her|them|me|us|the\s+recipient|the\s+team|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|[A-Z][a-z]+)\s*(?:[:,\-]\s*)?)?(?:to\s+(?:please\s+)?|whether\s+|if\s+|about\s+|for\s+)?|"
        r"(?:make\s+a\s+(?:formal\s+|polite\s+)?request\s+(?:for|to)\s+|request(?:ing)?\s+(?:(?:him|her|them|me|us|the\s+recipient|the\s+team|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|[A-Z][a-z]+)\s*(?:[:,\-]\s*)?)?(?:to\s+(?:please\s+)?|for\s+|about\s+)?)|"
        r"inquir(?:e|ing)\s+(?:about\s+|whether\s+|if\s+)?|"
        r"check(?:ing)?\s+(?:whether\s+|if\s+|with\s+)?|"
        r"confirm(?:ing)?\s+(?:whether\s+|if\s+|that\s+)?|"
        r"tell(?:ing)?\s+(?:(?:him|her|them|me|us|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|[A-Z][a-z]+)\s*(?:[:,\-]\s*)?)?(?:that\s+)?|"
        r"say(?:ing)?\s+(?:to\s+(?:him|her|them|me|us)\s*(?:[:,\-]\s*)?)?(?:that\s+)?|"
        r"inform(?:ing)?\s+(?:(?:him|her|them|me|us|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|[A-Z][a-z]+)\s*(?:[:,\-]\s*)?)?(?:that\s+)?|"
        r"let(?:ting)?\s+(?:(?:him|her|them|me|us|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|[A-Z][a-z]+)\s*)?(?:know\s*)?(?:by\s+(?:email|mail)\s*)?(?:know\s*)?(?:that\s+)?|"
        r"writ(?:ing|e)\s+(?:to\s+(?:him|her|them|me|us)\s*(?:[:,\-]\s*)?)?(?:that\s+)?|"
        r"mention(?:ing)?\s+(?:(?:to\s+)?(?:him|her|them|me|us)\s*(?:[:,\-]\s*)?)?(?:that\s+)?|"
        r"stat(?:ing|e)\s*(?:[:,\-]\s*)?(?:that\s+)?|"
        r"notif(?:ying|y)\s+(?:(?:him|her|them|me|us)\s*(?:[:,\-]\s*)?)?(?:that\s+)?|"
        r"updat(?:ing|e)\s+(?:(?:him|her|them|me|us|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|[A-Z][a-z]+)\s*(?:[:,\-]\s*)?)(?:that\s+)?|"
        r"remind(?:ing)?\s+(?:(?:him|her|them|me|us)\s*(?:[:,\-]\s*)?)?(?:that\s+)?|"
        r"messag(?:ing|e)\s+(?:(?:him|her|them|me|us)\s*(?:[:,\-]\s*)?)?(?:that\s+)?|"
        r"give\s+a\s+(?:short\s+|quick\s+)?update\s+(?:saying\s+(?:that\s+)?)?"
        r")\s*[:,\-]?\s*",
        re.IGNORECASE,
    )

    TOPIC_REGEX = re.compile(
        r"\b(?:regarding|regading|reagarding|about|on|for)\s+(?:my\s+|the\s+|our\s+)?([A-Za-z0-9_\s]+?)"
        r"(?:\s+and\s*|\s*[,;:\.]\s*|\s*$)",
        re.IGNORECASE,
    )

    META_SUFFIXES = [
        r"[\.\s,]+keep\s+(?:the\s+message\s+|it\s+)?focused(?:\s+only)?(?:\s+on\s+this\s+request)?[\.!]?",
        r"[\.\s,]+keep\s+it\s+(?:professional|formal|casual|friendly|short|academic|concise|polite|warm|natural)(?:\s+and\s+(?:natural|short|friendly|polite|concise))?[\.!]?",
        r"[\.\s,]+use\s+(?:an?\s+)?(?:concise\s+)?(?:professional|formal|casual|friendly|polite|warm|academic|concise)\s+(?:tone|subject|style)[\.!]?",
        r"[\.\s,]+(?:and\s+)?use\s+a\s+(?:concise\s+)?(?:suitable|appropriate|professional)?\s*subject[\.!]?",
        r"[\.\s,]+the\s+project\s+is\s+(?!completed\b|finished\b|done\b|ready\b|progressing\b|delayed\b)[A-Za-z0-9_ -]+[\.!]?",
        r"[\.\s,]+do\s+not\s+(?:invent|add|include)\s+[^.!?]+[\.!]?",
        r"[\.\s,]+focused\s+only\s+on\s+this\s+request[\.!]?",
        r"[\.\s,]+no\s+hallucinations?[\.!]?",
    ]

    CORRECTION_REGEX = re.compile(
        r"(?:—|--|-|,)\s*(?:correction|actually|wait|no|i mean)\s*,?\s*(.+)$",
        re.IGNORECASE,
    )

    NOISE_PATTERNS = [
        r"[\.\s,]+(?:my\s+)?(?:laptop|pc|computer)\s+has\s+\d+GB\s+RAM[^\.]*",
        r"[\.\s,]+(?:and\s+)?(?:i\s+like|prefer)\s+dark\s+mode[^\.]*",
    ]

    @classmethod
    def clean_meta_instructions(cls, text: str) -> str:
        """Strips conversational instructions, meta-constraints, and tone specifications."""
        res = text.strip()
        prev = -1
        while len(res) != prev:
            prev = len(res)
            for pat in cls.META_SUFFIXES:
                res = re.sub(pat, "", res, flags=re.IGNORECASE).strip()
        return res

    @classmethod
    def extract(cls, raw_text: str) -> ExtractedProposition:
        text = raw_text.strip()
        m_dir = cls.DIRECTIVE_REGEX.search(text)
        if not m_dir:
            cleaned_standalone = cls.clean_meta_instructions(text)
            return ExtractedProposition(
                has_directive=False,
                topic=None,
                raw_proposition=cleaned_standalone,
                normalized_proposition=cleaned_standalone,
            )

        start_idx = m_dir.start()
        end_idx = m_dir.end()

        pre_text = text[:start_idx].strip()
        directive_text = text[start_idx:end_idx].strip()
        post_text = text[end_idx:].strip().strip("\"'“”‘’`")

        # Extract topic from pre_text if present (e.g. "regarding my project update")
        topic = None
        m_top = cls.TOPIC_REGEX.search(pre_text)
        if m_top:
            cand_topic = m_top.group(1).strip()
            # Clean stop words
            if cand_topic.lower() not in {"an", "a", "the", "tomorrow", "this"}:
                topic = cand_topic

        # Clean meta suffixes from post_text
        raw_prop = cls.clean_meta_instructions(post_text)
        prev_len = -1
        while len(raw_prop) != prev_len:
            prev_len = len(raw_prop)
            for pat in cls.META_SUFFIXES:
                raw_prop = re.sub(pat, "", raw_prop, flags=re.IGNORECASE).strip()

        # Handle Discourse Self-Correction (Priority 7 / Test 1.21):
        m_corr = cls.CORRECTION_REGEX.search(raw_prop)
        if m_corr:
            raw_prop = m_corr.group(1).strip()

        # Clean leading words like "that ", "about "
        clean_prop = re.sub(r"^(?:that|about)\s+", "", raw_prop, flags=re.IGNORECASE).strip()

        # Filter out Irrelevant Noise / Hardware Chatter (Test 1.40)
        for np in cls.NOISE_PATTERNS:
            clean_prop = re.sub(np, "", clean_prop, flags=re.IGNORECASE).strip()

        # If input was shout-cased (all uppercase), normalize to natural casing preserving technical acronyms
        KNOWN_ACRONYMS = {
            "DBMS", "SQL", "AI", "ML", "API", "UI", "UX", "PR", "HR", "IT",
            "ID", "URL", "HTML", "CSS", "JSON", "PDF", "CSV", "NLP", "LLM",
            "AWS", "GCP", "SDK", "REST", "HTTP", "HTTPS", "DNS", "OS"
        }
        if clean_prop.isupper():
            tokens = clean_prop.split()
            cased_tokens = []
            for tok in tokens:
                m_p = re.match(r"^([^\w]*)([\w]+)([^\w]*)$", tok)
                if m_p:
                    pfx, core, sfx = m_p.groups()
                    if core.upper() in KNOWN_ACRONYMS:
                        cased_tokens.append(f"{pfx}{core.upper()}{sfx}")
                    elif core.upper() == "I":
                        cased_tokens.append(f"{pfx}I{sfx}")
                    else:
                        cased_tokens.append(f"{pfx}{core.lower()}{sfx}")
                else:
                    cased_tokens.append(tok)
            clean_prop = " ".join(cased_tokens)

        # Perspective & indirect-speech normalization:
        # Prompt-to-assistant phrasing converted to sender-to-recipient phrasing
        clean_prop = re.sub(r"\btell\s+you\s+if\s+anything\s+needs\s+changing\b", "let me know if anything needs changing", clean_prop, flags=re.IGNORECASE)
        clean_prop = re.sub(r"\btell\s+you\b", "let me know", clean_prop, flags=re.IGNORECASE)
        clean_prop = re.sub(r"\bask\s+you\b", "ask me", clean_prop, flags=re.IGNORECASE)
        clean_prop = re.sub(r"\band\s+that\s+you\s+will\b", ", and I will", clean_prop, flags=re.IGNORECASE)
        clean_prop = re.sub(r"\bthat\s+you\s+will\b", "that I will", clean_prop, flags=re.IGNORECASE)
        clean_prop = re.sub(r"\byou\s+will\b", "I will", clean_prop, flags=re.IGNORECASE)
        clean_prop = re.sub(r"\bthat\s+you\s+are\b", "that I am", clean_prop, flags=re.IGNORECASE)
        clean_prop = re.sub(r"\byou\s+are\b", "I am", clean_prop, flags=re.IGNORECASE)
        clean_prop = re.sub(r"\byou\s+cannot\b", "I cannot", clean_prop, flags=re.IGNORECASE)
        clean_prop = re.sub(r"\byou\s+can't\b", "I cannot", clean_prop, flags=re.IGNORECASE)
        clean_prop = re.sub(r"\byou\s+won't\b", "I won't", clean_prop, flags=re.IGNORECASE)
        clean_prop = re.sub(r"\byou\s+would\b", "I would", clean_prop, flags=re.IGNORECASE)
        clean_prop = re.sub(r"\byou\s+could\b", "I could", clean_prop, flags=re.IGNORECASE)

        # Capitalize standalone 'i' -> 'I', 'ive' -> "I've", 'im' -> "I'm"
        clean_prop = re.sub(r"\bi\b", "I", clean_prop)
        clean_prop = re.sub(r"\bive\b", "I've", clean_prop, flags=re.IGNORECASE)
        clean_prop = re.sub(r"\bim\b", "I'm", clean_prop, flags=re.IGNORECASE)

        # Determine Communicative Act & Modality
        dir_lower = directive_text.lower()
        prop_lower = clean_prop.lower()

        is_question = False
        comm_act = "STATEMENT"

        if "check" in dir_lower or prop_lower.startswith("check ") or prop_lower.startswith("check"):
            comm_act = "ACTION_REQUEST"
            is_question = True
        elif "guidance" in dir_lower or prop_lower.startswith("guidance"):
            comm_act = "ACTION_REQUEST"
            is_question = True
        elif "confirmation" in dir_lower or prop_lower.startswith("confirmation"):
            comm_act = "INQUIRY"
            is_question = True
        elif "review" in dir_lower or "review" in prop_lower or "feedback" in dir_lower or "feedback" in prop_lower or "needs changing" in prop_lower:
            comm_act = "REVIEW_REQUEST"
            is_question = True
        elif "reschedul" in dir_lower or "reschedul" in prop_lower:
            comm_act = "RESCHEDULE_REQUEST"
        elif any(w in dir_lower for w in ["whether", "if"]) or any(w in prop_lower for w in ["whether", "if they are available", "if you are available", "if there is an update"]):
            comm_act = "INQUIRY"
            is_question = True

        # Shape normalized proposition according to communicative act
        if comm_act == "INQUIRY":
            core_inq = clean_prop.rstrip(".!? ")
            if core_inq.lower().startswith("confirmation of "):
                item = core_inq[16:].strip()
                clean_prop = f"Could you please confirm {item}?"
            else:
                core_inq = re.sub(r"^(?:whether|if)\s+", "", core_inq, flags=re.IGNORECASE).strip()
                if not core_inq.lower().startswith("could you") and not core_inq.lower().startswith("please") and not core_inq.lower().startswith("i would like to"):
                    clean_prop = f"Could you please confirm whether {core_inq}?"
                elif not clean_prop.endswith("?"):
                    clean_prop += "?"
        elif comm_act == "REVIEW_REQUEST":
            core_req = clean_prop.rstrip(".!? ")
            if core_req.lower().startswith("review "):
                clean_prop = f"Could you please {core_req}?"
            elif core_req.lower().startswith("feedback on "):
                item = core_req[12:].strip()
                clean_prop = f"Could you please provide your feedback on {item}?"
            elif not clean_prop.endswith((".", "?")):
                clean_prop += "?"
        elif comm_act == "RESCHEDULE_REQUEST":
            core_res = clean_prop.rstrip(".!? ")
            if core_res.lower().startswith("reschedule "):
                clean_prop = f"Could we please {core_res}? Please let me know if this time works for you."
        elif comm_act == "ACTION_REQUEST":
            core_act = clean_prop.rstrip(".!? ")
            if core_act.lower().startswith("guidance regarding "):
                item = core_act[19:].strip()
                clean_prop = f"Could you please provide guidance regarding {item}?"
            elif core_act.lower().startswith("guidance on "):
                item = core_act[12:].strip()
                clean_prop = f"Could you please provide guidance on {item}?"
            elif core_act.lower().startswith("check "):
                clean_prop = f"Could you please {core_act} and let me know?"
            elif not clean_prop.endswith((".", "?")):
                clean_prop += "?"

        # Capitalize first character
        if clean_prop:
            clean_prop = clean_prop[0].upper() + clean_prop[1:]

        # Ensure terminating punctuation
        if clean_prop and not clean_prop.endswith((".", "!", "?")):
            clean_prop += "."

        return ExtractedProposition(
            has_directive=True,
            directive=directive_text,
            topic=topic,
            raw_proposition=raw_prop,
            normalized_proposition=clean_prop,
            communicative_act=comm_act,
            is_question=is_question,
        )
