"""
ZEYN_AI Gmail Workflow — Message Content Intermediate Representation (IR)
Separates user execution directives (ACTION_INSTRUCTION) from actual message text (MESSAGE_CONTENT).

Architectural Invariant:
The composer receives message_content, NEVER the raw execution instruction.
Phrases like "Send him an email" or "Email him" must NEVER appear in the message body.
"""

from enum import Enum
import re
from typing import List, Optional, Tuple
from pydantic import BaseModel, Field


class EmailActionType(str, Enum):
    SEND_EMAIL = "SEND_EMAIL"
    REPLY_EMAIL = "REPLY_EMAIL"
    FORWARD_EMAIL = "FORWARD_EMAIL"


class MessageContentIR(BaseModel):
    """
    Explicit intermediate representation cleanly isolating action from communicative content.
    """
    action: EmailActionType = EmailActionType.SEND_EMAIL
    recipient_query: Optional[str] = None
    sender_query: Optional[str] = None
    action_instruction: str = ""
    message_content: str = ""
    extracted_topic: Optional[str] = None
    extracted_reason: Optional[str] = None
    content_temporal_phrases: List[str] = Field(default_factory=list)
    send_temporal_phrase: Optional[str] = None
    raw_user_request: str = ""


class InstructionContentSeparator:
    """
    Separates action execution instructions from email message content.
    Prevents execution directives from leaking into email subjects or bodies.
    """

    # Direct action command patterns (to strip from message body)
    ACTION_PATTERNS = [
        r"\b(?:please\s+)?(?:send|shoot|dispatch|mail|write)\s+(?:him|her|them|[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9-.]+|[A-Za-z0-9_]+)?\s*(?:an?\s+)?(?:email|mail|message)\b",
        r"\b(?:please\s+)?(?:send|shoot|dispatch|mail|write)\s+(?:an?\s+)?(?:email|mail|message)\s+(?:to\s+(?:him|her|them|[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9-.]+|[A-Za-z0-9_]+))?\b",
        r"\b(?:email|mail)\s+(?:him|her|them|[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9-.]+|[A-Za-z0-9_]+)\b",
        r"\b(?:send|shoot)\s+(?:him|her|them)\s+(?:a\s+)?(?:note|message)\b",
    ]

    LEAKAGE_SNIPPETS = [
        "send him an email",
        "send her an email",
        "send them an email",
        "send an email",
        "send email",
        "send a mail",
        "send mail",
        "send him a mail",
        "send her a mail",
        "send them a mail",
        "email him",
        "email her",
        "email them",
        "mail him",
        "mail her",
        "mail them",
        "write him an email",
        "write her an email",
        "write them an email",
        "write an email",
    ]

    @classmethod
    def sanitize_message_content(cls, content: str) -> str:
        """
        Removes any lingering instruction text from email content.
        Guarantees zero instruction leakage into email bodies.
        """
        if not content:
            return ""

        clean = content.strip()
        # Remove direct action phrases
        for pat in cls.ACTION_PATTERNS:
            clean = re.sub(pat, "", clean, flags=re.IGNORECASE)

        # Remove trailing or leading leakage snippets
        for snip in cls.LEAKAGE_SNIPPETS:
            # Suffix: e.g. "I cannot attend tomorrow. Send him an email."
            clean = re.sub(rf"[\.\s,;]+{re.escape(snip)}\.?$", "", clean, flags=re.IGNORECASE)
            # Prefix: e.g. "Send him an email that I cannot attend."
            clean = re.sub(rf"^{re.escape(snip)}(?:\s+saying|\s+that|\s+telling)?\s*", "", clean, flags=re.IGNORECASE)
            # Standalone: e.g. "Send him an email."
            clean = re.sub(rf"\b{re.escape(snip)}\b[\.]?", "", clean, flags=re.IGNORECASE)

        # Remove prompt meta directives and evaluation constraints
        META_DIRECTIVE_PATTERNS = [
            r"\b(?:use|with)\s+(?:a|an)\s+(?:concise\s+)?(?:suitable|appropriate|professional|formal|casual|friendly|polite|warm|academic)\s+(?:tone|subject)\b[\.!]?",
            r"\bkeep\s+(?:the\s+email\s+|it\s+)?(?:academic|concise|formal|friendly|polite|warm|short|professional|casual)(?:\s+and\s+(?:natural|short|friendly|polite))?[\.!]?",
            r"\bthe\s+project\s+is\s+(?!completed\b|finished\b|done\b|ready\b|progressing\b|delayed\b)[A-Za-z0-9_ -]+[\.!]?",
            r"\bdo\s+not\s+invent\s+[^.!?]+[\.!]?",
            r"\bdo\s+not\s+add\s+[^.!?]+[\.!]?",
            r"\bno\s+hallucinations?[\.!]?",
        ]

        for mp in META_DIRECTIVE_PATTERNS:
            clean = re.sub(mp, "", clean, flags=re.IGNORECASE)

        # Clean excess punctuation or whitespace created by stripping (preserve trailing sentence period)
        clean = re.sub(r"\s+", " ", clean).strip(" \t\n,;")
        clean = re.sub(r"^(?:and|or|but|because|so)\s+", "", clean, flags=re.IGNORECASE).strip()
        return clean


    @classmethod
    def separate(cls, raw_text: str) -> Tuple[str, str]:
        """
        Splits raw user input into (action_instruction, message_content).
        
        Examples:
            "I won't be able to attend the meeting tomorrow. Send him an email."
            -> action_instruction: "Send him an email."
            -> message_content: "I won't be able to attend the meeting tomorrow."

            "Send him an email saying I cannot attend tomorrow."
            -> action_instruction: "Send him an email"
            -> message_content: "I cannot attend tomorrow."
        """
        text = raw_text.strip()

        # Pattern 1: Suffix action directive
        # e.g. "I won't be able to attend the meeting tomorrow. Send him an email."
        m_suffix = re.search(
            r"([^\.\?!]+[\.\?!])\s*(?:please\s+)?(send\s+(?:him|her|them|[A-Za-z0-9_\.@]+)\s+(?:an?\s+)?(?:email|mail|message)|email\s+(?:him|her|them|[A-Za-z0-9_\.@]+)|mail\s+(?:him|her|them|[A-Za-z0-9_\.@]+)|send\s+(?:an?\s+)?(?:email|mail|message))\s*[\.\?!]?$",
            text,
            re.IGNORECASE
        )
        if m_suffix:
            content_part = m_suffix.group(1).strip()
            action_part = m_suffix.group(2).strip()
            return action_part, cls.sanitize_message_content(content_part)

        # Pattern 2: Prefix action directive with introducer
        # e.g. "Send him an email saying I cannot attend tomorrow."
        # e.g. "Email 2024cse.r270@svce.edu.in asking whether they are available for a discussion next week."
        m_prefix = re.search(
            r"^(?:please\s+)?((?:send|shoot|dispatch|mail|write)\s+(?:an?\s+)?(?:email|mail|message)?\s*(?:to\s+[^\s]+|from\s+[^\s]+|[^\s]+)?|email\s+[^\s]+|mail\s+[^\s]+)\s+(?:saying|say\s+[\"'\u201c\u2018]|tell\s+(?:him|her|them|[^\s]+)\s+(?:that\s+)?|thanking\s+(?:him|her|them|[^\s]+)\s+(?:for\s+)?|and\s+ask\s+(?:whether|if)?|asking\s+(?:whether|if|for)?|requesting\s+(?:him|her|them|[^\s]+)\s+to|mentioning\s+(?:that\s+)?|mention\s+that|regarding|about|that)\s*(.+)$",
            text,
            re.IGNORECASE
        )
        if m_prefix:
            action_part = m_prefix.group(1).strip()
            content_part = m_prefix.group(2).strip()
            return action_part, cls.sanitize_message_content(content_part)

        # Pattern 2b: Prefix speech directive
        # e.g. "Say that ZEYN development is progressing..."
        m_say = re.search(
            r"^(?:please\s+)?(?:say\s+that|tell\s+(?:him|her|them|[A-Za-z0-9_\.@]+)\s+that|say\s+[\"'\u201c\u2018]|write\s+that)\s+(.+)$",
            text,
            re.IGNORECASE
        )
        if m_say:
            return "SEND_EMAIL", cls.sanitize_message_content(m_say.group(1).strip())


        # Pattern 3: Colon format
        # e.g. "Send Rahul an email: Meeting rescheduled to 3 PM."
        if ":" in text:
            parts = text.split(":", 1)
            if any(w in parts[0].lower() for w in ["send", "email", "mail"]):
                return parts[0].strip(), cls.sanitize_message_content(parts[1].strip())

        # Default fallback
        sanitized = cls.sanitize_message_content(text)
        return "SEND_EMAIL", sanitized
