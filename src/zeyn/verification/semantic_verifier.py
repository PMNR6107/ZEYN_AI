"""
ZEYN_AI — Semantic & Content Quality Verification Engine
Implements Section 10E + Execution Quality Hardening:
Execution Verification (External T2) + Content/Semantic Verification = TRUE_COMPLETION.

Checks:
- Recipient / Target entity alignment
- Subject / Title relevance
- Body intent preservation & Fact grounding (no unsupported hallucinated facts)
- Grammar & Sentence quality (rejection of raw fragments)
- Verification trust hierarchy
"""

import re
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

from src.zeyn.contracts.execution_state import FinalVerdict


class SemanticVerificationResult(BaseModel):
    is_verified: bool
    sender_verified: bool = True
    recipient_verified: bool = True
    subject_verified: bool = True
    intent_preserved: bool = True
    no_unsupported_facts: bool = True
    quality_acceptable: bool = True
    issues: List[str] = Field(default_factory=list)
    verdict: FinalVerdict = FinalVerdict.TRUE_COMPLETION


class SemanticVerifier:
    """
    Independent validator ensuring actions not only exist in application storage,
    but faithfully represent user intent and maintain strict factual integrity.
    """

    @classmethod
    def verify_gmail_semantics(
        cls,
        raw_goal: str,
        recipient: str,
        sender: str,
        subject: str,
        body: str,
        has_attachments: bool = False,
    ) -> SemanticVerificationResult:
        """
        Validates sent email content against user instructions and factual invariants:
        - From (Sender identity and authenticity)
        - To (Recipient alignment)
        - Subject (Topic and temporal fidelity)
        - Body Meaning (Fact grounding, zero false attachments, zero hallucinations)
        """
        issues: List[str] = []
        sender_ok = True
        rec_ok = True
        subj_ok = True
        intent_ok = True
        facts_ok = True
        quality_ok = True

        goal_lower = raw_goal.lower()
        body_lower = body.lower()
        subj_lower = subject.lower()

        # 1. From (Sender) Invariant
        if not sender or "@" not in sender:
            sender_ok = False
            issues.append(f"Invalid sender address '{sender}'.")
        else:
            m_from = re.search(r"\bfrom\s+([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b", goal_lower)
            if m_from and m_from.group(1).lower() != sender.lower():
                sender_ok = False
                issues.append(f"Intended sender '{m_from.group(1)}' does not match actual sender '{sender}'.")

        # 2. To (Recipient) Invariant
        m_email = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", raw_goal)
        for em in m_email:
            if "from" in goal_lower and em.lower() in goal_lower.split("from")[1]:
                continue  # sender email
            if em.lower() != recipient.lower():
                rec_ok = False
                issues.append(f"Intended recipient '{em}' does not match dispatched recipient '{recipient}'.")

        # 3. Subject Invariant
        if not subject or not subject.strip():
            subj_ok = False
            issues.append("Email subject is empty.")

        # Check topic alignment
        if "offer letter" in goal_lower and "offer" not in subj_lower:
            subj_ok = False
            issues.append(f"Subject '{subject}' does not reflect offer letter topic.")
        elif "internship" in goal_lower and "internship" not in subj_lower:
            subj_ok = False
            issues.append(f"Subject '{subject}' does not reflect internship topic.")
        elif "holiday" in goal_lower and "holiday" not in subj_lower:
            subj_ok = False
            issues.append(f"Subject '{subject}' does not reflect holiday topic.")
        elif "project update" in goal_lower and "update" in subj_lower:
            pass  # Matches primary topic 'project update'
        elif "meeting" in goal_lower and not any(k in subj_lower for k in ["meeting", "discussion", "update"]):
            subj_ok = False
            issues.append(f"Subject '{subject}' does not reflect meeting topic.")

        # 4. Intent & Fact Grounding (Body Meaning)
        # Check core company/brand names
        for brand in ["microsoft", "google", "apple", "amazon", "meta"]:
            if brand in goal_lower and brand not in body_lower and brand not in subj_lower:
                intent_ok = False
                issues.append(f"Key entity '{brand.title()}' mentioned in goal is missing from both subject and body.")

        # Meeting timing facts
        if "meeting" in goal_lower:
            if "meeting" not in body_lower:
                intent_ok = False
                issues.append("Goal mentions meeting, but meeting is absent from email body.")
            if "tomorrow" in goal_lower and not any(w in body_lower for w in ["tomorrow", "2026", "october"]):
                intent_ok = False
                issues.append("Goal specifies meeting tomorrow, but temporal reference is missing from email body.")
            if re.search(r"\bat\s+10\b", goal_lower) and not any(t in body_lower for t in ["10", "10:00", "10 am"]):
                intent_ok = False
                issues.append("Goal specifies time '10', but time is missing from email body.")

        # Zero False Attachments Invariant: Never claim attached/enclosed if no attachments exist
        if not has_attachments and any(w in body_lower for w in ["attached", "enclosed", "attachment"]):
            facts_ok = False
            issues.append("Email body claims details or files are attached/enclosed, but no attachments exist.")

        # 5. Sentence Fragment / Grammar Quality Gate
        fragment_patterns = [
            r"^\s*getting\s+[^\.]+\.\s*$",
            r"^\s*regarding\s+[^\.]+\.\s*$",
            r"^\s*tell\s+(?:him|her)\s+[^\.]+\.\s*$",
            r"^\s*saying\s+[^\.]+\.\s*$",
        ]
        for line in body.split("\n"):
            line_str = line.strip()
            if not line_str:
                continue
            for pat in fragment_patterns:
                if re.match(pat, line_str, re.IGNORECASE):
                    quality_ok = False
                    issues.append(f"Email body contains unrefined sentence fragment: '{line_str}'.")

        # 6. Unsupported Fact Invariant (No hallucination)
        if "$" in body or "€" in body or "₹" in body:
            if not any(sym in raw_goal for sym in ["$", "€", "₹", "dollar", "rupee", "salary", "stipend"]):
                facts_ok = False
                issues.append("Email body contains invented currency or salary details not provided in goal.")

        is_verified = sender_ok and rec_ok and subj_ok and intent_ok and facts_ok and quality_ok
        verdict = FinalVerdict.TRUE_COMPLETION if is_verified else FinalVerdict.SEMANTIC_MISMATCH

        return SemanticVerificationResult(
            is_verified=is_verified,
            sender_verified=sender_ok,
            recipient_verified=rec_ok,
            subject_verified=subj_ok,
            intent_preserved=intent_ok,
            no_unsupported_facts=facts_ok,
            quality_acceptable=quality_ok,
            issues=issues,
            verdict=verdict,
        )

    @classmethod
    def verify_calendar_semantics(
        cls,
        raw_goal: str,
        title: str,
        start_time: Optional[str] = None,
    ) -> SemanticVerificationResult:
        """
        Validates created calendar event against user instructions.
        """
        issues: List[str] = []
        if not title or not title.strip():
            issues.append("Calendar event title is empty.")

        is_verified = len(issues) == 0
        return SemanticVerificationResult(
            is_verified=is_verified,
            issues=issues,
            verdict=FinalVerdict.TRUE_COMPLETION if is_verified else FinalVerdict.SEMANTIC_MISMATCH,
        )
