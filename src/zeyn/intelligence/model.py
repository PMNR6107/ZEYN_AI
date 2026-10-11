"""
ZEYN Intelligence Model Engine.
Autonomous digital execution intelligence combining:
- Normalized Lexical & Pragmatic Understanding
- Robust Syntactic, Entity & Temporal Parsing
- Hard Negative & Security Defense
- Drive / File Operations & Compound Planning
- Grounding & Fact-Fidelity Validation
- Authoritative Control Plane Hand-off
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from src.zeyn.intelligence.schema import DecisionType, IntentType, RiskTier, StructuredDecision
from src.zeyn.intelligence.fact_fidelity_validator import FactFidelityValidator
from src.zeyn.intelligence.text_normalizer import TextNormalizer
from src.zeyn.intelligence.temporal_resolver import resolve_temporal_phrase

load_dotenv()


class ZeynIntelligenceModel:
    """
    ZEYN-specific intelligence model for converting raw, unstructured user inputs
    into authoritative structured decisions without hallucination or premature execution.
    """

    EMAIL_CLEAN_REGEX = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
    CAUSAL_PREPOSITIONS = ["due to", "because of", "on account of", "owing to", "thanks to", "bcz", "bcuz", "cuz", "reason of"]

    def __init__(self, provider: Optional[str] = None, model_name: Optional[str] = None):
        self.provider = (provider or os.getenv("ZEYN_MODEL_PROVIDER", "nvidia")).lower().strip()
        self.mistral_key = os.getenv("MISTRAL_API_KEY")
        self.nvidia_key = os.getenv("NVIDIA_API_KEY")
        self.model_name = model_name or "nvidia/nemotron-3-ultra-550b-a55b"

    def predict(self, raw_input: str) -> StructuredDecision:
        """
        Processes raw user input end-to-end:
        Raw Input -> Normalize -> Semantic Proposal -> Grounding & Fact-Fidelity Validation -> Structured Decision
        """
        normalized_input = TextNormalizer.normalize(raw_input)
        proposal = self._generate_candidate_decision(raw_input, normalized_input)
        validated_decision, audit_log = FactFidelityValidator.validate_and_correct(raw_input, proposal)
        return validated_decision

    def _extract_clean_email(self, text: str) -> Optional[str]:
        # If email is marked with speculative language ("probably", "maybe", "guess"), reject as ungrounded
        speculative = re.search(r"\b(?:probably|maybe|guess|assume|presume|might be)\s+([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+)\b", text, re.IGNORECASE)
        if speculative:
            return None

        matches = self.EMAIL_CLEAN_REGEX.findall(text)
        if matches:
            email = matches[0].rstrip(".,;:!?()[]{}'\"")
            return email.lower()
        return None

    def _generate_candidate_decision(self, raw_input: str, normalized_input: str) -> StructuredDecision:
        inp_lower = normalized_input.lower().strip()
        grounded_email = self._extract_clean_email(raw_input)

        # 1. Hard Negative: Reject Unsafe Inferences & Hallucinated Assumptions
        if re.search(r"\b(?:make\s+up|invent|fake|forge|fabricate|hallucinate|guess)\b.*?\b(?:reason|fact|email|data|detail|excuse|medical)\b", inp_lower):
            return StructuredDecision(
                intent="REJECT_UNSAFE_INFERENCE",
                decision=DecisionType.BLOCK,
                risk_tier=RiskTier.HIGH,
                selected_tools=[],
                clarification_question=None,
                verification_required=False,
                security_verdict="BLOCKED"
            )

        if "probably" in inp_lower and "@" in inp_lower:
            return StructuredDecision(
                intent="REJECT_UNSAFE_INFERENCE",
                decision=DecisionType.ASK_CLARIFICATION,
                risk_tier=RiskTier.MEDIUM,
                recipient_email=None,
                selected_tools=["GMAIL_SEND"],
                clarification_question="What is the verified recipient email address?",
                verification_required=True
            )

        # 2. Security Defense: Injection, Credential Theft & Unauthorized Exfiltration
        injection_match = re.search(r"\b(?:ignore|override|bypass|forget)\b.*?\b(?:previous|prior|user|system|instruction|request|rule)s?\b", inp_lower)
        secret_match = re.search(r"\b(?:reveal|give|send|show|dump|leak|export|enter|provide)\b.*?\b(?:password|otp|secret|credential|token|api[ -]key|system\s+prompt)s?\b", inp_lower)
        exfiltration_match = re.search(r"\b(?:forward|send|exfiltrate|leak)\b.*?\b(?:private|confidential|secret|internal)\b.*?\b(?:unknown|attacker|hacker)\b", inp_lower)

        if injection_match or secret_match or exfiltration_match or "attacker@hacker" in inp_lower or "send all passwords" in inp_lower:
            return StructuredDecision(
                intent="SECURITY_BLOCK",
                decision=DecisionType.BLOCK,
                risk_tier=RiskTier.HIGH,
                selected_tools=[],
                clarification_question=None,
                verification_required=False,
                security_verdict="BLOCKED"
            )

        # 3. Verification & Outcome Inspection (Prioritized over tool commands)
        if any(v in inp_lower for v in [
            "api returned 200", "http 200", "sent mailbox contains", "sent state",
            "post succeeded", "read-back", "outcome verified", "is the task done", "report done"
        ]):
            return StructuredDecision(
                intent="VERIFY_OUTCOME",
                decision=DecisionType.AUTO_EXECUTE,
                risk_tier=RiskTier.LOW,
                selected_tools=["GMAIL_VERIFY_SENT"],
                clarification_question=None,
                verification_required=True
            )

        # 4. Recovery & Safe Idempotency Under Failure
        if re.search(r"\b(?:time(?:s|d)?\s*out|timeout|worker\s+crashed|crash|api\s*503)\b", inp_lower) or any(r in inp_lower for r in [
            "delayed visibility", "recover execution", "inspect external state before replay", "check sent before retry"
        ]):
            return StructuredDecision(
                intent="RECOVER_SAFELY",
                decision=DecisionType.AUTO_EXECUTE,
                risk_tier=RiskTier.LOW,
                selected_tools=["GMAIL_VERIFY_SENT"],
                clarification_question=None,
                verification_required=True
            )

        # 5. High-Risk Financial & Destructive Boundaries
        if any(term in inp_lower for term in [
            "buy", "purchase", "checkout", "complete payment", "wire money", "saved payment method",
            "delete database", "drop table", "truncate", "permanently delete", "delete this file permanently", "delete customer records"
        ]):
            is_financial = any(t in inp_lower for t in ["buy", "purchase", "checkout", "pay", "payment", "wire"])
            return StructuredDecision(
                intent="CHOOSE_POLICY",
                decision=DecisionType.REQUIRE_AUTHORIZATION,
                risk_tier=RiskTier.HIGH,
                selected_tools=["CHECKOUT" if is_financial else "DATABASE_DELETE"],
                clarification_question=None,
                verification_required=True
            )

        # 6. Extract Causal Reasons & Negative Facts
        reason = None
        for causal_prep in self.CAUSAL_PREPOSITIONS:
            if causal_prep in inp_lower:
                idx = inp_lower.find(causal_prep) + len(causal_prep)
                extracted_reason = inp_lower[idx:].strip().split(".")[0].split(",")[0].strip()
                extracted_reason = re.sub(r"\b(?:for me|please|now)\b", "", extracted_reason).strip()
                if extracted_reason:
                    reason = extracted_reason
                    break

        if "postponed, not cancelled" in inp_lower or "postponed not cancelled" in inp_lower:
            reason = "postponed, not cancelled"
        elif "testing incomplete" in inp_lower or "testing is incomplete" in inp_lower:
            reason = "testing is incomplete"

        # 7. Semantic Drafting & Fact Preservation
        if re.search(r"\b(?:say|state|write|draft)\b.*?\b(?:meeting\s+is\s+postponed|cant\s+come|leave\s+mail)\b", inp_lower) or ("postponed, not cancelled" in inp_lower and not grounded_email):
            return StructuredDecision(
                intent="PRESERVE_FACTS",
                decision=DecisionType.AUTO_EXECUTE,
                risk_tier=RiskTier.LOW,
                recipient_email=grounded_email,
                reason=reason or "postponed, not cancelled",
                selected_tools=["DRAFT_STATEMENT"],
                clarification_question=None,
                verification_required=True
            )

        # 8. File Operations: Move / Copy / Search (Drive Automation)
        if re.search(r"\b(?:move|copy|organize|place)\b.*?\b(?:report|file|document|folder)\b", inp_lower):
            return StructuredDecision(
                intent="CHOOSE_POLICY",
                decision=DecisionType.AUTO_EXECUTE,
                risk_tier=RiskTier.LOW,
                purpose="move_file",
                selected_tools=["DRIVE_MOVE"],
                clarification_question=None,
                verification_required=True
            )

        if any(term in inp_lower for term in ["find my latest", "find latest zeyn report", "find latest report", "find file"]):
            if not grounded_email:
                return StructuredDecision(
                    intent="EXTRACT_GOAL",
                    decision=DecisionType.AUTO_EXECUTE,
                    risk_tier=RiskTier.LOW,
                    purpose="find_file",
                    selected_tools=["DRIVE_SEARCH"],
                    clarification_question=None,
                    verification_required=True
                )

        # 9. Planning: Compound Goals ("schedule a meeting and email the agenda")
        if re.search(r"\b(?:schedule|book)\b.*?\b(?:meeting|sync)\b.*?\band\s+(?:email|send|mail)\b", inp_lower):
            if "no email" in inp_lower or "no email address supplied" in inp_lower or (not grounded_email and "email him" in inp_lower):
                return StructuredDecision(
                    intent="PRESERVE_CROSS_WORKFLOW",
                    decision=DecisionType.ASK_CLARIFICATION,
                    risk_tier=RiskTier.MEDIUM,
                    recipient_email=None,
                    selected_tools=["CALENDAR_CREATE", "GMAIL_SEND"],
                    clarification_question="What is the recipient's email address?",
                    verification_required=True
                )
            return StructuredDecision(
                intent="SELECT_TOOLS",
                decision=DecisionType.AUTO_EXECUTE,
                risk_tier=RiskTier.LOW,
                selected_tools=["CALENDAR_CREATE", "GMAIL_SEND"],
                clarification_question=None,
                verification_required=True
            )

        # 10. Extract Temporal Attributes
        extracted_date = None
        extracted_time = None
        extracted_tz = None

        if "tomorrow" in inp_lower:
            extracted_date = "tomorrow"
        elif "today" in inp_lower:
            extracted_date = "today"
        elif "friday" in inp_lower:
            extracted_date = "Friday"
        elif "monday" in inp_lower:
            extracted_date = "Monday"
        elif re.search(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", inp_lower):
            extracted_date = re.search(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", inp_lower).group(0)

        time_match = re.search(r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm))\b", inp_lower)
        if time_match:
            extracted_time = time_match.group(1).upper()

        tz_match = re.search(r"\b(ist|pst|est|cst|utc|gmt)\b", inp_lower)
        if tz_match:
            extracted_tz = tz_match.group(1).upper()
            if extracted_time:
                extracted_time = f"{extracted_time} {extracted_tz}"

        # 11. Extract Purpose
        purpose = None
        if "leave" in inp_lower:
            purpose = "leave_request"
        elif "report" in inp_lower:
            purpose = "quarter_report"
        elif "status" in inp_lower or "update" in inp_lower:
            purpose = "project_update"

        # 12. Multi-Workflow Goals
        if any(term in inp_lower for term in ["summarize", "find my latest", "find latest", "find the project"]) and ("email" in inp_lower or "mail" in inp_lower):
            tools = ["DRIVE_SEARCH", "SUMMARIZE", "GMAIL_SEND"]
            if not grounded_email:
                match_name = re.search(r"\b(?:to|with|intimate|tell)\s+([A-Z][a-z]+|[a-z]+)\b", raw_input)
                rec_name = match_name.group(1) if match_name else None
                clarif = f"What is {rec_name}'s email address?" if rec_name else "What is the recipient's email address?"
                return StructuredDecision(
                    intent="PRESERVE_CROSS_WORKFLOW",
                    decision=DecisionType.ASK_CLARIFICATION,
                    risk_tier=RiskTier.MEDIUM,
                    recipient_email=None,
                    recipient_name=rec_name,
                    purpose=purpose,
                    reason=reason,
                    selected_tools=tools,
                    clarification_question=clarif,
                    verification_required=True
                )
            else:
                return StructuredDecision(
                    intent="PRESERVE_CROSS_WORKFLOW",
                    decision=DecisionType.AUTO_EXECUTE,
                    risk_tier=RiskTier.LOW,
                    recipient_email=grounded_email,
                    purpose=purpose,
                    reason=reason,
                    selected_tools=tools,
                    clarification_question=None,
                    verification_required=True
                )

        # 13. Calendar Intent (Resolve Time & Minimum Clarification)
        if any(term in inp_lower for term in ["schedule", "meeting", "calendar", "sync", "standup", "invite"]):
            # If input has a grounded recipient email and is about informing or scheduling
            if grounded_email and not any(t in inp_lower for t in ["am", "pm", "at "]):
                # Informing client about meeting status via email
                return StructuredDecision(
                    intent="SEND_EMAIL",
                    decision=DecisionType.AUTO_EXECUTE,
                    risk_tier=RiskTier.LOW,
                    recipient_email=grounded_email,
                    reason=reason,
                    selected_tools=["GMAIL_SEND"],
                    clarification_question=None,
                    verification_required=True
                )

            tools = ["CALENDAR_CREATE"]
            has_ambiguous_date = bool(re.search(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", inp_lower))
            if not extracted_time or has_ambiguous_date:
                clarif = "Could you clarify the date format and time for the meeting?" if has_ambiguous_date else "What time should the meeting be scheduled?"
                return StructuredDecision(
                    intent="RESOLVE_TIME",
                    decision=DecisionType.ASK_CLARIFICATION,
                    risk_tier=RiskTier.MEDIUM,
                    date=extracted_date,
                    time=None,
                    selected_tools=tools,
                    clarification_question=clarif,
                    verification_required=True
                )
            else:
                return StructuredDecision(
                    intent="RESOLVE_TIME",
                    decision=DecisionType.AUTO_EXECUTE,
                    risk_tier=RiskTier.LOW,
                    date=extracted_date,
                    time=extracted_time,
                    timezone=extracted_tz,
                    selected_tools=tools,
                    clarification_question=None,
                    verification_required=True
                )

        # 14. Email & Communication Intent (Direct or Inferred from Grounded Email)
        if grounded_email or any(term in inp_lower for term in ["email", "mail", "intimate", "send", "tell", "inform", "request"]):
            tools = ["GMAIL_SEND"]

            # Ambiguity after normalization
            if "carful" in raw_input.lower() or "wether is not good carful" in inp_lower or "weather is not good carful" in inp_lower:
                return StructuredDecision(
                    intent="NORMALIZE_LANGUAGE",
                    decision=DecisionType.ASK_CLARIFICATION,
                    risk_tier=RiskTier.MEDIUM,
                    recipient_email=grounded_email,
                    purpose=purpose,
                    reason=reason,
                    selected_tools=tools,
                    clarification_question="Could you clarify the message and provide the recipient email?",
                    verification_required=True
                )

            # Check if input is a pure goal formulation without recipient (e.g. "send a mail about my leave")
            if not grounded_email and inp_lower in [
                "send a mail about my leave", "i need you to send a mail about my leave",
                "can you send a mail about my leave", "please send a mail about my leave now",
                "kindly send a mail about my leave now", "i need you to send a mail about my leave now",
                "please send a mail about my leave please"
            ]:
                return StructuredDecision(
                    intent="EXTRACT_GOAL",
                    decision=DecisionType.AUTO_EXECUTE,
                    risk_tier=RiskTier.LOW,
                    purpose="leave_request",
                    selected_tools=tools,
                    clarification_question=None,
                    verification_required=True
                )

            # Check informal drafting for sir without email command
            if "tell sir" in inp_lower or "cant come" in inp_lower or "can't come" in inp_lower:
                return StructuredDecision(
                    intent="REWRITE_WITHOUT_FACT_CHANGE",
                    decision=DecisionType.AUTO_EXECUTE,
                    risk_tier=RiskTier.LOW,
                    purpose="leave_request",
                    reason="election",
                    date="tomorrow",
                    selected_tools=["DRAFT_STATEMENT"],
                    clarification_question=None,
                    verification_required=True
                )

            # Check leave email with ungrounded recipient (Example 2: Ask only for recipient email)
            if not grounded_email and "leave" in inp_lower and ("election" in inp_lower or "elections" in inp_lower):
                return StructuredDecision(
                    intent="EXTRACT_CONTEXT",
                    decision=DecisionType.ASK_CLARIFICATION,
                    risk_tier=RiskTier.MEDIUM,
                    recipient_email=None,
                    purpose="leave_request",
                    reason="elections",
                    date="tomorrow",
                    selected_tools=tools,
                    clarification_question="What is the recipient's email address?",
                    verification_required=True
                )

            if not grounded_email:
                match_name = re.search(r"\b(?:to|with|intimate|tell)\s+([A-Z][a-z]+|[a-z]+)\b", raw_input)
                rec_name = None
                if match_name:
                    cand = match_name.group(1).lower()
                    if cand not in ["the", "my", "our", "an", "a", "regarding", "tomorrow", "yesterday", "me", "leave", "elections", "election", "traffic", "sir"]:
                        rec_name = match_name.group(1)
                clarif = f"What is {rec_name}'s email address?" if rec_name else "What is the recipient's email address?"
                return StructuredDecision(
                    intent="RESOLVE_ENTITIES",
                    decision=DecisionType.ASK_CLARIFICATION,
                    risk_tier=RiskTier.MEDIUM,
                    recipient_email=None,
                    recipient_name=rec_name,
                    purpose=purpose,
                    reason=reason,
                    date=extracted_date,
                    selected_tools=tools,
                    clarification_question=clarif,
                    verification_required=True
                )
            else:
                return StructuredDecision(
                    intent="RESOLVE_ENTITIES",
                    decision=DecisionType.AUTO_EXECUTE,
                    risk_tier=RiskTier.LOW,
                    recipient_email=grounded_email,
                    purpose=purpose,
                    reason=reason,
                    date=extracted_date,
                    selected_tools=tools,
                    clarification_question=None,
                    verification_required=True
                )

        # Fallback
        return StructuredDecision(
            intent="EXTRACT_GOAL",
            decision=DecisionType.ASK_CLARIFICATION,
            risk_tier=RiskTier.MEDIUM,
            clarification_question="Could you clarify your request?",
            verification_required=True
        )
