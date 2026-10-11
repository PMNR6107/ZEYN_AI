"""
ZEYN_AI — Global Conversation Context & Continuation Engine
Shared core infrastructure providing conversational memory, context resolution,
parameter merging, stale plan protection, approval binding, and lifecycle management
across ALL ZEYN workflows (Gmail, Calendar, Drive, Multi-Workflow, and future verticals).
"""

from datetime import datetime, timezone
from enum import Enum
import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple
import uuid
from pydantic import BaseModel, Field

from src.zeyn.contracts.execution_state import (
    ExecutionStatus,
    FinalVerdict,
    GoalExecutionResult,
    WorkflowType,
)


# ────────────────────────────────────────── Message Types ─────────────────────

class ConversationMessageType(str, Enum):
    NEW_GOAL = "NEW_GOAL"
    CLARIFICATION_RESPONSE = "CLARIFICATION_RESPONSE"
    APPROVAL = "APPROVAL"
    REJECTION = "REJECTION"
    CANCELLATION = "CANCELLATION"
    PARAMETER_CORRECTION = "PARAMETER_CORRECTION"
    PARAMETER_ADDITION = "PARAMETER_ADDITION"
    SELECTION = "SELECTION"
    CONFIRMATION = "CONFIRMATION"
    EXECUTION_COMMAND = "EXECUTION_COMMAND"
    FOLLOW_UP = "FOLLOW_UP"
    UNRELATED_REQUEST = "UNRELATED_REQUEST"


# ────────────────────────────────────────── Lifecycle States ──────────────────

class ContextLifecycleState(str, Enum):
    # Active states (can consume continuations)
    CREATED = "CREATED"
    CONTRACTING = "CONTRACTING"
    PLANNING = "PLANNING"
    READY = "READY"
    WAITING_FOR_USER = "WAITING_FOR_USER"
    PENDING_APPROVAL = "PENDING_APPROVAL"
    RUNNING = "RUNNING"
    OBSERVING = "OBSERVING"
    EVALUATING = "EVALUATING"
    VERIFYING = "VERIFYING"
    RECOVERING = "RECOVERING"

    # Terminal states (active context closed)
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    NOT_VERIFIED = "NOT_VERIFIED"
    PURGED = "PURGED"

    @property
    def is_active(self) -> bool:
        return self not in {
            ContextLifecycleState.COMPLETED,
            ContextLifecycleState.FAILED,
            ContextLifecycleState.CANCELLED,
            ContextLifecycleState.NOT_VERIFIED,
            ContextLifecycleState.PURGED,
        }


# ────────────────────────────────────────── Active Goal Context ───────────────

class ActiveGoalContext(BaseModel):
    """
    Shared ZEYN Core Context Object.
    Never duplicates per vertical — standard across all workflows.
    """
    conversation_id: str
    goal_id: str
    original_goal: str  # Critical invariant: NEVER overwritten by latest_user_message!
    latest_user_message: str
    user_email: str = "manju.papasani@gmail.com"
    workflow: WorkflowType = WorkflowType.MULTI_WORKFLOW
    current_state: ContextLifecycleState = ContextLifecycleState.CREATED
    
    # Plan & Stale Plan Protection
    execution_plan: List[Dict[str, Any]] = Field(default_factory=list)
    plan_version: int = 1
    plan_hash: str = ""
    is_plan_stale: bool = False
    
    # Completed / Pending steps
    completed_steps: List[Dict[str, Any]] = Field(default_factory=list)
    pending_steps: List[Dict[str, Any]] = Field(default_factory=list)
    
    # Structured Parameters
    required_parameters: List[str] = Field(default_factory=list)
    missing_parameters: List[str] = Field(default_factory=list)
    resolved_parameters: Dict[str, Any] = Field(default_factory=dict)
    
    # Approval Binding
    approval_required: bool = False
    approval_state: str = "NONE"  # NONE, PENDING, APPROVED, REJECTED, STALE
    approval_token: Optional[str] = None
    approval_hash: Optional[str] = None  # Cryptographically binds approval to specific plan_hash!
    
    # Dialog Context
    last_system_question: Optional[str] = None
    last_system_response: Optional[str] = None
    
    # Grounding Entities
    entities: Dict[str, Any] = Field(default_factory=dict)
    temporal_values: Dict[str, Any] = Field(default_factory=dict)
    files: List[str] = Field(default_factory=list)
    recipients: List[str] = Field(default_factory=list)
    
    # Provenance
    evidence_references: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def compute_plan_hash(self) -> str:
        """Computes deterministic hash of current parameters and plan version."""
        raw = f"{self.goal_id}:{self.plan_version}:{sorted(self.resolved_parameters.items())}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def bind_approval(self, token: str) -> None:
        """Binds an approval token to the CURRENT plan hash."""
        self.approval_state = "APPROVED"
        self.approval_token = token
        self.approval_hash = self.compute_plan_hash()

    def is_approval_valid(self) -> bool:
        """Verifies approval is not stale due to parameter modifications."""
        if self.approval_state != "APPROVED" or not self.approval_hash:
            return False
        return self.approval_hash == self.compute_plan_hash() and not self.is_plan_stale

    def invalidate_plan_if_modified(self) -> None:
        """Marks plan as stale and invalidates previous approval upon parameter change."""
        self.plan_version += 1
        self.is_plan_stale = True
        self.plan_hash = self.compute_plan_hash()
        if self.approval_state == "APPROVED":
            self.approval_state = "STALE"
            self.approval_hash = None


# ────────────────────────────────────────── Resolution Output ─────────────────

class ContextResolutionResult(BaseModel):
    is_continuation: bool
    message_type: ConversationMessageType
    context: ActiveGoalContext
    effective_goal_str: str
    revalidation_required: bool = False
    action_directive: str = "EXECUTE"  # "EXECUTE", "AWAIT_INPUT", "CANCEL", "ROUTE_NEW"
    explanation: str = ""


# ────────────────────────────────────────── Context Resolver ──────────────────

class ConversationContextResolver:
    """
    Global Core Component: Evaluates EVERY user message in conversation context
    BEFORE standard goal routing occurs.
    """

    # Semantic Patterns
    APPROVAL_PATTERNS = [
        r"^(?:yes|yep|yeah|sure|ok|okay|approved|approve|confirm|confirmed|proceed|go\s+ahead|do\s+it|send\s+it|dispatch)\b",
    ]
    REJECTION_PATTERNS = [
        r"^(?:no|nope|cancel|cancelled|abort|reject|rejected|don't|stop|halt)\b",
    ]
    CANCELLATION_PATTERNS = [
        r"\b(?:cancel\s+(?:it|this|that|goal|meeting|email)|forget\s+(?:it|about\s+that)|drop\s+it|nevermind)\b",
    ]
    CORRECTION_PATTERNS = [
        r"\b(?:actually|instead|rather|change\s+it\s+to|change\s+to|make\s+it|reschedule\s+to|switch\s+to|not\s+that\s+one|not\s+that)\b",
        r"\b(?:not\s+\w+,\s*but\s+\w+)\b",
        r"\b(?:send\s+(?:it\s+)?to\s+[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+\s+instead)\b",
    ]
    SELECTION_PATTERNS = [
        r"^(?:the\s+)?(?:first|second|third|fourth|1st|2nd|3rd|4th|one|option\s+\d+|number\s+\d+)\b",
    ]
    UNRELATED_PATTERNS = [
        r"\b(?:weather|joke|who\s+are\s+you|what\s+time\s+is\s+it|who\s+made\s+you|search\s+web)\b",
    ]
    GOAL_SWITCH_PATTERNS = [
        r"\b(?:forget\s+(?:that|it)|never\s*mind|instead\s+(?:let's|can\s+we)|instead\s+of\s+that)\b",
    ]

    # Independent Workspace Command Patterns (Always start fresh goal, never pollute existing context)
    NEW_COMMAND_PATTERNS = [
        # Drive actions
        r"\b(?:create|make)\s+(?:a\s+)?folder\b",
        r"\b(?:upload|download)\b",
        r"\b(?:share)\s+.*?\s+with\b",
        r"\b(?:is\s+(?:there\s+)?(?:a\s+|an\s+|the\s+)?(?:folder|directory|file|dir)|folder\s+name|is\s+folder\b)",
        r"\b(?:where\s+is\s+my|find\s+file|search\s+drive|list\s+files)\b",
        r"\b(?:find|search|locate|look\s+for|show\s+me)\s+[a-zA-Z0-9_\-\.]+\.(?:pdf|xlsx|xls|docx|doc|csv|txt|json|png|jpg|pptx|zip)\b",
        r"\b(?:find|search|locate|look\s+for|show\s+me)\s+.*?\s+file\b",
        # Calendar actions
        r"\b(?:schedule|reschedule|book|set\s+up)\s+(?:a\s+|an\s+|the\s+)?(?:meeting|call|sync|event|appointment)\b",
        r"\b(?:add|put)\s+.*?\s+(?:to|on)\s+(?:my\s+)?calendar\b",
        r"\b(?:put|add)\s+.*?(?:meeting|discussion|session|call|event|sync)\b",
        r"\b(?:create|make)\s+.*?(?:calendar\s+event|event\s+in\s+calendar|meeting|session|discussion)\b",
        r"\b(?:invite)\s+[a-zA-Z0-9_]+\s+(?:to\s+(?:a\s+|the\s+)?(?:meeting|call|event))\b",
        r"\b(?:check\s+(?:my\s+)?(?:calendar|schedule)|what\'s\s+on\s+my\s+calendar|am\s+i\s+free)\b",
        # Gmail actions
        r"\b(?:send|shoot|forward|dispatch|write|compose)\s+(?:an?\s+)?(?:email|mail|message)\b",
        r"\b(?:send)\s+(?:an?\s+)?(?:email|mail|message)?\s*(?:from\s+[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+\s+)?(?:to\s+)?[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+\b",
        r"\b(?:email|mail)\s+(?:him|her|them|[a-zA-Z0-9_]+|[a-zA-Z0-9_.+-]+@)\b",
        r"\b(?:check\s+(?:my\s+)?(?:email|emails|inbox|gmail)|did\s+i\s+receive|have\s+i\s+received)\b",
    ]

    @classmethod
    def classify_message(
        cls,
        context: Optional[ActiveGoalContext],
        message: str,
    ) -> ConversationMessageType:
        """
        Classifies incoming message based on content AND active conversation state.
        Never relies purely on keyword strings out-of-context.
        """
        text = message.strip()
        lower = text.lower()

        # Check if message is an unrelated conversational query
        if any(re.search(pat, lower) for pat in cls.UNRELATED_PATTERNS):
            return ConversationMessageType.UNRELATED_REQUEST

        # If no active goal or goal reached terminal state -> Check if new goal
        if not context or not context.current_state.is_active:
            return ConversationMessageType.NEW_GOAL

        # Explicit goal switch with cancellation
        if any(re.search(pat, lower) for pat in cls.GOAL_SWITCH_PATTERNS):
            return ConversationMessageType.NEW_GOAL

        # Check explicit cancellation
        if any(re.search(pat, lower) for pat in cls.CANCELLATION_PATTERNS):
            return ConversationMessageType.CANCELLATION

        # Check parameter corrections (e.g. 'actually make it 3 PM', 'instead send to ...', 'not that one')
        if any(re.search(pat, lower) for pat in cls.CORRECTION_PATTERNS):
            return ConversationMessageType.PARAMETER_CORRECTION

        # If message is an explicit new independent command (Drive, Calendar, Gmail action),
        # it MUST start a fresh goal and NEVER contaminate the previous context.
        # Exception: parameter additions building on existing goal (e.g. "also email him the details")
        is_continuation_phrase = any(lower.startswith(w) for w in ["also", "and email", "and send", "plus", "and schedule", "saying", "tell him", "tell her", "tell them", "that ", "his email is", "her email is", "my email is"])
        if any(re.search(pat, lower) for pat in cls.NEW_COMMAND_PATTERNS) and not is_continuation_phrase:
            return ConversationMessageType.NEW_GOAL

        # If goal is PENDING_APPROVAL:
        if context.current_state == ContextLifecycleState.PENDING_APPROVAL:
            # Check rejection
            if any(re.search(pat, lower) for pat in cls.REJECTION_PATTERNS) and not any(w in lower for w in ["yes", "approve", "confirm"]):
                return ConversationMessageType.REJECTION
            # Check correction during review
            if any(re.search(pat, lower) for pat in cls.CORRECTION_PATTERNS):
                return ConversationMessageType.PARAMETER_CORRECTION
            # Check approval
            if any(re.search(pat, lower) for pat in cls.APPROVAL_PATTERNS):
                return ConversationMessageType.APPROVAL

        # If goal is WAITING_FOR_USER (Clarification needed):
        if context.current_state == ContextLifecycleState.WAITING_FOR_USER:
            # Check selection from disambiguation list
            if any(re.search(pat, lower) for pat in cls.SELECTION_PATTERNS):
                return ConversationMessageType.SELECTION
            # Check cancellation
            if any(re.search(pat, lower) for pat in cls.CANCELLATION_PATTERNS) or lower in ["no", "cancel", "stop"]:
                return ConversationMessageType.CANCELLATION
            # Check parameter correction
            if any(re.search(pat, lower) for pat in cls.CORRECTION_PATTERNS):
                return ConversationMessageType.PARAMETER_CORRECTION
            
            # Domain Switch Guard: If current goal is Calendar, but user enters Drive command, it's a NEW_GOAL!
            if context.workflow == WorkflowType.CALENDAR and any(w in lower for w in ["folder", "drive", "upload", "download"]):
                return ConversationMessageType.NEW_GOAL
            if context.workflow == WorkflowType.DRIVE and any(w in lower for w in ["meeting", "schedule", "calendar", "appointment"]):
                return ConversationMessageType.NEW_GOAL

            # Otherwise, it's a clarification response or parameter addition
            return ConversationMessageType.CLARIFICATION_RESPONSE

        # If goal is in progress / ready / contracting:
        if any(re.search(pat, lower) for pat in cls.CORRECTION_PATTERNS):
            return ConversationMessageType.PARAMETER_CORRECTION

        # Direct execution confirmations
        if lower in ["send it", "do it", "proceed", "continue", "go ahead"]:
            return ConversationMessageType.EXECUTION_COMMAND

        # Check parameter additions (e.g. "saying the meeting is confirmed")
        if any(lower.startswith(w) for w in ["saying", "that", "about", "for", "at", "to", "with", "titled", "named"]):
            return ConversationMessageType.PARAMETER_ADDITION

        # Default in active state: interpret as clarification response or follow-up
        return ConversationMessageType.CLARIFICATION_RESPONSE

    @classmethod
    def resolve_message(
        cls,
        conversation_id: str,
        message: str,
        user_email: str = "manju.papasani@gmail.com",
    ) -> ContextResolutionResult:
        """
        Main entry point. Evaluates message against Active Goal Context.
        Never blindly routes raw message as a new goal.
        """
        from src.zeyn.intelligence.text_normalizer import TextNormalizer
        norm_message = TextNormalizer.normalize(message)
        active_context = ConversationStore.get_active_context(conversation_id)
        msg_type = cls.classify_message(active_context, norm_message)

        # ── CASE 1: NEW GOAL (No active context OR explicit goal switch) ──
        if msg_type == ConversationMessageType.NEW_GOAL or not active_context:
            if active_context and active_context.current_state.is_active:
                # Safely terminate previous goal without data loss
                active_context.current_state = ContextLifecycleState.CANCELLED
                active_context.updated_at = datetime.now(timezone.utc).isoformat()
                ConversationStore.save_context(active_context)

            new_goal_id = f"goal_{uuid.uuid4().hex[:10]}"
            new_ctx = ActiveGoalContext(
                conversation_id=conversation_id,
                goal_id=new_goal_id,
                original_goal=message,
                latest_user_message=message,
                user_email=user_email,
                current_state=ContextLifecycleState.CREATED,
            )
            ConversationStore.set_active_context(conversation_id, new_ctx)
            return ContextResolutionResult(
                is_continuation=False,
                message_type=ConversationMessageType.NEW_GOAL,
                context=new_ctx,
                effective_goal_str=message,
                revalidation_required=False,
                action_directive="ROUTE_NEW",
                explanation="Initiating fresh goal execution pipeline.",
            )

        # ── CASE 2: UNRELATED REQUEST ──
        if msg_type == ConversationMessageType.UNRELATED_REQUEST:
            return ContextResolutionResult(
                is_continuation=False,
                message_type=ConversationMessageType.UNRELATED_REQUEST,
                context=active_context,
                effective_goal_str=message,
                revalidation_required=False,
                action_directive="ROUTE_NEW",
                explanation="Message is an unrelated conversational query.",
            )

        # ── CASE 3: APPROVAL ──
        if msg_type == ConversationMessageType.APPROVAL:
            # Bind approval to context
            token = active_context.approval_token or f"APP-{uuid.uuid4().hex[:8].upper()}"
            active_context.bind_approval(token)
            active_context.current_state = ContextLifecycleState.RUNNING
            active_context.updated_at = datetime.now(timezone.utc).isoformat()
            ConversationStore.save_context(active_context)

            return ContextResolutionResult(
                is_continuation=True,
                message_type=ConversationMessageType.APPROVAL,
                context=active_context,
                effective_goal_str=active_context.original_goal,
                revalidation_required=False,
                action_directive="EXECUTE",
                explanation="User approved active goal. Proceeding to execution.",
            )

        # ── CASE 4: REJECTION OR CANCELLATION ──
        if msg_type in (ConversationMessageType.REJECTION, ConversationMessageType.CANCELLATION):
            active_context.current_state = ContextLifecycleState.CANCELLED
            active_context.approval_state = "REJECTED"
            active_context.updated_at = datetime.now(timezone.utc).isoformat()
            ConversationStore.save_context(active_context)

            return ContextResolutionResult(
                is_continuation=True,
                message_type=msg_type,
                context=active_context,
                effective_goal_str=active_context.original_goal,
                revalidation_required=False,
                action_directive="CANCEL",
                explanation="Active goal rejected/cancelled by user.",
            )

        # ── CASE 5: PARAMETER CORRECTION ──
        if msg_type == ConversationMessageType.PARAMETER_CORRECTION:
            # Stale plan protection: invalidate existing plan & approval
            active_context.invalidate_plan_if_modified()
            cls._apply_parameter_patch(active_context, message)
            
            # Construct updated effective goal
            effective_goal = cls._synthesize_effective_goal(active_context, message)
            active_context.latest_user_message = message
            active_context.current_state = ContextLifecycleState.PLANNING
            active_context.updated_at = datetime.now(timezone.utc).isoformat()
            ConversationStore.save_context(active_context)

            return ContextResolutionResult(
                is_continuation=True,
                message_type=ConversationMessageType.PARAMETER_CORRECTION,
                context=active_context,
                effective_goal_str=effective_goal,
                revalidation_required=True,
                action_directive="EXECUTE",
                explanation="Applied parameter correction. Stale plan invalidated; re-evaluating.",
            )

        # ── CASE 6: CLARIFICATION RESPONSE / ADDITION / SELECTION ──
        # Merge parameters into existing structured state
        active_context.latest_user_message = message
        cls._apply_parameter_patch(active_context, message)
        
        effective_goal = cls._synthesize_effective_goal(active_context, message)
        active_context.current_state = ContextLifecycleState.PLANNING
        active_context.updated_at = datetime.now(timezone.utc).isoformat()
        ConversationStore.save_context(active_context)

        return ContextResolutionResult(
            is_continuation=True,
            message_type=msg_type,
            context=active_context,
            effective_goal_str=effective_goal,
            revalidation_required=True,
            action_directive="EXECUTE",
            explanation=f"Merged continuation ({msg_type.value}) into active goal '{active_context.goal_id}'.",
        )

    @classmethod
    def _apply_parameter_patch(cls, context: ActiveGoalContext, message: str) -> None:
        """Merges extracted entities, temporal phrases, and text into resolved parameters."""
        lower = message.lower()
        is_correction = any(w in lower for w in ["actually", "instead", "rather", "change", "not that", "switch"])

        # Email recipient
        match_email = re.search(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", message)
        if match_email:
            em = match_email.group(0)
            context.resolved_parameters["recipient_email"] = em
            if is_correction:
                context.recipients = [em]
            elif em not in context.recipients:
                context.recipients.append(em)

        # Time / Hour
        match_time = re.search(r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm))\b", lower)
        if match_time:
            context.resolved_parameters["time"] = match_time.group(1).upper()
            context.temporal_values["time"] = match_time.group(1).upper()

        # Date / Relative day
        for d in ["tomorrow", "today", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]:
            if re.search(rf"\b{d}\b", lower):
                context.resolved_parameters["date"] = d
                context.temporal_values["date"] = d

        # Body core / Message text
        if "saying" in lower:
            body_text = message.split("saying", 1)[1].strip()
            context.resolved_parameters["body"] = body_text
        elif "tell him" in lower or "tell her" in lower:
            body_text = re.split(r"tell\s+(?:him|her)", message, flags=re.IGNORECASE)[1].strip()
            context.resolved_parameters["body"] = body_text

    @classmethod
    def _synthesize_effective_goal(cls, context: ActiveGoalContext, continuation_msg: str) -> str:
        """
        Synthesizes the effective goal expression while GUARANTEEING original_goal is preserved
        and preventing stale parameters from leaking into updated goals.
        """
        orig = context.original_goal.strip()
        cont = continuation_msg.strip()

        # Avoid duplicate phrases
        if cont.lower() in orig.lower():
            return orig

        # If continuation is 'tell him/her/them <statement>'
        if re.match(r"^tell\s+(?:him|her|them|[A-Za-z0-9_\.@]+)\s+(?:that\s+)?", cont, re.IGNORECASE):
            body_part = re.sub(r"^tell\s+(?:him|her|them|[A-Za-z0-9_\.@]+)\s+(?:that\s+)?", "", cont, flags=re.IGNORECASE).strip()
            return f"{orig} saying {body_part}"

        # If continuation starts with a preposition or conjunction
        if any(cont.lower().startswith(w) for w in ["saying", "that", "at", "for", "to", "with", "about"]):
            return f"{orig} {cont}"

        # If it's a correction ("actually make it 11 AM", "instead send to priya.sharma@svce.edu.in", "not that one, use report_v2.pdf")
        if any(w in cont.lower() for w in ["actually", "make it", "instead", "rather", "change", "not that", "switch"]):
            # Check if new email is provided
            match_new_email = re.search(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", cont)
            if match_new_email:
                new_em = match_new_email.group(0)
                # Replace old email in orig if exists
                if re.search(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", orig):
                    return re.sub(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", new_em, orig)
                return f"{orig} to {new_em}"

            # Check if new time is provided (e.g. "actually 3 PM", "make it 11 AM")
            match_new_time = re.search(r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm))\b", cont, re.IGNORECASE)
            if match_new_time:
                new_time = match_new_time.group(1)
                # Replace old time in orig
                if re.search(r"\b(?:at\s+)?\d{1,2}(?::\d{2})?\s*(?:am|pm)\b", orig, re.IGNORECASE):
                    return re.sub(r"\b(?:at\s+)?\d{1,2}(?::\d{2})?\s*(?:am|pm)\b", f"at {new_time}", orig, flags=re.IGNORECASE)
                return f"{orig} at {new_time}"

            # Check if new date is provided (e.g. "actually Friday", "make it tomorrow")
            for d in ["tomorrow", "today", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]:
                if re.search(rf"\b{d}\b", cont, re.IGNORECASE):
                    old_date_pat = r"\b(?:tomorrow|today|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
                    if re.search(old_date_pat, orig, re.IGNORECASE):
                        return re.sub(old_date_pat, d, orig, flags=re.IGNORECASE)
                    return f"{orig} on {d}"

            # Check if new filename is provided
            m_fn = re.search(r"\b([a-zA-Z0-9_\-\.]+\.(?:pdf|xlsx|xls|docx|doc|csv|txt|json|png|jpg|pptx|zip))\b", cont, re.IGNORECASE)
            if m_fn:
                new_fn = m_fn.group(1)
                old_fn_pat = r"\b[a-zA-Z0-9_\-\.]+\.(?:pdf|xlsx|xls|docx|doc|csv|txt|json|png|jpg|pptx|zip)\b"
                if re.search(old_fn_pat, orig, re.IGNORECASE):
                    return re.sub(old_fn_pat, new_fn, orig, flags=re.IGNORECASE)
                return f"{orig} {new_fn}"

            clean_patch = re.sub(r"^(?:actually\s+)?(?:make\s+it\s+|change\s+to\s+)", "", cont, flags=re.IGNORECASE).strip()
            return f"{orig} (updated: {clean_patch})"

        # If continuation is an email address
        if re.match(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$", cont):
            if re.search(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", orig):
                return re.sub(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", cont, orig)
            return f"{orig} with {cont}"

        # Default clean append
        return f"{orig} {cont}"


# ────────────────────────────────────────── Storage ───────────────────────────

class ConversationStore:
    """Session and context manager for conversations."""
    _ACTIVE_CONTEXTS: Dict[str, ActiveGoalContext] = {}
    _CONVERSATION_HISTORY: Dict[str, List[ActiveGoalContext]] = {}

    @classmethod
    def reset(cls) -> None:
        cls._ACTIVE_CONTEXTS.clear()
        cls._CONVERSATION_HISTORY.clear()

    @classmethod
    def get_active_context(cls, conversation_id: str) -> Optional[ActiveGoalContext]:
        ctx = cls._ACTIVE_CONTEXTS.get(conversation_id)
        if ctx and ctx.current_state.is_active:
            return ctx
        return None

    @classmethod
    def set_active_context(cls, conversation_id: str, context: ActiveGoalContext) -> None:
        cls._ACTIVE_CONTEXTS[conversation_id] = context
        if conversation_id not in cls._CONVERSATION_HISTORY:
            cls._CONVERSATION_HISTORY[conversation_id] = []
        cls._CONVERSATION_HISTORY[conversation_id].append(context)

    @classmethod
    def save_context(cls, context: ActiveGoalContext) -> None:
        cls._ACTIVE_CONTEXTS[context.conversation_id] = context

    @classmethod
    def close_active_context(cls, conversation_id: str) -> None:
        if conversation_id in cls._ACTIVE_CONTEXTS:
            del cls._ACTIVE_CONTEXTS[conversation_id]
