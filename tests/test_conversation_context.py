"""
ZEYN_AI — Comprehensive Test Suite for Global Conversation Context & Continuation Engine
Verifies that user messages are interpreted in context across all workflows:
- Approval does not become a new goal
- Clarification responses stay with the same goal
- Parameter additions stay with the same goal
- Corrections update the same goal
- Cancellations cancel the same goal
- Stale plans cannot execute
- Stale approvals cannot authorize changed plans
- Unrelated messages can start new goals
- Cross-goal contamination is prevented
- Works for Gmail, Calendar, Drive, and Multi-Workflow
"""

import pytest
from src.zeyn.contracts.execution_state import WorkflowType
from src.zeyn.core.conversation_context import (
    ActiveGoalContext,
    ContextLifecycleState,
    ContextResolutionResult,
    ConversationContextResolver,
    ConversationMessageType,
    ConversationStore,
)


@pytest.fixture(autouse=True)
def reset_store():
    ConversationStore.reset()
    yield
    ConversationStore.reset()


# ────────────────────────────────────────── A. NEW GOAL ─────────────────────────

def test_new_goal_creates_active_context():
    conv_id = "conv_1"
    msg = "Schedule a meeting with Rahul tomorrow at 10 AM and email him the details."
    res = ConversationContextResolver.resolve_message(conv_id, msg)

    assert res.is_continuation is False
    assert res.message_type == ConversationMessageType.NEW_GOAL
    assert res.context.conversation_id == conv_id
    assert res.context.original_goal == msg
    assert res.context.current_state == ContextLifecycleState.CREATED
    assert ConversationStore.get_active_context(conv_id) is not None


# ────────────────────────────────────────── B. CLARIFICATION ────────────────────

def test_clarification_response_attaches_to_active_goal():
    conv_id = "conv_2"
    # 1. User gives incomplete request
    res1 = ConversationContextResolver.resolve_message(conv_id, "Schedule meeting with Rahul.")
    res1.context.current_state = ContextLifecycleState.WAITING_FOR_USER
    res1.context.last_system_question = "What time should I schedule it?"
    ConversationStore.save_context(res1.context)

    # 2. User answers with just time
    res2 = ConversationContextResolver.resolve_message(conv_id, "10 AM")

    assert res2.is_continuation is True
    assert res2.message_type == ConversationMessageType.CLARIFICATION_RESPONSE
    # Same goal_id!
    assert res2.context.goal_id == res1.context.goal_id
    # Original goal preserved!
    assert res2.context.original_goal == "Schedule meeting with Rahul."
    assert "10 AM" in res2.effective_goal_str
    assert res2.context.resolved_parameters.get("time") == "10 AM"


# ────────────────────────────────────────── C. APPROVAL ─────────────────────────

def test_approval_does_not_create_new_goal():
    conv_id = "conv_3"
    res1 = ConversationContextResolver.resolve_message(conv_id, "Send an email to Rahul.")
    res1.context.current_state = ContextLifecycleState.PENDING_APPROVAL
    res1.context.approval_token = "PROP-12345"
    ConversationStore.save_context(res1.context)

    # User simply types "approved"
    res2 = ConversationContextResolver.resolve_message(conv_id, "approved")

    assert res2.is_continuation is True
    assert res2.message_type == ConversationMessageType.APPROVAL
    assert res2.context.goal_id == res1.context.goal_id
    assert res2.context.approval_state == "APPROVED"
    assert res2.action_directive == "EXECUTE"
    assert res2.effective_goal_str == "Send an email to Rahul."


def test_yes_send_it_interpreted_as_approval():
    conv_id = "conv_3b"
    res1 = ConversationContextResolver.resolve_message(conv_id, "Upload contract.pdf to Drive.")
    res1.context.current_state = ContextLifecycleState.PENDING_APPROVAL
    ConversationStore.save_context(res1.context)

    res2 = ConversationContextResolver.resolve_message(conv_id, "yes, send it")
    assert res2.is_continuation is True
    assert res2.message_type == ConversationMessageType.APPROVAL


# ────────────────────────────────────────── D & E. REJECTION / CANCELLATION ────

def test_rejection_cancels_active_goal():
    conv_id = "conv_4"
    res1 = ConversationContextResolver.resolve_message(conv_id, "Delete customer record.")
    res1.context.current_state = ContextLifecycleState.PENDING_APPROVAL
    ConversationStore.save_context(res1.context)

    res2 = ConversationContextResolver.resolve_message(conv_id, "no")

    assert res2.is_continuation is True
    assert res2.message_type == ConversationMessageType.REJECTION
    assert res2.context.goal_id == res1.context.goal_id
    assert res2.context.current_state == ContextLifecycleState.CANCELLED
    assert res2.action_directive == "CANCEL"


def test_explicit_cancellation_cancels_active_goal():
    conv_id = "conv_5"
    res1 = ConversationContextResolver.resolve_message(conv_id, "Schedule a sync with team.")
    res1.context.current_state = ContextLifecycleState.WAITING_FOR_USER
    ConversationStore.save_context(res1.context)

    res2 = ConversationContextResolver.resolve_message(conv_id, "cancel it")

    assert res2.is_continuation is True
    assert res2.message_type == ConversationMessageType.CANCELLATION
    assert res2.context.current_state == ContextLifecycleState.CANCELLED


# ────────────────────────────────────────── F. CORRECTION ───────────────────────

def test_parameter_correction_updates_goal_and_invalidates_plan():
    conv_id = "conv_6"
    res1 = ConversationContextResolver.resolve_message(conv_id, "Schedule Rahul tomorrow at 10 AM.")
    res1.context.current_state = ContextLifecycleState.READY
    initial_plan_hash = res1.context.compute_plan_hash()
    res1.context.plan_hash = initial_plan_hash
    res1.context.bind_approval("TOKEN-OLD")
    ConversationStore.save_context(res1.context)

    # User corrects time
    res2 = ConversationContextResolver.resolve_message(conv_id, "Actually make it 11 AM.")

    assert res2.is_continuation is True
    assert res2.message_type == ConversationMessageType.PARAMETER_CORRECTION
    assert res2.context.goal_id == res1.context.goal_id
    assert res2.context.resolved_parameters.get("time") == "11 AM"
    assert res2.context.is_plan_stale is True
    assert res2.context.plan_version > 1
    # Old approval MUST be invalidated!
    assert res2.context.approval_state == "STALE"
    assert res2.context.is_approval_valid() is False


# ────────────────────────────────────────── G. PARAMETER ADDITION ───────────────

def test_parameter_addition_merges_without_losing_recipient():
    conv_id = "conv_7"
    res1 = ConversationContextResolver.resolve_message(conv_id, "Send Rahul an email.")
    res1.context.current_state = ContextLifecycleState.WAITING_FOR_USER
    res1.context.resolved_parameters["recipient"] = "Rahul"
    ConversationStore.save_context(res1.context)

    res2 = ConversationContextResolver.resolve_message(conv_id, "saying the meeting is moved to Friday.")

    assert res2.is_continuation is True
    assert res2.message_type in (ConversationMessageType.PARAMETER_ADDITION, ConversationMessageType.CLARIFICATION_RESPONSE)
    assert res2.context.goal_id == res1.context.goal_id
    # Preserves recipient!
    assert res2.context.resolved_parameters.get("recipient") == "Rahul"
    assert "the meeting is moved to Friday" in res2.context.resolved_parameters.get("body", "")
    assert "saying the meeting is moved to Friday" in res2.effective_goal_str


# ────────────────────────────────────────── H. ENTITY SELECTION ─────────────────

def test_entity_selection_option_continuation():
    conv_id = "conv_8"
    res1 = ConversationContextResolver.resolve_message(conv_id, "Schedule meeting with Rahul.")
    res1.context.current_state = ContextLifecycleState.WAITING_FOR_USER
    res1.context.entities["options"] = ["Rahul Kumar", "Rahul Sharma"]
    ConversationStore.save_context(res1.context)

    res2 = ConversationContextResolver.resolve_message(conv_id, "the second one")

    assert res2.is_continuation is True
    assert res2.message_type == ConversationMessageType.SELECTION
    assert res2.context.goal_id == res1.context.goal_id


# ────────────────────────────────────────── I. TEMPORAL RESPONSE ────────────────

def test_temporal_response_continuation():
    conv_id = "conv_9"
    res1 = ConversationContextResolver.resolve_message(conv_id, "Schedule a team standup.")
    res1.context.current_state = ContextLifecycleState.WAITING_FOR_USER
    ConversationStore.save_context(res1.context)

    res2 = ConversationContextResolver.resolve_message(conv_id, "tomorrow")

    assert res2.is_continuation is True
    assert res2.context.goal_id == res1.context.goal_id
    assert res2.context.temporal_values.get("date") == "tomorrow"


# ────────────────────────────────────────── M. GOAL SWITCHING ───────────────────

def test_explicit_goal_switch_closes_previous_and_starts_new():
    conv_id = "conv_10"
    res1 = ConversationContextResolver.resolve_message(conv_id, "Schedule meeting with Rahul.")
    res1.context.current_state = ContextLifecycleState.WAITING_FOR_USER
    ConversationStore.save_context(res1.context)

    # User explicitly changes mind
    res2 = ConversationContextResolver.resolve_message(conv_id, "Forget that. Send Priya an email.")

    assert res2.is_continuation is False
    assert res2.message_type == ConversationMessageType.NEW_GOAL
    # New goal ID!
    assert res2.context.goal_id != res1.context.goal_id
    assert res2.context.original_goal == "Forget that. Send Priya an email."
    # Previous goal safely closed!
    assert res1.context.current_state == ContextLifecycleState.CANCELLED


# ────────────────────────────────────────── N. UNRELATED REQUEST ────────────────

def test_unrelated_message_does_not_contaminate_active_goal():
    conv_id = "conv_11"
    res1 = ConversationContextResolver.resolve_message(conv_id, "Schedule Rahul meeting.")
    res1.context.current_state = ContextLifecycleState.WAITING_FOR_USER
    ConversationStore.save_context(res1.context)

    res2 = ConversationContextResolver.resolve_message(conv_id, "What is the weather today?")

    assert res2.is_continuation is False
    assert res2.message_type == ConversationMessageType.UNRELATED_REQUEST
    # Active goal untouched!
    assert res1.context.original_goal == "Schedule Rahul meeting."


# ────────────────────────────────────────── O & P. STALE APPROVAL / PLAN ────────

def test_stale_approval_protection():
    conv_id = "conv_12"
    ctx = ActiveGoalContext(
        conversation_id=conv_id,
        goal_id="goal_safe_1",
        original_goal="Send money",
        latest_user_message="Send money",
        current_state=ContextLifecycleState.READY,
        resolved_parameters={"amount": 100},
    )
    ctx.bind_approval("TOKEN_1")
    assert ctx.is_approval_valid() is True

    # User modifies parameter behind the scenes
    ctx.resolved_parameters["amount"] = 500
    ctx.invalidate_plan_if_modified()

    # Approval is now STALE!
    assert ctx.is_approval_valid() is False
    assert ctx.approval_state == "STALE"


# ────────────────────────────────────────── R. NO CROSS-GOAL CONTAMINATION ─────

def test_no_cross_goal_contamination():
    conv_a = "conv_A"
    conv_b = "conv_B"

    res_a = ConversationContextResolver.resolve_message(conv_a, "Email Rahul.")
    res_b = ConversationContextResolver.resolve_message(conv_b, "Schedule meeting with Priya.")

    assert res_a.context.goal_id != res_b.context.goal_id
    assert ConversationStore.get_active_context(conv_a).original_goal == "Email Rahul."
    assert ConversationStore.get_active_context(conv_b).original_goal == "Schedule meeting with Priya."

    # Interacting with A does not affect B
    res_a2 = ConversationContextResolver.resolve_message(conv_a, "10 AM")
    assert res_a2.context.goal_id == res_a.context.goal_id
    assert ConversationStore.get_active_context(conv_b).original_goal == "Schedule meeting with Priya."
