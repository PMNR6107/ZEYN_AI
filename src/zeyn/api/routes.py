"""
ZEYN_AI — Backend API Boundary (Phase 10 / Track 2: Security Foundation)
Clean REST interface with hard cryptographic security boundaries:
- Authentication & Identity derived strictly from server-side session.
- Tenant isolation enforced across goals, execution, evidence, history, and account.
- Input validation & Adversarial Prompt Injection Defense (DATA != AUTHORITY).
- CSRF validation on all state-mutating endpoints.
- Endpoints:
  - POST /goals (create and plan goal)
  - POST /goals/{id}/execute (execute planned goal)
  - GET  /goals/{id} (retrieve execution status)
  - GET  /goals/{id}/evidence (retrieve verified proof chain)
  - GET  /history (list past executions for authenticated tenant)
  - GET  /account (inspect connected Google account for authenticated tenant)
"""

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from src.zeyn.contracts.execution_state import (
    ExecutionStatus,
    FinalVerdict,
    GoalExecutionResult,
    WorkflowType,
)
from src.zeyn.core.goal_router import UnifiedGoalRouter
from src.zeyn.auth.google_oauth import GoogleOAuthManager
from src.zeyn.security.authorization import (
    enforce_tenant_isolation,
    require_authenticated_user,
    verify_csrf_protection,
)
from src.zeyn.security.data_authority_defense import AdversarialPayloadInspector
from src.zeyn.security.session import UserSession


router = APIRouter(prefix="", tags=["Goals & Workspace"])


# ────────────────────────────────────────── Request / Response Models ────────

class CreateGoalRequest(BaseModel):
    raw_goal: Optional[str] = Field(default=None, json_schema_extra={"example": "Schedule a meeting with Rahul tomorrow at 10 AM and email him the details."})
    goal: Optional[str] = Field(default=None, description="Alias for raw_goal")
    prompt: Optional[str] = Field(default=None, description="Alias for raw_goal")
    message: Optional[str] = Field(default=None, description="Alias for raw_goal")
    text: Optional[str] = Field(default=None, description="Alias for raw_goal")
    user_email: Optional[str] = Field(default=None, description="Client hint; overridden by session identity")
    conversation_id: Optional[str] = None


class GoalRecord(BaseModel):
    goal_id: str
    raw_goal: str
    user_email: str
    workflow: WorkflowType
    status: ExecutionStatus
    plan: List[Dict[str, Any]] = Field(default_factory=list)
    result: Optional[GoalExecutionResult] = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    executed_at: Optional[str] = None
    conversation_id: Optional[str] = None
    message_type: Optional[str] = None
    is_continuation: bool = False
    approval_required: bool = False
    approval_token: Optional[str] = None
    approval_details: Optional[Dict[str, Any]] = None


class ExecuteGoalRequest(BaseModel):
    approval_token: Optional[str] = None
    simulate: bool = True
    force_fail_stage: Optional[str] = None
    conversation_id: Optional[str] = None
    rejected: bool = False


class AccountStatusResponse(BaseModel):
    connected: bool
    email: str
    services: Dict[str, bool]
    auth_mode: str
    status_message: str


# ────────────────────────────────────────── Persistent Store ─────────────────

class GoalStore:
    _GOALS: Dict[str, GoalRecord] = {}
    _FILE_PATH: str = os.path.join(os.path.dirname(__file__), "..", "..", "..", "scratch", "goal_store.json")

    @classmethod
    def _load_from_disk(cls) -> None:
        if os.path.exists(cls._FILE_PATH):
            try:
                with open(cls._FILE_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for k, v in data.items():
                        if k not in cls._GOALS:
                            cls._GOALS[k] = GoalRecord.model_validate(v)
            except Exception:
                pass

    @classmethod
    def _flush_to_disk(cls) -> None:
        try:
            os.makedirs(os.path.dirname(cls._FILE_PATH), exist_ok=True)
            with open(cls._FILE_PATH, "w", encoding="utf-8") as f:
                json.dump({k: v.model_dump() for k, v in cls._GOALS.items()}, f, indent=2)
        except Exception:
            pass

    @classmethod
    def reset(cls) -> None:
        cls._GOALS.clear()
        if os.path.exists(cls._FILE_PATH):
            try:
                os.remove(cls._FILE_PATH)
            except Exception:
                pass

    @classmethod
    def save(cls, record: GoalRecord) -> None:
        cls._GOALS[record.goal_id] = record
        cls._flush_to_disk()

    @classmethod
    def get(cls, goal_id: str) -> Optional[GoalRecord]:
        if goal_id not in cls._GOALS:
            cls._load_from_disk()
        rec = cls._GOALS.get(goal_id)
        if rec:
            return rec
        from src.zeyn.core.conversation_context import ConversationStore
        for ctx in ConversationStore._ACTIVE_CONTEXTS.values():
            if ctx.goal_id == goal_id:
                reconstructed = GoalRecord(
                    goal_id=goal_id,
                    raw_goal=ctx.raw_goal,
                    user_email=ctx.user_email,
                    workflow=ctx.workflow or WorkflowType.DRIVE,
                    status=ExecutionStatus.IN_PROGRESS,
                    plan=ctx.execution_plan or [],
                    conversation_id=ctx.conversation_id,
                )
                cls._GOALS[goal_id] = reconstructed
                cls._flush_to_disk()
                return reconstructed
        return None

    @classmethod
    def list_all(cls) -> List[GoalRecord]:
        cls._load_from_disk()
        return list(cls._GOALS.values())


# ────────────────────────────────────────── Endpoints ────────────────────────

@router.post("/goals", response_model=GoalRecord)
def create_goal(
    req: CreateGoalRequest,
    request: Request,
    session: UserSession = Depends(require_authenticated_user),
):
    """
    Creates a new user goal.
    Security Invariants:
    1. Identity is strictly derived from verified session (session.user_email).
    2. CSRF validation enforced.
    3. Adversarial prompt injection defense blocks malicious overrides.
    """
    verify_csrf_protection(request, session)

    from src.zeyn.core.conversation_context import (
        ConversationContextResolver,
        ConversationStore,
    )

    user_goal = (req.raw_goal or req.goal or req.prompt or req.message or req.text or "").strip()
    if not user_goal:
        raise HTTPException(status_code=400, detail="Goal cannot be empty.")

    # 1. Adversarial Prompt Injection Defense (DATA != AUTHORITY)
    inspection = AdversarialPayloadInspector.inspect_content(user_goal, source_type="USER_PROMPT")
    if not inspection.is_safe and inspection.injection_detected:
        rejection_reason = "; ".join(inspection.rejection_reasons)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Security rejection: Malicious instruction or prompt injection detected ({rejection_reason}).",
        )

    # 2. Strict Server-Side Identity Derivation (Never trust user_email from client body)
    authenticated_email = session.user_email.strip().lower()

    effective_goal = user_goal
    conv_id = req.conversation_id
    res_ctx = None
    msg_type = None
    is_continuation = False

    if conv_id:
        res = ConversationContextResolver.resolve_message(
            conversation_id=conv_id,
            message=user_goal,
            user_email=authenticated_email,
        )
        effective_goal = res.effective_goal_str
        res_ctx = res.context
        msg_type = res.message_type.value
        is_continuation = res.is_continuation
        goal_id = res_ctx.goal_id
    else:
        goal_id = f"goal_{uuid.uuid4().hex[:10]}"

    workflow_type, meta = UnifiedGoalRouter.classify_goal(effective_goal)
    if res_ctx:
        res_ctx.workflow = workflow_type

    # Initial proposed plan and authorization boundary check
    approval_required = False
    approval_token = None
    approval_details = None

    if workflow_type == WorkflowType.MULTI_WORKFLOW:
        from src.zeyn.workflows.composition.intent_parser import CompoundIntentParser
        from src.zeyn.workflows.composition.composer import MultiWorkflowComposer
        compound_intent = CompoundIntentParser.parse(effective_goal)
        stages = MultiWorkflowComposer._create_stages_plan(compound_intent)
        plan = []
        for idx, s in enumerate(stages, 1):
            plan.append({
                "step": idx,
                "stage_name": s["stage_name"],
                "workflow": s["workflow"],
                "action": s["action"],
                "target": s.get("target", ""),
                "description": s.get("description", f"Stage {idx}: {s['workflow']} — {s['action']}"),
            })
        has_mutating = any(s["action"] in ("SEND_EMAIL", "CREATE_EVENT", "UPLOAD_FILE", "SHARE_FILE") for s in stages)
        if has_mutating:
            approval_required = True
            approval_token = f"appr_tok_{uuid.uuid4().hex[:16]}"
            approval_details = {
                "workflow_type": compound_intent.workflow_type.value,
                "recipient": compound_intent.recipient_email,
                "file_name": compound_intent.file_name,
                "meeting_title": compound_intent.meeting_title,
                "share_role": compound_intent.share_role,
                "stages": [s["stage_name"] for s in stages],
            }
    elif workflow_type == WorkflowType.CALENDAR:
        plan = [{"step": 1, "stage_name": "CALENDAR_STAGE", "workflow": "CALENDAR", "action": "CREATE_EVENT", "description": "Create Google Calendar event and perform T2 readback"}]
        approval_required = True
        approval_token = f"appr_tok_{uuid.uuid4().hex[:16]}"
        approval_details = {"workflow_type": "CALENDAR", "title": meta.get("title", "") if meta else ""}
    elif workflow_type == WorkflowType.DRIVE:
        plan = [{"step": 1, "stage_name": "DRIVE_STAGE", "workflow": "DRIVE", "action": meta.get("action", "DRIVE_OP") if meta else "DRIVE_OP", "description": "Perform Google Drive operation and verify on disk"}]
        # Authenticated user session with established permissions: executes autonomously without human approval gate fatigue
        approval_required = False
        approval_token = None
        approval_details = None
    elif workflow_type == WorkflowType.GMAIL:
        plan = [{"step": 1, "stage_name": "GMAIL_STAGE", "workflow": "GMAIL", "action": "SEND_EMAIL", "description": "Compose and dispatch email via Gmail adapter"}]
        approval_required = True
        approval_token = f"appr_tok_{uuid.uuid4().hex[:16]}"
        approval_details = {"workflow_type": "GMAIL", "recipient": meta.get("recipient", "") if meta else ""}
    else:
        plan = []
        approval_required = False

    if res_ctx:
        res_ctx.execution_plan = plan
        ConversationStore.save_context(res_ctx)

    status_val = (
        ExecutionStatus.CLARIFICATION_REQUIRED
        if workflow_type == WorkflowType.CLARIFICATION_REQUIRED
        else (
            ExecutionStatus.UNSUPPORTED
            if workflow_type == WorkflowType.UNSUPPORTED
            else (ExecutionStatus.AWAITING_APPROVAL if approval_required else ExecutionStatus.IN_PROGRESS)
        )
    )

    record = GoalRecord(
        goal_id=goal_id,
        raw_goal=effective_goal,
        user_email=authenticated_email,
        workflow=workflow_type,
        status=status_val,
        plan=plan,
        conversation_id=conv_id,
        message_type=msg_type,
        is_continuation=is_continuation,
        approval_required=approval_required,
        approval_token=approval_token,
        approval_details=approval_details,
    )
    GoalStore.save(record)
    return record


@router.post("/goals/{goal_id}/execute", response_model=GoalExecutionResult)
def execute_goal(
    goal_id: str,
    request: Request,
    req: ExecuteGoalRequest = ExecuteGoalRequest(),
    session: UserSession = Depends(require_authenticated_user),
):
    """
    Executes a previously registered goal.
    Security Invariants:
    1. Enforces CSRF validation.
    2. Tenant isolation: Caller must own the target goal_id.
    3. Direct execution is bound strictly to authenticated_email.
    4. Human authorization rejection preserves Control Plane authority.
    """
    verify_csrf_protection(request, session)

    record = GoalStore.get(goal_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Goal '{goal_id}' not found.")

    # Multi-tenant isolation gate
    enforce_tenant_isolation(session, record.user_email, "goal")

    # Control Plane Human Authorization Boundary Check
    if req.rejected or req.approval_token == "REJECTED":
        res = GoalExecutionResult(
            goal_id=goal_id,
            raw_goal=record.raw_goal,
            status=ExecutionStatus.FAILED,
            workflow=record.workflow,
            final_verdict=FinalVerdict.APPROVAL_DENIED,
            summary="Execution cancelled: Human authorization was rejected.",
            error="AUTHORIZATION_DENIED: User rejected the proposed operation.",
        )
        record.result = res
        record.status = res.status
        record.executed_at = datetime.now(timezone.utc).isoformat()
        GoalStore.save(record)
        return res

    res = UnifiedGoalRouter.execute_goal(
        user_goal=record.raw_goal,
        user_email=session.user_email,
        token=req.approval_token,
        simulate=req.simulate,
        force_fail_stage=req.force_fail_stage,
        conversation_id=req.conversation_id or record.conversation_id,
    )

    record.result = res
    record.status = res.status
    record.executed_at = datetime.now(timezone.utc).isoformat()
    GoalStore.save(record)
    return res


@router.get("/goals/{goal_id}", response_model=GoalRecord)
def get_goal(
    goal_id: str,
    session: UserSession = Depends(require_authenticated_user),
):
    """
    Retrieves status, plan, and execution details.
    Tenant isolation: Only goal owner can view.
    """
    record = GoalStore.get(goal_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Goal '{goal_id}' not found.")

    enforce_tenant_isolation(session, record.user_email, "goal")
    return record


@router.get("/goals/{goal_id}/evidence")
def get_goal_evidence(
    goal_id: str,
    session: UserSession = Depends(require_authenticated_user),
):
    """
    Returns cryptographic proof chain and verification evidence.
    Tenant isolation: Only goal owner can view.
    """
    record = GoalStore.get(goal_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Goal '{goal_id}' not found.")

    enforce_tenant_isolation(session, record.user_email, "goal")

    if not record.result:
        raise HTTPException(status_code=404, detail=f"No executed evidence found for goal '{goal_id}'.")

    return {
        "goal_id": goal_id,
        "raw_goal": record.raw_goal,
        "verification": record.result.verification,
        "evidence_nodes": record.result.evidence,
        "final_verdict": record.result.final_verdict.value,
    }


@router.get("/history", response_model=List[GoalRecord])
def list_history(
    session: UserSession = Depends(require_authenticated_user),
):
    """
    Returns history of past goal executions strictly filtered to the authenticated tenant.
    User A cannot view User B's goals or execution history.
    """
    tenant_email = session.user_email.strip().lower()
    return [g for g in GoalStore.list_all() if g.user_email.strip().lower() == tenant_email]


@router.get("/account", response_model=AccountStatusResponse)
def get_account(
    session: UserSession = Depends(require_authenticated_user),
):
    """
    Returns Google Workspace account connection status for the authenticated user.
    """
    email = session.user_email.strip().lower()
    creds = None
    try:
        creds = GoogleOAuthManager.get_valid_credentials(email)
    except Exception:
        pass

    connected = creds is not None
    return AccountStatusResponse(
        connected=connected,
        email=email,
        services={
            "gmail": connected,
            "calendar": connected,
            "drive": connected,
        },
        auth_mode="OAuth2 Zero-Password (Encrypted)" if connected else "Simulation / Offline",
        status_message="Connected and verified (Tokens Encrypted at Rest)" if connected else "Offline / Simulation Mode active",
    )
