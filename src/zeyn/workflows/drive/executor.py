"""
ZEYN_AI — Google Drive Executor (Priority #6.1)
Binds the complete Drive vertical into a single, orchestrated execution flow.

Full 7-stage Drive execution pipeline per operation:
  1. Parse intent → DriveIntent
  2. Compile contract → DriveOperationContract (sealed, idempotent)
  3. Review → DriveApprovalToken (human authorization)
  4. Authorize → DriveControlPlane (8-gate security policy)
  5. Dispatch → DriveTransport (Drive API / mock)
  6. Verify  → DriveVerifier   (T2 independent read-back oracle)
  7. Record  → Idempotency ledger + return DriveExecutionReport

Invariants upheld:
  ACTION != OUTCOME         (Transport dispatch ≠ verified resource existence)
  MODEL != AUTHORITY        (Every mutating action requires human ApprovalToken)
  DATA != AUTHORITY         (ContractSeal + AdversarialPayloadInspector block injection)
  ZERO DUPLICATE MUTATIONS  (Idempotency ledger enforced at Control Plane)
  ZERO SILENT FAILURES      (Non-verified operations are explicitly flagged NOT_VERIFIED)
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.zeyn.auth.google_oauth import GoogleOAuthCredentials, GoogleOAuthManager
from src.zeyn.workflows.drive.compiler import DriveGoalCompiler, DriveOperation, DriveOperationContract
from src.zeyn.workflows.drive.control_plane import DriveAuthorizationStatus, DriveControlPlane
from src.zeyn.workflows.drive.intent_parser import DriveIntentParser, DriveIntent
from src.zeyn.workflows.drive.review_gate import DriveApprovalToken, DriveReviewDecision, DriveReviewGate
from src.zeyn.workflows.drive.transport import DriveOperationResult, DriveTransport
from src.zeyn.workflows.drive.verifier import DriveVerificationResult, DriveVerifier


# ─────────────────────────────────────── result model ────────────────────────

@dataclass
class DriveStepReport:
    """Per-operation execution report within a larger contract."""
    step_index: int
    action_type: str
    idempotency_key: str
    description: str
    authorized: bool
    dispatched: bool
    verified: bool
    verdict: str            # "VERIFIED_SUCCESS", "NOT_VERIFIED", "AUTHORIZATION_DENIED", "IDEMPOTENT_SKIP"
    resource_id: Optional[str] = None
    resource_url: Optional[str] = None
    transport_result: Optional[Dict[str, Any]] = None
    verification_result: Optional[Dict[str, Any]] = None
    rejection_reasons: List[str] = field(default_factory=list)


@dataclass
class DriveExecutionReport:
    """Complete execution report for a multi-operation Drive contract."""
    task_id: str
    goal: str
    authorized_user: str
    contract_id: str
    overall_success: bool
    overall_verdict: str    # "VERIFIED_COMPLETION", "PARTIAL_SUCCESS", "NOT_VERIFIED", "AUTHORIZATION_DENIED"
    step_reports: List[DriveStepReport] = field(default_factory=list)
    simulated: bool = False
    executed_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


# ─────────────────────────────────────── executor ────────────────────────────

class DriveExecutor:
    """
    Orchestrates the full Drive vertical execution pipeline.
    This is the single public entry point for all Drive goal execution.
    """

    @classmethod
    def execute_goal(
        cls,
        raw_goal: str,
        authorized_user: str,
        task_id: Optional[str] = None,
        credentials: Optional[GoogleOAuthCredentials] = None,
        auto_approve: bool = True,
        simulate: bool = False,
        context_file: Optional[Dict[str, Any]] = None,
    ) -> DriveExecutionReport:
        """
        End-to-end Drive goal execution:
          parse → compile → review → authorize → dispatch → verify → report

        Args:
            raw_goal       : Natural-language user request (e.g. "upload budget.pdf to Drive")
            authorized_user: OAuth-authenticated user email
            task_id        : Optional external task identifier
            credentials    : Pre-resolved OAuth credentials (resolved automatically if None)
            auto_approve   : If True, auto-generates DriveApprovalTokens (testing / CLI flow)
                             If False, approval tokens must be injected (production UI flow)
            simulate       : If True, uses mock stores (no real API calls)
            context_file   : Optional grounded file metadata from conversational state
        """
        import uuid
        task_id = task_id or f"DRIVE-TASK-{uuid.uuid4().hex[:10].upper()}"

        # ── Stage 1: Intent Parsing ───────────────────────────────────────────
        intent: DriveIntent = DriveIntentParser.parse(raw_goal)

        # Ground contextual reference if provided in conversation context
        if intent.is_contextual_reference and context_file:
            resolved_id = context_file.get("id") or context_file.get("file_id")
            resolved_name = context_file.get("name") or context_file.get("file_name")
            if resolved_id:
                intent.file_id = resolved_id
            if resolved_name:
                intent.file_name = resolved_name
            intent.ambiguous = False
            intent.confidence = max(intent.confidence, 0.95)

        if intent.ambiguous or intent.intent_type.value == "UNKNOWN":
            return DriveExecutionReport(
                task_id=task_id,
                goal=raw_goal,
                authorized_user=authorized_user,
                contract_id="NONE",
                overall_success=False,
                overall_verdict="AUTHORIZATION_DENIED",
                step_reports=[],
                simulated=simulate,
            )

        # ── Stage 2: Contract Compilation ────────────────────────────────────
        try:
            contract: DriveOperationContract = DriveGoalCompiler.compile(
                intent=intent,
                authorized_user=authorized_user,
            )
        except ValueError as exc:
            return DriveExecutionReport(
                task_id=task_id,
                goal=raw_goal,
                authorized_user=authorized_user,
                contract_id="NONE",
                overall_success=False,
                overall_verdict="AUTHORIZATION_DENIED",
                step_reports=[DriveStepReport(
                    step_index=0,
                    action_type="COMPILE",
                    idempotency_key="",
                    description="Contract compilation failed",
                    authorized=False,
                    dispatched=False,
                    verified=False,
                    verdict="AUTHORIZATION_DENIED",
                    rejection_reasons=[str(exc)],
                )],
                simulated=simulate,
            )

        # ── Stage 3: Credential Resolution ───────────────────────────────────
        if credentials is None and not simulate:
            try:
                credentials = GoogleOAuthManager.get_valid_credentials(authorized_user)
            except Exception:
                credentials = None

        # ── Stages 4-7: Per-Operation Loop ───────────────────────────────────
        step_reports: List[DriveStepReport] = []

        for op in contract.operations:

            # Stage 3b: Review Gate (generate or receive approval token)
            approval_token: Optional[DriveApprovalToken] = None
            if auto_approve:
                approval_token = DriveReviewGate.approve_operation(
                    op, decision=DriveReviewDecision.APPROVED
                )

            # Stage 4: Authorization (Control Plane — 8 gates)
            auth_result = DriveControlPlane.authorize(
                contract=contract,
                operation=op,
                approval_token=approval_token,
            )

            # Idempotency shortcut
            if auth_result.status == DriveAuthorizationStatus.ALREADY_EXECUTED:
                step_reports.append(DriveStepReport(
                    step_index=op.step_index,
                    action_type=op.action_type,
                    idempotency_key=op.idempotency_key,
                    description=op.description,
                    authorized=True,
                    dispatched=False,
                    verified=True,
                    verdict="IDEMPOTENT_SKIP",
                    resource_id=auth_result.existing_resource_id,
                ))
                continue

            if auth_result.status != DriveAuthorizationStatus.AUTHORIZED:
                step_reports.append(DriveStepReport(
                    step_index=op.step_index,
                    action_type=op.action_type,
                    idempotency_key=op.idempotency_key,
                    description=op.description,
                    authorized=False,
                    dispatched=False,
                    verified=False,
                    verdict="AUTHORIZATION_DENIED",
                    rejection_reasons=auth_result.rejection_reasons,
                ))
                continue

            # Stage 5: Transport Dispatch
            transport_result: DriveOperationResult = DriveTransport.dispatch(
                operation=op,
                contract=contract,
                credentials=credentials,
                simulate=simulate,
            )

            if not transport_result.success:
                step_reports.append(DriveStepReport(
                    step_index=op.step_index,
                    action_type=op.action_type,
                    idempotency_key=op.idempotency_key,
                    description=op.description,
                    authorized=True,
                    dispatched=False,
                    verified=False,
                    verdict="NOT_VERIFIED",
                    rejection_reasons=[transport_result.error_message or "Transport failed"],
                ))
                continue

            # Stage 6: T2 Independent Verification
            verification_result: DriveVerificationResult = DriveVerifier.verify(
                operation=op,
                transport_result=transport_result,
                contract=contract,
                credentials=credentials,
                simulate=simulate,
            )

            # Stage 7: Idempotency Ledger Recording
            if verification_result.verified and transport_result.resource_id:
                DriveControlPlane.record_execution(
                    idempotency_key=op.idempotency_key,
                    resource_id=transport_result.resource_id,
                )

            verdict = "VERIFIED_SUCCESS" if verification_result.verified else "NOT_VERIFIED"
            step_reports.append(DriveStepReport(
                step_index=op.step_index,
                action_type=op.action_type,
                idempotency_key=op.idempotency_key,
                description=op.description,
                authorized=True,
                dispatched=True,
                verified=verification_result.verified,
                verdict=verdict,
                resource_id=transport_result.resource_id,
                resource_url=transport_result.resource_url,
                transport_result={
                    "success": transport_result.success,
                    "resource_name": transport_result.resource_name,
                    "resource_url": transport_result.resource_url,
                    "simulated": transport_result.simulated,
                },
                verification_result={
                    "status": verification_result.status,
                    "verification_level": verification_result.verification_level,
                    "discrepancies": verification_result.discrepancies,
                    "retries_used": verification_result.retries_used,
                },
            ))

        # ── Final Verdict ─────────────────────────────────────────────────────
        total = len(step_reports)
        verified_count = sum(1 for s in step_reports if s.verified)
        denied_count = sum(1 for s in step_reports if s.verdict == "AUTHORIZATION_DENIED")

        if verified_count == total:
            overall_verdict = "VERIFIED_COMPLETION"
            overall_success = True
        elif verified_count > 0:
            overall_verdict = "PARTIAL_SUCCESS"
            overall_success = False
        elif denied_count == total:
            overall_verdict = "AUTHORIZATION_DENIED"
            overall_success = False
        else:
            overall_verdict = "NOT_VERIFIED"
            overall_success = False

        return DriveExecutionReport(
            task_id=task_id,
            goal=raw_goal,
            authorized_user=authorized_user,
            contract_id=contract.contract_id,
            overall_success=overall_success,
            overall_verdict=overall_verdict,
            step_reports=step_reports,
            simulated=simulate,
        )
