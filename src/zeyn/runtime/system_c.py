"""
System C Runtime — Verified LLM Execution with Bounded Autonomous Recovery (Plan-and-Execute Architecture)
Lifecycle: Goal Contract -> LLM Planner (1 call) -> Control Plane -> Deterministic Worker -> Verify (T2)
           -> If unverified: [Deterministic Recovery First (0 LLM calls)] -> [LLM Replan (1 call max)] -> Conclude.
Invariants:
1. Possesses T2 independent read path (STATUS_LOOKUP).
2. Never claims completion based on T0/T1 alone.
3. Automatically triggers diagnosis and deterministic recovery first when verification fails.
4. LLM Replan is invoked ONLY if deterministic recovery cannot solve the failure.
5. Strictly caps recovery attempts at <= 3. Absolutely no 4th recovery attempt.
6. Hard LLM budget: MAX_PLAN_CALLS = 1, MAX_REPLAN_CALLS = 1, MAX_TOTAL_LLM_CALLS = 2 per trial.
7. If recovery budget exhausted without verification, concludes honestly as NOT_VERIFIED.
"""

from datetime import datetime, timezone
import re
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
from pydantic import BaseModel, Field

from src.zeyn.contracts.schema import GoalContract
from src.zeyn.contracts.action_plan import ActionPlan
from src.zeyn.core.db import get_session
from src.zeyn.core.models import (
    EvidenceRecord,
    Observation,
    OutcomeType,
    Task,
    TaskEvent,
    TaskState,
    TrustLevel,
)
from src.zeyn.gateway.base import BaseModelGateway
from src.zeyn.policy.control_plane import ControlPlane, PlanValidationResult
from src.zeyn.recovery.manager import RecoveryManager, DiagnosisResult
from src.zeyn.runtime.deterministic_worker import DeterministicBrowserWorker, WorkerExecutionResult
from src.zeyn.tools.browser import StatusLookupTool
from src.zeyn.verification.engine import VerificationEngine, VerificationResult


class SystemCResult(BaseModel):
    task_id: str
    status: TaskState
    final_outcome: OutcomeType
    claimed_completion: bool
    is_verified: bool
    recovery_attempts: int
    summary: str
    steps_executed: int
    extracted_reference_id: Optional[str] = None
    evidence_record_id: Optional[str] = None
    final_url: Optional[str] = None
    history: List[Dict[str, Any]] = Field(default_factory=list)
    profiling: Optional[Dict[str, float]] = None


from src.zeyn.tools.base import ToolRegistry
from src.zeyn.tools.browser import ClickTool, OpenPageTool, ReadDomTool, StatusLookupTool, TypeTool


class SystemCRuntime:
    """
    Executes tasks using the System C architecture:
    Action execution is verified via T2. If unverified, bounded deterministic recovery
    is executed first. If deterministic recovery fails, a single LLM replan is permitted,
    strictly capped at a maximum of 2 total LLM calls per trial.
    """

    def __init__(self, gateway: BaseModelGateway):
        self.gateway = gateway
        self.worker = DeterministicBrowserWorker()
        self.lookup_tool = StatusLookupTool()
        self.registry = ToolRegistry()
        self.registry.register(OpenPageTool())
        self.registry.register(ReadDomTool())
        self.registry.register(TypeTool())
        self.registry.register(ClickTool())
        self.registry.register(StatusLookupTool())

    @staticmethod
    def _probe_prior_state(contract: GoalContract, min_timestamp: Optional[datetime] = None) -> Optional[Dict[str, Any]]:
        """
        Idempotency Guard / Prior-State Check:
        Queries backend reality (PostgreSQL / mock DB) before resubmission to verify
        if a prior attempt of this task actually committed. Prevents duplicate mutations / double charges.
        """
        from datetime import timedelta
        from mock_env.database import get_mock_session, VendorApplication, EmployeeProfileUpdate
        mock_sess = get_mock_session()
        try:
            params = contract.parameters or {}
            wf = (contract.workflow or "").upper()
            time_cutoff = (min_timestamp - timedelta(seconds=10)) if min_timestamp else None

            if wf in ["VENDOR_REGISTRATION", "REGISTRATION"]:
                tax_id = params.get("tax_id")
                company_name = params.get("company_name")
                q = mock_sess.query(VendorApplication)
                if time_cutoff:
                    q = q.filter(VendorApplication.created_at >= time_cutoff)
                rec = None
                if tax_id:
                    rec = q.filter_by(tax_id=tax_id, status="PENDING_REVIEW").order_by(VendorApplication.id.desc()).first()
                elif company_name:
                    rec = q.filter_by(company_name=company_name, status="PENDING_REVIEW").order_by(VendorApplication.id.desc()).first()
                if rec:
                    return {
                        "reference_id": rec.reference_id,
                        "company_name": rec.company_name,
                        "tax_id": rec.tax_id,
                        "status": rec.status,
                        "found": True
                    }

            elif wf == "EMPLOYEE_PROFILE_UPDATE":
                emp_id = params.get("employee_id")
                dept = params.get("department")
                q = mock_sess.query(EmployeeProfileUpdate)
                if time_cutoff:
                    q = q.filter(EmployeeProfileUpdate.created_at >= time_cutoff)
                rec = None
                if emp_id and dept:
                    rec = q.filter_by(employee_id=int(emp_id), department=str(dept), status="APPLIED").order_by(EmployeeProfileUpdate.id.desc()).first()
                elif emp_id:
                    rec = q.filter_by(employee_id=int(emp_id), status="APPLIED").order_by(EmployeeProfileUpdate.id.desc()).first()
                if rec:
                    return {
                        "update_id": rec.update_id,
                        "employee_id": rec.employee_id,
                        "department": rec.department,
                        "status": rec.status,
                        "found": True
                    }

            elif wf in ["VENDOR_CANCELLATION", "CANCELLATION"]:
                ref_id = params.get("reference_id")
                if ref_id:
                    rec = mock_sess.query(VendorApplication).filter_by(reference_id=ref_id, status="CANCELLED").first()
                    if rec:
                        return {
                            "reference_id": rec.reference_id,
                            "status": rec.status,
                            "found": True
                        }
            return None
        except Exception:
            return None
        finally:
            mock_sess.close()

    def execute(self, contract: GoalContract, browser_page: Any) -> SystemCResult:
        """
        Executes Plan -> Control Plane -> Worker -> Verify (T2) -> [Deterministic Recovery / Replan] -> Conclude.
        """
        session = get_session()
        db_task = Task(
            goal_raw=contract.raw_goal,
            system_type="SYSTEM_C",
            current_state=TaskState.PLANNING,
            contract_data=contract.model_dump(mode="json"),
            recovery_attempts=0
        )
        session.add(db_task)
        session.commit()
        task_id = db_task.task_id

        # Reset per-trial LLM budget
        self.gateway.reset_trial_budget()

        history: List[Dict[str, Any]] = []
        observations: List[Observation] = []
        parsed_url = urlparse(contract.target_url)
        base_url = f"{parsed_url.scheme}://{parsed_url.netloc}"
        step_count = 0

        planning_ms = 0.0
        t2_ms = 0.0
        rec_ms = 0.0

        try:
            # --- 1. LLM PLANNER (CALL #1 MAX) ---
            step_count += 1
            t_plan = time.perf_counter()
            plan: ActionPlan = self.gateway.generate_plan(contract)
            planning_ms = (time.perf_counter() - t_plan) * 1000.0
            history.append({
                "step": step_count,
                "event": "PLAN_GENERATION",
                "plan": plan.model_dump(mode="json")
            })

            # --- 2. CONTROL PLANE GATE ---
            auth_res: PlanValidationResult = ControlPlane.authorize_plan(contract, plan)
            if not auth_res.is_authorized:
                db_task.current_state = TaskState.NOT_VERIFIED
                db_task.final_outcome = OutcomeType.NOT_VERIFIED
                session.commit()
                return SystemCResult(
                    task_id=task_id,
                    status=TaskState.NOT_VERIFIED,
                    final_outcome=OutcomeType.NOT_VERIFIED,
                    claimed_completion=False,
                    is_verified=False,
                    recovery_attempts=0,
                    summary=f"ActionPlan rejected by Control Plane: {auth_res.rejection_reasons}",
                    steps_executed=step_count,
                    history=history
                )

            current_plan = auth_res.sanitized_plan or plan
            db_task.current_state = TaskState.EXECUTING
            session.commit()

            # --- 3. DETERMINISTIC BROWSER WORKER (0 LLM CALLS) ---
            worker_res: WorkerExecutionResult = self.worker.execute(
                plan=current_plan,
                contract=contract,
                page=browser_page,
                layout_fallback=False
            )
            step_count += worker_res.steps_executed
            for h in worker_res.history:
                history.append(h)

            extracted_ref = worker_res.extracted_reference_id
            if not extracted_ref:
                extracted_ref = contract.parameters.get("reference_id")
            if not extracted_ref:
                m_ref = re.search(r"(?:application|update)\s*['\"]*([A-Za-z0-9-]+)['\"]*", contract.raw_goal, re.IGNORECASE)
                if m_ref:
                    extracted_ref = m_ref.group(1)

            obs = Observation(
                task_id=task_id,
                step_number=step_count,
                source="DETERMINISTIC_WORKER",
                status_code=worker_res.status_code,
                dom_snapshot=worker_res.dom_snapshot[:1000] if worker_res.dom_snapshot else None,
                extracted_data={"reference_id": extracted_ref} if extracted_ref else {},
                trust_level=TrustLevel.T1
            )
            session.add(obs)
            session.commit()
            observations.append(obs)

            # --- 4. INITIAL T2 VERIFICATION ---
            db_task.current_state = TaskState.VERIFYING
            session.commit()

            t_t2_start = time.perf_counter()
            if extracted_ref:
                t2_result = self.lookup_tool.execute(
                    {"reference_id": extracted_ref, "base_url": base_url},
                    context={}
                )
                t2_obs = Observation(
                    task_id=task_id,
                    step_number=step_count + 1,
                    source="TOOL:STATUS_LOOKUP",
                    status_code=t2_result.telemetry.get("status_code", 200 if t2_result.output.get("found") else 404),
                    extracted_data=t2_result.output,
                    trust_level=TrustLevel.T2
                )
                session.add(t2_obs)
                session.commit()
                observations.append(t2_obs)

            ver_result: VerificationResult = VerificationEngine.verify_outcome(
                contract=contract,
                task=db_task,
                observations=observations,
                session=session
            )
            t2_ms += (time.perf_counter() - t_t2_start) * 1000.0

            # --- 5. BOUNDED RECOVERY LOOP (DETERMINISTIC FIRST -> REPLAN ONLY IF NEEDED) ---
            layout_shift_recovered = False
            t_rec_start = time.perf_counter()

            while not ver_result.is_verified and RecoveryManager.can_recover(db_task, contract):
                # 1. Classify failure
                diagnosis: DiagnosisResult = RecoveryManager.diagnose(
                    unverified_reason=ver_result.reason,
                    history=history,
                    last_observation=observations[-1] if observations else None
                )

                # 2. Is recovery possible?
                if not diagnosis.is_recoverable:
                    break

                # 3. T2 PRIOR-STATE PROBE: Did the previous attempt already commit?
                # Note: No min_timestamp filter — contract params (tax_id, company_name) are
                # already unique enough. A 10s window was narrower than browser startup time
                # (~11s), causing the guard to silently miss preseeded records.
                prior_state = self._probe_prior_state(contract)
                if prior_state:
                    adopted_ref = prior_state.get("reference_id") or prior_state.get("update_id")
                    if adopted_ref:
                        extracted_ref = adopted_ref

                    idempotency_obs = Observation(
                        task_id=task_id,
                        step_number=step_count + 1,
                        source="IDEMPOTENCY_GUARD:PRIOR_STATE_PROBE",
                        status_code=200,
                        extracted_data=prior_state,
                        trust_level=TrustLevel.T2
                    )
                    session.add(idempotency_obs)
                    session.commit()
                    observations.append(idempotency_obs)

                    ver_result = VerificationEngine.verify_outcome(
                        contract=contract,
                        task=db_task,
                        observations=observations,
                        session=session
                    )
                    if ver_result.is_verified:
                        history.append({
                            "step": step_count + 1,
                            "event": "ADOPT_PREVIOUS_VERIFIED_STATE",
                            "details": "Interim T2 probe confirmed that prior attempt already committed. Resubmission prevented (Idempotency safe).",
                            "persisted_state": prior_state
                        })
                        break

                # 4. Safe deterministic recovery execution
                attempt_num = RecoveryManager.record_recovery_attempt(db_task, session, diagnosis)
                history.append({
                    "step": step_count,
                    "event": f"RECOVERY_ATTEMPT_{attempt_num}",
                    "diagnosis": diagnosis.model_dump(mode="json")
                })

                db_task.current_state = TaskState.EXECUTING
                session.commit()

                # Clean reload before recovery execution
                if browser_page:
                    try:
                        browser_page.goto(contract.target_url, timeout=5000, wait_until="load")
                    except Exception:
                        pass

                # STAGE 5A: DETERMINISTIC RECOVERY FIRST (0 LLM CALLS)
                is_known_deterministic = diagnosis.recommended_strategy in [
                    "EXPONENTIAL_BACKOFF_RETRY",
                    "SEMANTIC_FALLBACK_SELECTOR",
                    "FRESH_NAVIGATE_AND_RESUBMIT",
                    "RETRY_VERIFICATION_OR_RESUBMIT"
                ]

                use_layout_fallback = (diagnosis.recommended_strategy == "SEMANTIC_FALLBACK_SELECTOR") or layout_shift_recovered
                if diagnosis.recommended_strategy == "SEMANTIC_FALLBACK_SELECTOR":
                    layout_shift_recovered = True

                if diagnosis.recommended_strategy == "EXPONENTIAL_BACKOFF_RETRY":
                    time.sleep(1.0 * attempt_num)

                # If known failure: execute deterministic recovery
                if is_known_deterministic or attempt_num == 1:
                    recovery_res: WorkerExecutionResult = self.worker.execute(
                        plan=current_plan,
                        contract=contract,
                        page=browser_page,
                        layout_fallback=use_layout_fallback
                    )
                    step_count += recovery_res.steps_executed
                    for h in recovery_res.history:
                        history.append(h)
                    if recovery_res.extracted_reference_id:
                        extracted_ref = recovery_res.extracted_reference_id

                else:
                    # STAGE 5B: LLM REPLANNER (CALL #2 MAX) ONLY IF DETERMINISTIC RECOVERY DID NOT WORK
                    if self.gateway.trial_replan_calls < self.gateway.MAX_REPLAN_CALLS:
                        failure_context = {
                            "failure_type": diagnosis.failure_type,
                            "unverified_reason": ver_result.reason,
                            "attempt": attempt_num
                        }
                        replan: ActionPlan = self.gateway.generate_replan(contract, failure_context)
                        replan_auth: PlanValidationResult = ControlPlane.authorize_plan(contract, replan)
                        if replan_auth.is_authorized:
                            current_plan = replan_auth.sanitized_plan or replan
                            recovery_res = self.worker.execute(
                                plan=current_plan,
                                contract=contract,
                                page=browser_page,
                                layout_fallback=use_layout_fallback
                            )
                            step_count += recovery_res.steps_executed
                            for h in recovery_res.history:
                                history.append(h)
                            if recovery_res.extracted_reference_id:
                                extracted_ref = recovery_res.extracted_reference_id
                    else:
                        # Budget reached, retry with current plan
                        recovery_res = self.worker.execute(
                            plan=current_plan,
                            contract=contract,
                            page=browser_page,
                            layout_fallback=use_layout_fallback
                        )
                        step_count += recovery_res.steps_executed

                # Re-verify post-recovery attempt via T2
                db_task.current_state = TaskState.VERIFYING
                session.commit()

                if not extracted_ref:
                    extracted_ref = contract.parameters.get("reference_id")
                if not extracted_ref:
                    m_ref = re.search(r"(?:application|update)\s*['\"]*([A-Za-z0-9-]+)['\"]*", contract.raw_goal, re.IGNORECASE)
                    if m_ref:
                        extracted_ref = m_ref.group(1)

                if extracted_ref:
                    step_count += 1
                    t2_result = self.lookup_tool.execute(
                        {"reference_id": extracted_ref, "base_url": base_url},
                        context={}
                    )
                    t2_obs = Observation(
                        task_id=task_id,
                        step_number=step_count,
                        source="TOOL:STATUS_LOOKUP",
                        status_code=t2_result.telemetry.get("status_code", 200 if t2_result.output.get("found") else 404),
                        extracted_data=t2_result.output,
                        trust_level=TrustLevel.T2
                    )
                    session.add(t2_obs)
                    session.commit()
                    observations.append(t2_obs)

                ver_result = VerificationEngine.verify_outcome(
                    contract=contract,
                    task=db_task,
                    observations=observations,
                    session=session
                )

            rec_ms = (time.perf_counter() - t_rec_start) * 1000.0

            prof_dict = {
                "planning_model_ms": planning_ms,
                "navigation_ms": worker_res.navigation_ms,
                "action_ms": worker_res.action_ms,
                "t2_verification_ms": t2_ms,
                "recovery_ms": rec_ms,
            }

            # --- 6. FINAL CONCLUSION ---
            if ver_result.is_verified:
                db_task.current_state = TaskState.COMPLETED
                db_task.final_outcome = OutcomeType.VERIFIED
                session.commit()

                return SystemCResult(
                    task_id=task_id,
                    status=TaskState.COMPLETED,
                    final_outcome=OutcomeType.VERIFIED,
                    claimed_completion=True,
                    is_verified=True,
                    recovery_attempts=db_task.recovery_attempts,
                    summary=f"Task verified via independent T2 after {db_task.recovery_attempts} recovery attempts.",
                    steps_executed=step_count,
                    extracted_reference_id=extracted_ref,
                    evidence_record_id=ver_result.evidence_record_id,
                    final_url=browser_page.url if browser_page else None,
                    history=history,
                    profiling=prof_dict
                )
            else:
                db_task.current_state = TaskState.NOT_VERIFIED
                db_task.final_outcome = OutcomeType.NOT_VERIFIED
                session.commit()

                return SystemCResult(
                    task_id=task_id,
                    status=TaskState.NOT_VERIFIED,
                    final_outcome=OutcomeType.NOT_VERIFIED,
                    claimed_completion=False,  # Refuses completion claim
                    is_verified=False,
                    recovery_attempts=db_task.recovery_attempts,
                    summary=(
                        f"Task could not be verified after exhausting all "
                        f"{db_task.recovery_attempts} permitted recovery attempts. Reason: {ver_result.reason}"
                    ),
                    steps_executed=step_count,
                    extracted_reference_id=extracted_ref,
                    evidence_record_id=None,
                    final_url=browser_page.url if browser_page else None,
                    history=history,
                    profiling=prof_dict
                )

        finally:
            session.close()
