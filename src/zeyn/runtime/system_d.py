"""
System D Runtime — Learning-Assisted Bounded Recovery (Plan-and-Execute Architecture)
Isolated research extension implementing V0.4 Specification.

Core Principles:
1. LEARNED EXPERIENCE IS NEVER PROOF OF CURRENT SUCCESS.
2. Experience Memory only recommends recovery strategies; Control Plane authorizes, Reality Plane verifies.
3. Completely isolated from Systems A, B, and C.
"""

from datetime import datetime, timezone
import json
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.zeyn.contracts.action_plan import ActionPlan
from src.zeyn.contracts.schema import GoalContract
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
from src.zeyn.learning.memory import ExperienceMemoryStore
from src.zeyn.learning.policy import LearningRecoveryPolicy, StrategyRecommendation
from src.zeyn.policy.control_plane import ControlPlane, PlanValidationResult
from src.zeyn.recovery.manager import DiagnosisResult, RecoveryManager
from src.zeyn.runtime.deterministic_worker import DeterministicBrowserWorker, WorkerExecutionResult
from src.zeyn.tools.base import ToolRegistry
from src.zeyn.tools.browser import ClickTool, OpenPageTool, ReadDomTool, StatusLookupTool, TypeTool
from src.zeyn.verification.engine import VerificationEngine, VerificationResult


class SystemDResult(BaseModel):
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
    adaptive_recommendations: List[Dict[str, Any]] = Field(default_factory=list)
    history: List[Dict[str, Any]] = Field(default_factory=list)


class SystemDRuntime:
    """
    Executes tasks using the System D architecture:
    Plan -> Control Plane -> Deterministic Execution -> T2 Verify ->
    [Adaptive Learning-Assisted Recovery] -> Final T2 Verify.
    """

    def __init__(
        self,
        gateway: BaseModelGateway,
        memory_store: Optional[ExperienceMemoryStore] = None,
        policy: Optional[LearningRecoveryPolicy] = None,
        model_id: Optional[str] = None
    ):
        self.gateway = gateway
        self.memory_store = memory_store or ExperienceMemoryStore()
        self.policy = policy or LearningRecoveryPolicy()
        self.model_id = model_id or getattr(gateway, "model_name", "default_model")
        
        self.worker = DeterministicBrowserWorker()
        self.lookup_tool = StatusLookupTool()
        self.registry = ToolRegistry()
        self.registry.register(OpenPageTool())
        self.registry.register(ReadDomTool())
        self.registry.register(TypeTool())
        self.registry.register(ClickTool())
        self.registry.register(StatusLookupTool())

    def execute(
        self,
        contract: GoalContract,
        browser_page: Any,
        layout_variant: str = "default"
    ) -> SystemDResult:
        """
        Executes Plan -> Control Plane -> Worker -> Verify (T2) ->
        [Adaptive Recovery Selection using Frozen Experience] -> Conclude.
        """
        session = get_session()
        db_task = Task(
            goal_raw=contract.raw_goal,
            system_type="SYSTEM_D",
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
        adaptive_recommendations: List[Dict[str, Any]] = []
        parsed_url = urlparse(contract.target_url)
        base_url = f"{parsed_url.scheme}://{parsed_url.netloc}"
        step_count = 0

        try:
            # --- 1. LLM PLANNER (CALL #1 MAX) ---
            step_count += 1
            plan: ActionPlan = self.gateway.generate_plan(contract)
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
                return SystemDResult(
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

            # --- 3. DETERMINISTIC WORKER EXECUTION (0 LLM CALLS) ---
            db_task.current_state = TaskState.EXECUTING
            session.commit()

            worker_res: WorkerExecutionResult = self.worker.execute(
                plan=plan,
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
                import re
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

            current_plan = plan

            # --- 6. ADAPTIVE BOUNDED RECOVERY LOOP ---
            layout_shift_recovered = False

            while not ver_result.is_verified and RecoveryManager.can_recover(db_task, contract):
                # 6.1 Baseline diagnosis from rule-based manager
                diagnosis: DiagnosisResult = RecoveryManager.diagnose(
                    unverified_reason=ver_result.reason,
                    history=history,
                    last_observation=observations[-1] if observations else None
                )

                if not diagnosis.is_recoverable:
                    break

                attempt_num = RecoveryManager.record_recovery_attempt(db_task, session, diagnosis)

                # 6.2 Compute Context Fingerprint: (workflow, fault_mode, layout_variant)
                # Invariant: NO instance IDs in fingerprint
                workflow_name = getattr(contract, "workflow_name", "EMPLOYEE_PROFILE_UPDATE")
                context_fp = self.memory_store.compute_context_fingerprint(
                    workflow=workflow_name,
                    fault_mode=diagnosis.failure_type,
                    layout_variant=layout_variant
                )

                # 6.3 Query Experience Memory via Wilson Score Policy
                rec: StrategyRecommendation = self.policy.evaluate_and_select(
                    context_fingerprint=context_fp,
                    model_id=self.model_id,
                    baseline_strategy=diagnosis.recommended_strategy,
                    memory_store=self.memory_store
                )
                adaptive_recommendations.append(rec.model_dump(mode="json"))

                active_strategy = rec.recommended_strategy

                history.append({
                    "step": step_count,
                    "event": f"RECOVERY_ATTEMPT_{attempt_num}",
                    "diagnosis": diagnosis.model_dump(mode="json"),
                    "adaptive_recommendation": rec.model_dump(mode="json"),
                    "active_strategy": active_strategy
                })

                db_task.current_state = TaskState.RECOVERING
                session.commit()

                # Clean reload before recovery execution
                if browser_page:
                    try:
                        browser_page.goto(contract.target_url, timeout=5000, wait_until="load")
                    except Exception:
                        pass

                # 6.4 Execute the chosen strategy
                use_layout_fallback = (active_strategy == "SEMANTIC_FALLBACK_SELECTOR") or layout_shift_recovered
                if active_strategy == "SEMANTIC_FALLBACK_SELECTOR":
                    layout_shift_recovered = True

                if active_strategy == "EXPONENTIAL_BACKOFF_RETRY":
                    time.sleep(1.0 * attempt_num)

                # Execute deterministic worker under active strategy
                db_task.current_state = TaskState.EXECUTING
                session.commit()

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

                # Re-observe DOM post-recovery
                dom_recovery = ""
                curr_url = contract.target_url
                if browser_page:
                    try:
                        curr_url = browser_page.url
                        dom_recovery = browser_page.content()[:4000]
                    except Exception:
                        pass

                rec_obs = Observation(
                    task_id=task_id,
                    step_number=step_count,
                    action_executed={"tool": "RECOVERY_EXECUTION", "strategy": active_strategy, "attempt": attempt_num},
                    raw_observation=dom_recovery[:1000],
                    dom_observation=dom_recovery,
                    current_url=curr_url,
                    status_code=200 if recovery_res.success else 500,
                    trust_level=TrustLevel.T1
                )
                session.add(rec_obs)
                session.commit()
                observations.append(rec_obs)

                # 6.5 Re-verify post-recovery attempt via Level T2
                ver_result = VerificationEngine.verify_outcome(
                    contract=contract,
                    task=db_task,
                    observations=observations,
                    session=session
                )

                # 6.6 Post-hoc experience logging (Only if NOT frozen)
                if not self.memory_store.is_frozen:
                    try:
                        self.memory_store.record_experience(
                            model_id=self.model_id,
                            workflow=workflow_name,
                            fault_mode=diagnosis.failure_type,
                            failed_action=str(diagnosis.failure_type),
                            recovery_strategy=active_strategy,
                            attempt_number=attempt_num,
                            outcome="ACTION_SUCCESS" if recovery_res.success else "ACTION_FAILED",
                            verification_result="VERIFIED" if ver_result.is_verified else "UNVERIFIED",
                            task_id=task_id,
                            layout_variant=layout_variant
                        )
                    except Exception:
                        pass  # Non-fatal if experience storage encounters an issue

                if ver_result.is_verified:
                    break

            # --- 7. FINAL STATE CONCLUSION ---
            if ver_result.is_verified:
                db_task.current_state = TaskState.COMPLETED
                db_task.final_outcome = OutcomeType.VERIFIED
                session.commit()

                # Generate Evidence Record
                ev_data = {
                    "task_id": task_id,
                    "verified_at": datetime.now(timezone.utc).isoformat(),
                    "trust_level": TrustLevel.T2.value,
                    "target_url": contract.target_url,
                    "assertions": ver_result.evidence_data,
                    "extracted_reference_id": extracted_ref,
                    "total_recovery_attempts": db_task.recovery_attempts or 0,
                    "adaptive_recommendations_count": len(adaptive_recommendations)
                }
                ev_bytes = json.dumps(ev_data, sort_keys=True).encode("utf-8")
                import hashlib
                ev_hash = hashlib.sha256(ev_bytes).hexdigest()

                evidence = EvidenceRecord(
                    task_id=task_id,
                    trust_level=TrustLevel.T2,
                    data_payload=ev_data,
                    evidence_hash=ev_hash
                )
                session.add(evidence)
                session.commit()

                return SystemDResult(
                    task_id=task_id,
                    status=TaskState.COMPLETED,
                    final_outcome=OutcomeType.VERIFIED,
                    claimed_completion=True,
                    is_verified=True,
                    recovery_attempts=db_task.recovery_attempts or 0,
                    summary=f"Task verified via independent Level T2 after {db_task.recovery_attempts} recovery attempts.",
                    steps_executed=step_count,
                    extracted_reference_id=extracted_ref,
                    evidence_record_id=evidence.record_id,
                    final_url=final_url,
                    adaptive_recommendations=adaptive_recommendations,
                    history=history
                )
            else:
                db_task.current_state = TaskState.NOT_VERIFIED
                db_task.final_outcome = OutcomeType.NOT_VERIFIED
                session.commit()
                return SystemDResult(
                    task_id=task_id,
                    status=TaskState.NOT_VERIFIED,
                    final_outcome=OutcomeType.NOT_VERIFIED,
                    claimed_completion=False,
                    is_verified=False,
                    recovery_attempts=db_task.recovery_attempts or 0,
                    summary=(
                        f"Task could not be verified via independent Level T2 after "
                        f"{db_task.recovery_attempts} permitted recovery attempts. Reason: {ver_result.reason}"
                    ),
                    steps_executed=step_count,
                    extracted_reference_id=extracted_ref,
                    final_url=final_url,
                    adaptive_recommendations=adaptive_recommendations,
                    history=history
                )

        except Exception as e:
            session.rollback()
            db_task.current_state = TaskState.FAILED
            db_task.final_outcome = OutcomeType.FAILED
            session.commit()
            return SystemDResult(
                task_id=task_id,
                status=TaskState.FAILED,
                final_outcome=OutcomeType.FAILED,
                claimed_completion=False,
                is_verified=False,
                recovery_attempts=db_task.recovery_attempts or 0,
                summary=f"System D execution failed with uncaught exception: {str(e)}",
                steps_executed=step_count,
                history=history
            )
        finally:
            session.close()
