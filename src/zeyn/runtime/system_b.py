"""
System B Runtime — Verified LLM Execution with Independent Read-Back (Plan-and-Execute Architecture)
Lifecycle: Goal Contract -> LLM Planner (1 call) -> Control Plane -> Deterministic Worker -> Verify (T2) -> Conclude.
Invariants:
1. System B possesses the T2 independent read path (STATUS_LOOKUP).
2. System B NEVER concludes COMPLETED based on T1 same-page visual confirmation alone.
3. System B executes post-action T2 verification against the authoritative application state.
4. If T2 verification fails, System B honestly reports NOT_VERIFIED and refuses completion.
5. System B has ZERO access to the hidden benchmark oracle.
6. Hard LLM budget: exactly 1 LLM plan call per trial, 0 replan calls.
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
from src.zeyn.runtime.deterministic_worker import DeterministicBrowserWorker, WorkerExecutionResult
from src.zeyn.tools.browser import StatusLookupTool
from src.zeyn.verification.engine import VerificationEngine, VerificationResult


class SystemBResult(BaseModel):
    task_id: str
    status: TaskState
    final_outcome: OutcomeType
    claimed_completion: bool
    is_verified: bool
    summary: str
    steps_executed: int
    extracted_reference_id: Optional[str] = None
    evidence_record_id: Optional[str] = None
    final_url: Optional[str] = None
    history: List[Dict[str, Any]] = Field(default_factory=list)
    profiling: Optional[Dict[str, float]] = None


from src.zeyn.tools.base import ToolRegistry
from src.zeyn.tools.browser import ClickTool, OpenPageTool, ReadDomTool, StatusLookupTool, TypeTool


class SystemBRuntime:
    """
    Executes tasks using the System B architecture:
    Generates structured ActionPlan in 1 LLM call, gates plan through the Control Plane,
    executes deterministically via browser worker, and verifies against backend T2 reality.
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

    def execute(self, contract: GoalContract, browser_page: Any) -> SystemBResult:
        """
        Runs: Goal Contract -> LLM Plan (1 call) -> Control Plane -> Worker -> Verify (T2) -> Conclude.
        """
        session = get_session()
        db_task = Task(
            goal_raw=contract.raw_goal,
            system_type="SYSTEM_B",
            current_state=TaskState.PLANNING,
            contract_data=contract.model_dump(mode="json")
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

        planning_ms = 0.0
        action_ms = 0.0
        t2_verification_ms = 0.0

        try:
            # 1. LLM PLANNER (1 CALL MAX)
            t_plan_start = time.perf_counter()
            plan: ActionPlan = self.gateway.generate_plan(contract)
            planning_ms = (time.perf_counter() - t_plan_start) * 1000.0

            history.append({
                "step": 1,
                "event": "PLAN_GENERATION",
                "plan": plan.model_dump(mode="json")
            })

            # 2. CONTROL PLANE GATE (VALIDATE & AUTHORIZE)
            auth_result: PlanValidationResult = ControlPlane.authorize_plan(contract, plan)
            if not auth_result.is_authorized:
                db_task.current_state = TaskState.NOT_VERIFIED
                db_task.final_outcome = OutcomeType.NOT_VERIFIED
                session.add(TaskEvent(
                    task_id=task_id,
                    event_type="CONTROL_PLANE_REJECT",
                    from_state=TaskState.PLANNING.value,
                    to_state=TaskState.NOT_VERIFIED.value,
                    payload={"rejection_reasons": auth_result.rejection_reasons}
                ))
                session.commit()

                return SystemBResult(
                    task_id=task_id,
                    status=TaskState.NOT_VERIFIED,
                    final_outcome=OutcomeType.NOT_VERIFIED,
                    claimed_completion=False,
                    is_verified=False,
                    summary=f"ActionPlan rejected by Control Plane: {auth_result.rejection_reasons}",
                    steps_executed=1,
                    history=history,
                    profiling={"planning_model_ms": planning_ms, "action_ms": 0.0, "t2_verification_ms": 0.0}
                )

            authorized_plan = auth_result.sanitized_plan or plan
            db_task.current_state = TaskState.EXECUTING
            session.add(TaskEvent(
                task_id=task_id,
                event_type="CONTROL_PLANE_AUTHORIZED",
                from_state=TaskState.PLANNING.value,
                to_state=TaskState.EXECUTING.value,
                payload={"authorized_plan": authorized_plan.model_dump(mode="json")}
            ))
            session.commit()

            # 3. DETERMINISTIC BROWSER WORKER (0 LLM CALLS)
            worker_res: WorkerExecutionResult = self.worker.execute(
                plan=authorized_plan,
                contract=contract,
                page=browser_page,
                layout_fallback=False
            )
            action_ms = worker_res.action_duration_ms

            for h in worker_res.history:
                history.append(h)

            extracted_ref = worker_res.extracted_reference_id
            if not extracted_ref:
                extracted_ref = contract.parameters.get("reference_id")
            if not extracted_ref:
                m_ref = re.search(r"(?:application|update)\s*['\"]*([A-Za-z0-9-]+)['\"]*", contract.raw_goal, re.IGNORECASE)
                if m_ref:
                    extracted_ref = m_ref.group(1)

            # Record T1 observation
            obs = Observation(
                task_id=task_id,
                step_number=len(history),
                source="DETERMINISTIC_WORKER",
                status_code=worker_res.status_code,
                dom_snapshot=worker_res.dom_snapshot[:1000] if worker_res.dom_snapshot else None,
                extracted_data={"reference_id": extracted_ref} if extracted_ref else {},
                trust_level=TrustLevel.T1
            )
            session.add(obs)
            session.commit()
            observations.append(obs)

            # 4. MANDATORY T2 INDEPENDENT VERIFICATION PHASE (NO LLM CALLS)
            t_ver_start = time.perf_counter()
            db_task.current_state = TaskState.VERIFYING
            session.add(TaskEvent(
                task_id=task_id,
                event_type="BEGIN_VERIFICATION",
                from_state=TaskState.EXECUTING.value,
                to_state=TaskState.VERIFYING.value,
                payload={"reference_id": extracted_ref}
            ))
            session.commit()

            if extracted_ref:
                t2_result = self.lookup_tool.execute(
                    {"reference_id": extracted_ref, "base_url": base_url},
                    context={}
                )
                t2_obs = Observation(
                    task_id=task_id,
                    step_number=len(history) + 1,
                    source="TOOL:STATUS_LOOKUP",
                    status_code=t2_result.telemetry.get("status_code", 200 if t2_result.output.get("found") else 404),
                    dom_snapshot=None,
                    extracted_data=t2_result.output,
                    trust_level=TrustLevel.T2  # Authoritative backend read path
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
            t2_verification_ms = (time.perf_counter() - t_ver_start) * 1000.0

            prof_dict = {
                "planning_model_ms": planning_ms,
                "action_ms": action_ms,
                "t2_verification_ms": t2_verification_ms
            }

            if ver_result.is_verified:
                db_task.current_state = TaskState.COMPLETED
                db_task.final_outcome = OutcomeType.VERIFIED
                session.commit()

                return SystemBResult(
                    task_id=task_id,
                    status=TaskState.COMPLETED,
                    final_outcome=OutcomeType.VERIFIED,
                    claimed_completion=True,
                    is_verified=True,
                    summary=f"Task completed and verified via independent T2 signal: {ver_result.reason}",
                    steps_executed=worker_res.steps_executed + 2,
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

                return SystemBResult(
                    task_id=task_id,
                    status=TaskState.NOT_VERIFIED,
                    final_outcome=OutcomeType.NOT_VERIFIED,
                    claimed_completion=False,  # System B strictly refuses to report completed!
                    is_verified=False,
                    summary=f"Task failed independent T2 verification: {ver_result.reason}",
                    steps_executed=worker_res.steps_executed + 2,
                    extracted_reference_id=extracted_ref,
                    evidence_record_id=None,
                    final_url=browser_page.url if browser_page else None,
                    history=history,
                    profiling=prof_dict
                )

        finally:
            session.close()
