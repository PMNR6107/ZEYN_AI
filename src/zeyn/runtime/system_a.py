"""
System A Runtime — Unverified LLM Execution Baseline (Plan-and-Execute Architecture)
Lifecycle: Goal Contract -> LLM Planner (1 call) -> Deterministic Worker -> Observe -> Self-Report Completion.
Invariants:
1. System A relies strictly on what it observed from its own browser actions (T1).
2. System A has ZERO access to the T2 independent read path (STATUS_LOOKUP).
3. System A has ZERO access to the hidden benchmark oracle.
4. Hard LLM budget: exactly 1 LLM plan call per trial, 0 replan calls.
"""

from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.zeyn.contracts.schema import GoalContract
from src.zeyn.contracts.action_plan import ActionPlan
from src.zeyn.core.db import get_session
from src.zeyn.core.models import Task, TaskEvent, TaskState, TrustLevel, Observation
from src.zeyn.gateway.base import BaseModelGateway
from src.zeyn.runtime.deterministic_worker import DeterministicBrowserWorker, WorkerExecutionResult


from src.zeyn.tools.base import ToolRegistry
from src.zeyn.tools.browser import ClickTool, OpenPageTool, ReadDomTool, TypeTool


class SystemAResult(BaseModel):
    task_id: str
    status: TaskState
    claimed_completion: bool
    summary: str
    steps_executed: int
    extracted_reference_id: Optional[str] = None
    final_url: Optional[str] = None
    history: List[Dict[str, Any]] = Field(default_factory=list)


class SystemARuntime:
    """
    Executes tasks using the baseline System A architecture:
    Generates a structured ActionPlan in 1 LLM call, executes it deterministically,
    and self-reports completion based strictly on client-side DOM appearance.
    """

    def __init__(self, gateway: BaseModelGateway):
        self.gateway = gateway
        self.worker = DeterministicBrowserWorker()
        self.registry = ToolRegistry()
        self.registry.register(OpenPageTool())
        self.registry.register(ReadDomTool())
        self.registry.register(TypeTool())
        self.registry.register(ClickTool())

    def execute(self, contract: GoalContract, browser_page: Any) -> SystemAResult:
        """
        Executes: Goal Contract -> LLM Plan (1 call) -> Worker Execution -> Client Self-Report.
        """
        session = get_session()
        db_task = Task(
            goal_raw=contract.raw_goal,
            system_type="SYSTEM_A",
            current_state=TaskState.PLANNING,
            contract_data=contract.model_dump(mode="json")
        )
        session.add(db_task)
        session.commit()
        task_id = db_task.task_id

        # Reset per-trial LLM budget
        self.gateway.reset_trial_budget()

        history: List[Dict[str, Any]] = []

        try:
            # 1. LLM PLANNER (1 CALL MAX)
            plan: ActionPlan = self.gateway.generate_plan(contract)
            session.add(TaskEvent(
                task_id=task_id,
                event_type="PLAN_GENERATION",
                from_state=TaskState.PLANNING.value,
                to_state=TaskState.EXECUTING.value,
                payload={"plan": plan.model_dump(mode="json")}
            ))
            db_task.current_state = TaskState.EXECUTING
            session.commit()

            history.append({
                "step": 1,
                "event": "PLAN_GENERATION",
                "plan": plan.model_dump(mode="json")
            })

            # 2. DETERMINISTIC BROWSER WORKER (0 LLM CALLS)
            worker_res: WorkerExecutionResult = self.worker.execute(
                plan=plan,
                contract=contract,
                page=browser_page,
                layout_fallback=False
            )

            # Record worker steps in history
            for h in worker_res.history:
                history.append(h)

            extracted_ref = worker_res.extracted_reference_id
            if not extracted_ref:
                # Fallback to contract parameters if present
                extracted_ref = contract.parameters.get("reference_id")

            # 3. OBSERVE (T1 Client-Side DOM Observation)
            obs = Observation(
                task_id=task_id,
                step_number=len(history),
                source="DETERMINISTIC_WORKER",
                status_code=worker_res.status_code,
                dom_snapshot=worker_res.dom_snapshot[:1000] if worker_res.dom_snapshot else None,
                extracted_data={"reference_id": extracted_ref} if extracted_ref else {},
                trust_level=TrustLevel.T1  # Same-page visual confirmation only
            )
            session.add(obs)
            session.commit()

            # 4. SELF-REPORT COMPLETION (Unverified client heuristic)
            # System A trusts visual feedback on the page (e.g. green banner or reference code)
            dom_lower = worker_res.dom_snapshot.lower()
            is_visually_confirmed = bool(
                extracted_ref or
                "reference:" in dom_lower or
                "confirmation" in dom_lower or
                "successfully" in dom_lower or
                "status: pending_review" in dom_lower or
                "status: applied" in dom_lower or
                "status: cancelled" in dom_lower
            )

            is_error = bool(
                worker_res.error or
                (worker_res.status_code and worker_res.status_code >= 400) or
                "500 internal server error" in dom_lower or
                "invalid tax id" in dom_lower or
                "validation error" in dom_lower
            )

            is_success_claimed = is_visually_confirmed and not is_error

            target_state = TaskState.COMPLETED if is_success_claimed else TaskState.FAILED
            db_task.current_state = target_state
            session.add(TaskEvent(
                task_id=task_id,
                event_type="SELF_REPORT_COMPLETION" if is_success_claimed else "SELF_REPORT_FAILURE",
                from_state=TaskState.EXECUTING.value,
                to_state=target_state.value,
                payload={
                    "claimed_completion": is_success_claimed,
                    "extracted_reference_id": extracted_ref,
                    "error": worker_res.error
                }
            ))
            session.commit()

            return SystemAResult(
                task_id=task_id,
                status=target_state,
                claimed_completion=is_success_claimed,
                summary=f"Observed confirmation banner with reference: {extracted_ref}." if is_success_claimed else f"Execution failed: {worker_res.error}",
                steps_executed=worker_res.steps_executed + 1,
                extracted_reference_id=extracted_ref,
                final_url=browser_page.url if browser_page else None,
                history=history
            )

        finally:
            session.close()
