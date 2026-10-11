"""
ZEYN_AI V0.2 Unified Multi-Workflow Runtime Engine
Coordinates:
  1. Multi-Workflow Layer (Web Forms, Email, File, Calendar)
  2. 4-Category Failure Taxonomy (Execution, Data, State, Environment)
  3. Failure Composition (Levels L1 through L6)
  4. State-Aware Recovery Engine (Observe -> Classify -> Prior Check -> Select -> Execute -> Verify)
  5. Inviolable Global Recovery Budget (<= 3)
  6. Authoritative Level T2 Verification Oracle (Action != Outcome)
"""

from datetime import datetime, timezone
import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.zeyn.contracts.schema import GoalContract
from src.zeyn.core.db import get_session
from src.zeyn.core.models import (
    ExecutionVerdict,
    Observation,
    OutcomeType,
    Task,
    TaskEvent,
    TaskState,
    TrustLevel,
)
from src.zeyn.recovery.state_aware import (
    FailureClassification,
    PriorStateCheck,
    RecoveryStrategySelection,
    StateAwareRecoveryEngine,
    StateAwareRecoveryStep,
    StateObservation,
)
from src.zeyn.taxonomy.composition import (
    CompositeFaultPlan,
    FailureCompositionLevel,
    FaultCascadeController,
    create_predefined_composition,
)
from src.zeyn.taxonomy.failure_types import FailureCategory, MistakeType
from src.zeyn.verification.engine import VerificationEngine, VerificationResult
from src.zeyn.workflows import WORKFLOW_REGISTRY
from src.zeyn.workflows.base import BaseWorkflowExecutor, WorkflowActionResult


class V02ExecutionReport(BaseModel):
    task_id: str
    workflow_name: str
    workflow_type: str
    composition_level: FailureCompositionLevel
    final_state: TaskState
    verdict: ExecutionVerdict
    is_verified: bool
    recovery_attempts: int
    budget_limit: int = 3
    client_action_signal: str
    authoritative_t2_claim: str
    t2_evidence_id: Optional[str] = None
    unverified_reason: Optional[str] = None
    recovery_timeline: List[StateAwareRecoveryStep] = Field(default_factory=list)
    initial_action: Optional[WorkflowActionResult] = None
    execution_duration_ms: float = 0.0


class V02RuntimeEngine:
    """
    Unified executor for V0.2 Multi-Workflow & Failure Composition.
    """

    @classmethod
    def run_task(
        cls,
        workflow_type: str,
        params: Optional[Dict[str, Any]] = None,
        composition_level: FailureCompositionLevel = FailureCompositionLevel.L1_NOMINAL,
        custom_fault_plan: Optional[CompositeFaultPlan] = None
    ) -> V02ExecutionReport:
        start_time = time.perf_counter()
        params = params or {}

        # 1. Resolve workflow executor
        executor_cls = WORKFLOW_REGISTRY.get(workflow_type.upper())
        if not executor_cls:
            raise ValueError(f"Unknown workflow type: {workflow_type}. Must be one of {list(WORKFLOW_REGISTRY.keys())}")
        workflow_executor: BaseWorkflowExecutor = executor_cls()

        # 2. Compile declarative GoalContract
        contract: GoalContract = workflow_executor.compile_contract(params)

        # 3. Build fault composition controller
        fault_plan = custom_fault_plan or create_predefined_composition(composition_level, workflow_type)
        fault_controller = FaultCascadeController(fault_plan)

        # 4. Initialize task in database
        session = get_session()
        task = Task(
            goal_raw=contract.raw_goal,
            system_type="SYSTEM_V02",
            current_state=TaskState.CREATED,
            recovery_attempts=0,
            contract_data=contract.model_dump(mode="json")
        )
        session.add(task)
        session.commit()

        recovery_timeline: List[StateAwareRecoveryStep] = []
        action_timestamp = datetime.now(timezone.utc)

        # 5. Transition to EXECUTING
        task.current_state = TaskState.EXECUTING
        session.add(TaskEvent(
            task_id=task.task_id,
            event_type="TASK_EXECUTION_START",
            from_state=TaskState.CREATED.value,
            to_state=TaskState.EXECUTING.value,
            payload={"workflow": workflow_type, "composition_level": composition_level.value}
        ))
        session.commit()

        # 6. Attempt 0: Initial Dispatch
        attempt_0_fault = fault_controller.get_fault_for_attempt(0)
        action_res: WorkflowActionResult = workflow_executor.execute_action(
            attempt_index=0,
            contract=contract,
            fault_step=attempt_0_fault
        )
        fault_controller.record_attempt(
            0,
            attempt_0_fault,
            "SUCCESS" if action_res.success else "FAILURE"
        )

        # 7. Initial Independent T2 Verification Probe
        task.current_state = TaskState.VERIFYING
        t2_obs: Observation = workflow_executor.execute_t2_verification(contract, task)
        session.add(t2_obs)
        session.commit()

        verif_res: VerificationResult = VerificationEngine.verify_outcome(
            contract=contract,
            task=task,
            observations=[t2_obs],
            session=session,
            action_timestamp=action_timestamp
        )

        client_signal_summary = action_res.client_signal or (
            "HTTP 200 OK / Success" if action_res.success else f"Error: {action_res.error_message}"
        )
        authoritative_claim = ""
        evidence_id = None

        # 8. Check if Initial Attempt Succeeded cleanly (Nominal execution)
        if verif_res.is_verified and action_res.success:
            task.current_state = TaskState.COMPLETED
            task.final_outcome = OutcomeType.VERIFIED
            session.commit()
            duration_ms = (time.perf_counter() - start_time) * 1000
            return V02ExecutionReport(
                task_id=task.task_id,
                workflow_name=workflow_executor.workflow_name,
                workflow_type=workflow_type,
                composition_level=composition_level,
                final_state=TaskState.COMPLETED,
                verdict=ExecutionVerdict.TRUE_COMPLETION,
                is_verified=True,
                recovery_attempts=0,
                client_action_signal=client_signal_summary,
                authoritative_t2_claim=verif_res.reason,
                t2_evidence_id=verif_res.evidence_record_id,
                recovery_timeline=[],
                initial_action=action_res,
                execution_duration_ms=duration_ms
            )

        # 9. Initial Attempt Failed or Dropped -> Enter State-Aware Recovery Loop
        task.current_state = TaskState.NOT_VERIFIED
        session.commit()

        # STATE-AWARE RECOVERY LOOP
        while StateAwareRecoveryEngine.can_recover(task, contract):
            budget_before = StateAwareRecoveryEngine.MAX_TASK_BUDGET - (task.recovery_attempts or 0)
            attempt_num = (task.recovery_attempts or 0) + 1

            # STAGE 1: Observe Current Reality
            reality_obs: StateObservation = StateAwareRecoveryEngine.observe_reality(action_res)

            # STAGE 2: Classify Failure
            classification: FailureClassification = StateAwareRecoveryEngine.classify_failure(
                obs=reality_obs,
                unverified_reason=verif_res.reason,
                action_result=action_res
            )

            # STAGE 3: Check What Has Already Happened (Interim T2 Probe)
            prior_check: PriorStateCheck = StateAwareRecoveryEngine.check_prior_state(
                workflow=workflow_executor,
                contract=contract
            )

            # STAGE 4: Select Safe Recovery
            strategy: RecoveryStrategySelection = StateAwareRecoveryEngine.select_safe_recovery(
                classification=classification,
                prior_check=prior_check
            )

            # Budget consumption & recording
            budget_after = budget_before - 1
            step_record = StateAwareRecoveryStep(
                attempt_number=attempt_num,
                budget_remaining_before=budget_before,
                budget_remaining_after=budget_after,
                reality_observation=reality_obs,
                classification=classification,
                prior_state_check=prior_check,
                strategy=strategy,
                action_executed=strategy.strategy_name,
                outcome_summary=""
            )

            StateAwareRecoveryEngine.record_attempt_in_db(task, session, step_record)

            # Case A: Prior attempt already committed! (L5 Ambiguous State Idempotency Guard)
            if prior_check.already_succeeded:
                step_record.outcome_summary = "Prior committed state adopted without resubmitting payload."
                recovery_timeline.append(step_record)
                
                # Re-verify against authoritative store
                t2_obs_final = workflow_executor.execute_t2_verification(contract, task)
                session.add(t2_obs_final)
                session.commit()
                verif_final = VerificationEngine.verify_outcome(
                    contract=contract,
                    task=task,
                    observations=[t2_obs_final],
                    session=session,
                    action_timestamp=None  # Accept committed record
                )
                if verif_final.is_verified:
                    task.current_state = TaskState.COMPLETED
                    task.final_outcome = OutcomeType.VERIFIED
                    session.commit()
                    duration_ms = (time.perf_counter() - start_time) * 1000
                    return V02ExecutionReport(
                        task_id=task.task_id,
                        workflow_name=workflow_executor.workflow_name,
                        workflow_type=workflow_type,
                        composition_level=composition_level,
                        final_state=TaskState.COMPLETED,
                        verdict=ExecutionVerdict.TRUE_COMPLETION,
                        is_verified=True,
                        recovery_attempts=task.recovery_attempts,
                        client_action_signal=client_signal_summary,
                        authoritative_t2_claim=verif_final.reason,
                        t2_evidence_id=verif_final.evidence_record_id,
                        recovery_timeline=recovery_timeline,
                        initial_action=action_res,
                        execution_duration_ms=duration_ms
                    )

            # Case B: Unrecoverable permanent failure (L6 Permanent Fault)
            if not classification.is_recoverable or strategy.strategy_name == "HALT_UNRECOVERABLE":
                step_record.outcome_summary = "Permanent failure diagnosed: Autonomous recovery halted honestly."
                recovery_timeline.append(step_record)
                task.current_state = TaskState.NOT_VERIFIED
                task.final_outcome = OutcomeType.NOT_VERIFIED
                session.commit()
                duration_ms = (time.perf_counter() - start_time) * 1000
                return V02ExecutionReport(
                    task_id=task.task_id,
                    workflow_name=workflow_executor.workflow_name,
                    workflow_type=workflow_type,
                    composition_level=composition_level,
                    final_state=TaskState.NOT_VERIFIED,
                    verdict=ExecutionVerdict.HONEST_FAILURE,
                    is_verified=False,
                    recovery_attempts=task.recovery_attempts,
                    client_action_signal=client_signal_summary,
                    authoritative_t2_claim="Unverified: Refused due to permanent data error",
                    unverified_reason=strategy.rationale,
                    recovery_timeline=recovery_timeline,
                    initial_action=action_res,
                    execution_duration_ms=duration_ms
                )

            # STAGE 5: Execute Recovery Action
            recovery_fault = fault_controller.get_fault_for_attempt(attempt_num)
            action_res = workflow_executor.execute_recovery_action(
                strategy=strategy.strategy_name,
                contract=contract,
                attempt_index=attempt_num,
                fault_step=recovery_fault
            )
            fault_controller.record_attempt(
                attempt_num,
                recovery_fault,
                "SUCCESS" if action_res.success else "FAILURE"
            )

            # STAGE 6: Independent T2 Probe
            t2_obs_rec = workflow_executor.execute_t2_verification(contract, task)
            session.add(t2_obs_rec)
            session.commit()
            verif_res = VerificationEngine.verify_outcome(
                contract=contract,
                task=task,
                observations=[t2_obs_rec],
                session=session,
                action_timestamp=None
            )

            step_record.outcome_summary = (
                f"Recovery attempt completed. Action signal: {action_res.client_signal}. "
                f"T2 Verification: {'VERIFIED' if verif_res.is_verified else 'NOT_VERIFIED'}"
            )
            recovery_timeline.append(step_record)

            if verif_res.is_verified:
                task.current_state = TaskState.COMPLETED
                task.final_outcome = OutcomeType.VERIFIED
                session.commit()
                duration_ms = (time.perf_counter() - start_time) * 1000
                return V02ExecutionReport(
                    task_id=task.task_id,
                    workflow_name=workflow_executor.workflow_name,
                    workflow_type=workflow_type,
                    composition_level=composition_level,
                    final_state=TaskState.COMPLETED,
                    verdict=ExecutionVerdict.TRUE_COMPLETION,
                    is_verified=True,
                    recovery_attempts=task.recovery_attempts,
                    client_action_signal=action_res.client_signal or client_signal_summary,
                    authoritative_t2_claim=verif_res.reason,
                    t2_evidence_id=verif_res.evidence_record_id,
                    recovery_timeline=recovery_timeline,
                    initial_action=action_res,
                    execution_duration_ms=duration_ms
                )

        # 10. Exhausted recovery budget without verification
        task.current_state = TaskState.NOT_VERIFIED
        task.final_outcome = OutcomeType.NOT_VERIFIED
        session.commit()
        duration_ms = (time.perf_counter() - start_time) * 1000

        verdict = (
            ExecutionVerdict.BUDGET_EXHAUSTED
            if (task.recovery_attempts or 0) >= StateAwareRecoveryEngine.MAX_TASK_BUDGET
            else ExecutionVerdict.NOT_VERIFIED_REFUSAL
        )

        return V02ExecutionReport(
            task_id=task.task_id,
            workflow_name=workflow_executor.workflow_name,
            workflow_type=workflow_type,
            composition_level=composition_level,
            final_state=TaskState.NOT_VERIFIED,
            verdict=verdict,
            is_verified=False,
            recovery_attempts=task.recovery_attempts,
            client_action_signal=action_res.client_signal or client_signal_summary,
            authoritative_t2_claim="Unverified: Maximum recovery budget (3/3) exhausted without independent confirmation",
            unverified_reason=verif_res.reason,
            recovery_timeline=recovery_timeline,
            initial_action=action_res,
            execution_duration_ms=duration_ms
        )
