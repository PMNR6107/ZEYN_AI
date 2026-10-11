"""
ZEYN_AI — Crash & Restart Recovery Engine
Milestone: Priority #5 — Reliability & Long-Running Execution

Implements the crash recovery state machine:
1. Boot/Restart Scan: Discovers incomplete tasks in .zeyn/journal/.
2. Non-Mutating Reality Probe: Checks whether in-flight actions committed prior to process death.
3. State Adoption: If committed, marks step as COMMITTED/VERIFIED without resubmission (Zero Duplicate Mutations).
4. Surgical Resume: Resumes execution from the exact point of interruption with full context.
"""

from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional
from pydantic import BaseModel, Field

from src.zeyn.execution.idempotency import IdempotencyEngine, IdempotencyProbeResult
from src.zeyn.execution.journal import ExecutionJournal, JournalStepRecord, JournalTaskRecord, StepStatus, TaskLifecycleState
from src.zeyn.execution.proof_chain import ExecutionProofChain, ProofBlock


class StepRecoveryAction(BaseModel):
    step_index: int
    step_name: str
    action_type: str
    was_in_flight: bool
    adopted_from_reality: bool
    details: str


class TaskRecoveryReport(BaseModel):
    task_id: str
    previous_state: TaskLifecycleState
    new_state: TaskLifecycleState
    total_steps: int
    completed_steps_preserved: int
    in_flight_step_recovered: Optional[StepRecoveryAction] = None
    ready_to_resume: bool
    summary: str


class CrashRecoveryEngine:
    """
    Scans the journal for interrupted tasks on process boot and safely recovers state.
    """

    def __init__(self, journal: Optional[ExecutionJournal] = None):
        self.journal = journal or ExecutionJournal()

    def inspect_and_recover_task(
        self,
        task_id: str,
        external_calendar_events: Optional[List[Dict[str, Any]]] = None,
        external_sent_emails: Optional[List[Dict[str, Any]]] = None,
    ) -> TaskRecoveryReport:
        record = self.journal.load_task(task_id)
        if not record:
            raise ValueError(f"Task record not found: {task_id}")

        prev_state = record.current_state
        completed_steps = sum(1 for s in record.steps if s.status == StepStatus.VERIFIED)
        in_flight_action: Optional[StepRecoveryAction] = None

        # Check if there is an in-flight or interrupted step
        for idx, step in enumerate(record.steps):
            if step.status in [StepStatus.STARTED, StepStatus.COMMITTED]:
                # Probe external state to see if the action committed before the crash
                probe_res = self._probe_step_reality(
                    step,
                    external_calendar_events=external_calendar_events,
                    external_sent_emails=external_sent_emails,
                )

                if probe_res.already_exists:
                    # Adopt verified state without resubmission!
                    step.status = StepStatus.VERIFIED
                    step.t2_verified = True
                    step.output_payload = probe_res.adopted_payload
                    step.completed_at = datetime.now(timezone.utc).isoformat()
                    step.t2_verification_receipt = {
                        "verified": True,
                        "source": "CRASH_RECOVERY_REALITY_PROBE",
                        "resource_id": probe_res.existing_resource_id,
                    }
                    in_flight_action = StepRecoveryAction(
                        step_index=idx,
                        step_name=step.step_name,
                        action_type=step.action_type,
                        was_in_flight=True,
                        adopted_from_reality=True,
                        details=f"Step {idx} committed to external system prior to crash. Adopted existing resource {probe_res.existing_resource_id}.",
                    )
                    completed_steps += 1
                else:
                    # Did not commit: reset to PENDING so it can safely be dispatched
                    step.status = StepStatus.PENDING
                    step.started_at = None
                    in_flight_action = StepRecoveryAction(
                        step_index=idx,
                        step_name=step.step_name,
                        action_type=step.action_type,
                        was_in_flight=True,
                        adopted_from_reality=False,
                        details=f"Step {idx} was interrupted before commit. Cleanly reset to PENDING for safe execution.",
                    )
                break

        # Check if all steps are now completed
        if completed_steps == len(record.steps) and len(record.steps) > 0:
            record.current_state = TaskLifecycleState.COMPLETED
            summary = "All steps completed and verified. Task marked COMPLETED."
            ready = False
        else:
            record.current_state = TaskLifecycleState.RECOVERING
            summary = f"Task safely recovered. {completed_steps}/{len(record.steps)} steps verified. Ready to resume at step {record.current_step_index}."
            ready = True

        self.journal.save_task(record)

        return TaskRecoveryReport(
            task_id=task_id,
            previous_state=prev_state,
            new_state=record.current_state,
            total_steps=len(record.steps),
            completed_steps_preserved=completed_steps,
            in_flight_step_recovered=in_flight_action,
            ready_to_resume=ready,
            summary=summary,
        )

    def _probe_step_reality(
        self,
        step: JournalStepRecord,
        external_calendar_events: Optional[List[Dict[str, Any]]] = None,
        external_sent_emails: Optional[List[Dict[str, Any]]] = None,
    ) -> IdempotencyProbeResult:
        """Runs non-mutating pre-flight probes based on step action type."""
        action = step.action_type.lower()
        if "calendar" in action or "event" in action:
            return IdempotencyEngine.probe_calendar(
                idempotency_key=step.idempotency_key,
                summary=step.input_payload.get("summary", ""),
                start_time_iso=step.input_payload.get("start_time", ""),
                existing_events=external_calendar_events,
            )
        elif "gmail" in action or "email" in action:
            return IdempotencyEngine.probe_gmail(
                idempotency_key=step.idempotency_key,
                recipient=step.input_payload.get("recipient", ""),
                subject=step.input_payload.get("subject", ""),
                sent_messages=external_sent_emails,
            )
        
        return IdempotencyProbeResult(
            already_exists=False,
            idempotency_key=step.idempotency_key,
            action_type=step.action_type,
            details="No specialized external probe for this action type.",
        )

    def recover_all_in_flight(self) -> List[TaskRecoveryReport]:
        """Discovers and recovers all interrupted tasks found in the journal directory."""
        reports: List[TaskRecoveryReport] = []
        in_flight = self.journal.list_in_flight_tasks()
        for task in in_flight:
            rep = self.inspect_and_recover_task(task.task_id)
            reports.append(rep)
        return reports
