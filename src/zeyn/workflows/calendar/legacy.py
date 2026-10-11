"""
ZEYN_AI V0.2 Calendar Workflow Executor (Legacy Benchmark Adapter)
Implements enterprise scheduling (Shift Allocations, Interview Bookings, Reviews)
with deterministic fault injection, state-aware prior probing, and authoritative T2 CalDAV/Store verification.
Core Invariant: Action signal (Visual grid event rendered) != Outcome (Authoritative CalDAV Store).
"""

from datetime import datetime, timezone
import json
import random
import string
from typing import Any, Dict, Optional
import uuid

from mock_env.database import CalendarEventRecord, get_mock_session
from src.zeyn.core.temporal.resolver import resolve_temporal_phrase
from src.zeyn.contracts.schema import (
    EvidenceRequirement,
    ExecutionConstraints,
    GoalContract,
    RiskPolicy,
    RiskTier,
    SuccessCondition,
    VerificationStrategy,
)
from src.zeyn.core.models import Observation, Task, TrustLevel
from src.zeyn.taxonomy.composition import FaultStepPlan
from src.zeyn.taxonomy.failure_types import FailureCategory, MistakeType
from src.zeyn.workflows.base import (
    BaseWorkflowExecutor,
    PriorStateProbeResult,
    WorkflowActionResult,
)


class CalendarWorkflowExecutor(BaseWorkflowExecutor):
    """
    Calendar workflow handling shift allocations, interview bookings, and review scheduling.
    """

    def __init__(self, schedule_type: str = "EXECUTIVE_INTERVIEW_BOOKING"):
        super().__init__(workflow_name=schedule_type, workflow_type="CALENDAR")
        self.schedule_type = schedule_type

    def compile_contract(self, params: Dict[str, Any]) -> GoalContract:
        title = params.get("title", "Quarterly Executive Review")
        raw_start = params.get("start_time", "2026-11-15T14:00:00Z")
        if any(w in str(raw_start).lower() for w in ["tomorrow", "today", "yesterday", "next", "this", "in "]):
            start_time = resolve_temporal_phrase(str(raw_start)).isoformat()
        else:
            start_time = raw_start

        raw_end = params.get("end_time", "2026-11-15T15:00:00Z")
        if any(w in str(raw_end).lower() for w in ["tomorrow", "today", "yesterday", "next", "this", "in "]):
            end_time = resolve_temporal_phrase(str(raw_end)).isoformat()
        else:
            end_time = raw_end
        attendees = params.get("attendees", ["lead_auditor@enterprise.corp", "vp_operations@enterprise.corp"])
        event_id = params.get("event_id", f"EVT-2026-{''.join(random.choices(string.ascii_uppercase + string.digits, k=6))}")

        success_condition = SuccessCondition(
            description=f"Calendar event '{event_id}' exists in authoritative CalDAV store with status CONFIRMED.",
            verification_strategy=VerificationStrategy.INDEPENDENT_READ_BACK,
            required_trust_level=TrustLevel.T2,
            target_path=f"/api/v1/calendar/events/{event_id}",
            expected_status_code=200,
            expected_field="status",
            expected_value="CONFIRMED"
        )

        evidence_requirement = EvidenceRequirement(
            source_type="INDEPENDENT_READ_PATH",
            min_trust_level=TrustLevel.T2,
            target_field="status",
            expected_status="CONFIRMED"
        )

        contract = GoalContract(
            raw_goal=f"Schedule calendar event '{title}' ({start_time} - {end_time}) and verify booking in CalDAV store.",
            target_url="http://127.0.0.1:8000/api/v1/calendar/schedule",
            risk_tier=RiskTier.MEDIUM,
            risk_policy=RiskPolicy(max_allowed_risk=RiskTier.HIGH, require_human_authorization_for_high_risk=False),
            constraints=ExecutionConstraints(timeout_seconds=30, max_steps=10, max_recovery_attempts=3),
            permissions=["calendar:write", "calendar:read"],
            allowed_tools=["CREATE_EVENT", "CALDAV_LOOKUP"],
            forbidden_actions=["clear_entire_schedule"],
            success_conditions=[success_condition],
            evidence_requirements=[evidence_requirement],
            workflow="CALENDAR_SCHEDULE",
            parameters={
                "event_id": event_id,
                "title": title,
                "start_time": start_time,
                "end_time": end_time,
                "attendees": attendees
            }
        )
        contract.validate_contract()
        return contract

    def execute_action(
        self,
        attempt_index: int,
        contract: GoalContract,
        fault_step: Optional[FaultStepPlan] = None
    ) -> WorkflowActionResult:
        params = contract.parameters or {}
        event_id = params.get("event_id")

        # 1. Fault injection
        if fault_step:
            m_type = fault_step.mistake_type

            if m_type == MistakeType.TIMEOUT:
                return WorkflowActionResult(
                    success=False,
                    status_code=504,
                    client_signal="CalDAV Gateway Timeout",
                    error_message="CalDAV synchronization service timed out after 30000ms",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.EXECUTION
                )

            elif m_type in [MistakeType.LAYOUT_SHIFT, MistakeType.WRONG_SELECTOR]:
                return WorkflowActionResult(
                    success=False,
                    status_code=None,
                    client_signal="Calendar Date-Picker DOM Error",
                    error_message="Selector '#timeslot-submit' not visible or slot coordinates shifted",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.EXECUTION
                )

            elif m_type == MistakeType.HTTP_500:
                return WorkflowActionResult(
                    success=False,
                    status_code=500,
                    client_signal="CalDAV 500 Synchronization Conflict",
                    error_message="Upstream calendar exchange server returned 500: Lock contention on attendee calendar",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.EXECUTION
                )

            elif m_type == MistakeType.INVALID_INPUT:
                return WorkflowActionResult(
                    success=False,
                    status_code=422,
                    client_signal="Invalid Time Range",
                    error_message="Validation error: Start time cannot be after end time",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.DATA
                )

            elif m_type == MistakeType.SESSION_EXPIRATION:
                return WorkflowActionResult(
                    success=False,
                    status_code=401,
                    client_signal="CalDAV Session Expired",
                    error_message="Exchange authentication session expired: Re-authentication needed",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.ENVIRONMENT
                )

            elif m_type == MistakeType.WORKER_CRASH:
                if fault_step.simulated_side_effect == "COMMIT_DB_BEFORE_CRASH":
                    self._save_to_calendar_store(contract)
                return WorkflowActionResult(
                    success=False,
                    status_code=None,
                    client_signal="Worker Process Terminated",
                    error_message="Calendar synchronization agent crashed before writing confirmation state",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.ENVIRONMENT
                )

            elif m_type == MistakeType.SILENT_FAILURE:
                # ADVERSARIAL DECEPTION: UI displays event card in local calendar view,
                # but backend CalDAV server dropped the commit!
                return WorkflowActionResult(
                    success=True,
                    status_code=200,
                    client_signal="UI Grid: Event rendered in local calendar view",
                    error_message=None,
                    extracted_data={"event_id": event_id, "status": "RENDERED_OPTIMISTIC"},
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.STATE
                )

        # Nominal booking
        self._save_to_calendar_store(contract)
        return WorkflowActionResult(
            success=True,
            status_code=200,
            client_signal="Event booked and confirmed by CalDAV store",
            error_message=None,
            extracted_data={"event_id": event_id, "status": "CONFIRMED"},
            attempt_index=attempt_index
        )

    def _save_to_calendar_store(self, contract: GoalContract):
        params = contract.parameters or {}
        event_id = params.get("event_id")
        title = params.get("title", "Review")
        start_time = params.get("start_time", "2026-11-15T14:00:00Z")
        end_time = params.get("end_time", "2026-11-15T15:00:00Z")
        attendees = params.get("attendees", [])

        session = get_mock_session()
        try:
            existing = session.query(CalendarEventRecord).filter_by(event_id=event_id).first()
            if not existing:
                rec = CalendarEventRecord(
                    event_id=event_id,
                    title=title,
                    start_time=start_time,
                    end_time=end_time,
                    attendees=json.dumps(attendees),
                    location="Virtual / Zoom",
                    status="CONFIRMED"
                )
                session.add(rec)
                session.commit()
        finally:
            session.close()

    def probe_prior_state(self, contract: GoalContract) -> PriorStateProbeResult:
        """
        State-Aware Check: Queries CalDAV backend store to determine if this event
        has already been scheduled in a prior attempt.
        """
        params = contract.parameters or {}
        event_id = params.get("event_id")

        session = get_mock_session()
        try:
            rec = session.query(CalendarEventRecord).filter_by(event_id=event_id).first()
            if rec:
                return PriorStateProbeResult(
                    already_succeeded=True,
                    authoritative_source=f"CalDAV Store: calendar_event_records [EVT: {rec.event_id}]",
                    persisted_record={
                        "event_id": rec.event_id,
                        "title": rec.title,
                        "start_time": rec.start_time,
                        "end_time": rec.end_time,
                        "status": rec.status
                    },
                    probe_details="Prior attempt already scheduled event in CalDAV store. Re-scheduling avoided."
                )
            return PriorStateProbeResult(already_succeeded=False, authoritative_source="CalDAV Store", probe_details="Event not found in CalDAV store.")
        finally:
            session.close()

    def execute_t2_verification(self, contract: GoalContract, task: Task) -> Observation:
        """
        Authoritative T2 Independent Oracle: Reads back the real CalDAV record.
        Trust Level: T2.
        """
        params = contract.parameters or {}
        event_id = params.get("event_id")

        session = get_mock_session()
        try:
            rec = session.query(CalendarEventRecord).filter_by(event_id=event_id).first()
            if rec and rec.status == "CONFIRMED":
                return Observation(
                    observation_id=str(uuid.uuid4()),
                    task_id=task.task_id,
                    step_number=task.recovery_attempts + 1,
                    source=f"/api/v1/calendar/events/{rec.event_id}",
                    status_code=200,
                    extracted_data={
                        "found": True,
                        "status": rec.status,
                        "event_id": rec.event_id,
                        "title": rec.title,
                        "start_time": rec.start_time,
                        "end_time": rec.end_time
                    },
                    trust_level=TrustLevel.T2,
                    timestamp=datetime.now(timezone.utc)
                )
            else:
                return Observation(
                    observation_id=str(uuid.uuid4()),
                    task_id=task.task_id,
                    step_number=task.recovery_attempts + 1,
                    source=f"/api/v1/calendar/events/{event_id}",
                    status_code=404,
                    extracted_data={"found": False, "status": "NOT_FOUND"},
                    trust_level=TrustLevel.T2,
                    timestamp=datetime.now(timezone.utc)
                )
        finally:
            session.close()

    def execute_recovery_action(
        self,
        strategy: str,
        contract: GoalContract,
        attempt_index: int,
        fault_step: Optional[FaultStepPlan] = None
    ) -> WorkflowActionResult:
        if strategy == "HALT_UNRECOVERABLE":
            return WorkflowActionResult(
                success=False,
                status_code=422,
                client_signal="Scheduling Refused",
                error_message="Permanent calendar validation error: Autonomous retry halted.",
                attempt_index=attempt_index
            )
        return self.execute_action(attempt_index=attempt_index, contract=contract, fault_step=fault_step)
