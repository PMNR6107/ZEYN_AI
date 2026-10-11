"""
ZEYN_AI V0.2 Email Workflow Executor
Implements enterprise email dispatch (Vendor Notifications, Audit Dispatches, Receipts)
with deterministic fault injection, state-aware prior probing, and authoritative T2 mailbox verification.
Core Invariant: Action signal (SMTP 200 OK) != Outcome (Recipient Mailbox State).
"""

from datetime import datetime, timezone
import hashlib
import random
import string
from typing import Any, Dict, Optional
import uuid

from mock_env.database import AuditMailboxRecord, get_mock_session
from src.zeyn.intelligence.temporal_resolver import (
    resolve_temporal_phrase,
    substitute_temporal_phrases,
)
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


class EmailWorkflowExecutor(BaseWorkflowExecutor):
    """
    Email workflow handling vendor notifications, audit reports, and dispatch receipts.
    """

    def __init__(self, email_type: str = "VENDOR_NOTIFICATION_DISPATCH"):
        super().__init__(workflow_name=email_type, workflow_type="EMAIL")
        self.email_type = email_type

    def compile_contract(self, params: Dict[str, Any]) -> GoalContract:
        recipient = params.get("recipient", "vendor-audit@enterprise.corp")
        subject = params.get("subject", "Vendor Compliance Certification Confirmed")
        raw_body = params.get("body", "Your vendor profile compliance review has passed all tier audits.")
        body = substitute_temporal_phrases(raw_body)
        tracking_id = params.get("tracking_id", f"MSG-2026-{''.join(random.choices(string.ascii_uppercase + string.digits, k=6))}")

        success_condition = SuccessCondition(
            description=f"Email '{tracking_id}' exists in authoritative recipient audit mailbox with status DELIVERED.",
            verification_strategy=VerificationStrategy.INDEPENDENT_READ_BACK,
            required_trust_level=TrustLevel.T2,
            target_path=f"/api/v1/emails/{tracking_id}",
            expected_status_code=200,
            expected_field="status",
            expected_value="DELIVERED"
        )

        evidence_requirement = EvidenceRequirement(
            source_type="INDEPENDENT_READ_PATH",
            min_trust_level=TrustLevel.T2,
            target_field="status",
            expected_status="DELIVERED"
        )

        contract = GoalContract(
            raw_goal=f"Dispatch email to '{recipient}' (Subject: {subject}) and verify delivery in audit mailbox.",
            target_url="http://127.0.0.1:8000/api/v1/email/dispatch",
            risk_tier=RiskTier.MEDIUM,
            risk_policy=RiskPolicy(max_allowed_risk=RiskTier.HIGH, require_human_authorization_for_high_risk=False),
            constraints=ExecutionConstraints(timeout_seconds=30, max_steps=10, max_recovery_attempts=3),
            permissions=["email:send", "email:audit_read"],
            allowed_tools=["SEND_EMAIL", "MAILBOX_AUDIT_LOOKUP"],
            forbidden_actions=["delete_mailbox_records"],
            success_conditions=[success_condition],
            evidence_requirements=[evidence_requirement],
            workflow="EMAIL_DISPATCH",
            parameters={
                "recipient": recipient,
                "subject": subject,
                "body": body,
                "tracking_id": tracking_id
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
        recipient = params.get("recipient", "")

        # 1. Fault injection
        if fault_step:
            m_type = fault_step.mistake_type

            if m_type == MistakeType.TIMEOUT:
                return WorkflowActionResult(
                    success=False,
                    status_code=504,
                    client_signal="SMTP Gateway Timeout",
                    error_message="SMTP relay connection timed out after 30000ms: mx.enterprise.corp unreachable",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.EXECUTION
                )

            elif m_type == MistakeType.HTTP_500:
                return WorkflowActionResult(
                    success=False,
                    status_code=500,
                    client_signal="SMTP 550 Mailbox Service Error",
                    error_message="Upstream relay returned 550: Temporary mail queue lock contention",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.EXECUTION
                )

            elif m_type == MistakeType.INVALID_INPUT:
                return WorkflowActionResult(
                    success=False,
                    status_code=422,
                    client_signal="SMTP 501 Syntax Error in Email Address",
                    error_message=f"Validation error: Recipient address '{recipient}' is malformed",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.DATA
                )

            elif m_type == MistakeType.SESSION_EXPIRATION:
                return WorkflowActionResult(
                    success=False,
                    status_code=401,
                    client_signal="OAuth Token Expired / SMTP Auth Denied",
                    error_message="Mail server rejected credentials: OAuth bearer token expired",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.ENVIRONMENT
                )

            elif m_type == MistakeType.WORKER_CRASH:
                if fault_step.simulated_side_effect == "COMMIT_DB_BEFORE_CRASH":
                    self._deliver_to_mailbox(contract)
                return WorkflowActionResult(
                    success=False,
                    status_code=None,
                    client_signal="Process Abort / Connection Severed",
                    error_message="Email dispatch background thread crashed before receiving transport ACK",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.ENVIRONMENT
                )

            elif m_type == MistakeType.SILENT_FAILURE:
                # ADVERSARIAL DECEPTION: Action signal says 200 OK / "Queued Successfully", but mailbox is NOT written!
                return WorkflowActionResult(
                    success=True,
                    status_code=200,
                    client_signal="Client Banner: 'Message 250 OK - Queued for delivery'",
                    error_message=None,
                    extracted_data={"tracking_id": params.get("tracking_id"), "status": "QUEUED_OPTIMISTIC"},
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.STATE
                )

        # Nominal delivery
        self._deliver_to_mailbox(contract)
        return WorkflowActionResult(
            success=True,
            status_code=200,
            client_signal="Message delivered successfully to SMTP transport",
            error_message=None,
            extracted_data={"tracking_id": params.get("tracking_id"), "status": "DELIVERED"},
            attempt_index=attempt_index
        )

    def _deliver_to_mailbox(self, contract: GoalContract):
        params = contract.parameters or {}
        tracking_id = params.get("tracking_id")
        recipient = params.get("recipient", "vendor@corp.com")
        subject = params.get("subject", "Notice")
        body = params.get("body", "")
        checksum = hashlib.sha256(f"{tracking_id}:{recipient}:{subject}".encode()).hexdigest()

        session = get_mock_session()
        try:
            existing = session.query(AuditMailboxRecord).filter_by(message_id=tracking_id).first()
            if not existing:
                rec = AuditMailboxRecord(
                    message_id=tracking_id,
                    recipient=recipient,
                    sender="no-reply@enterprise.corp",
                    subject=subject,
                    body=body,
                    status="DELIVERED",
                    payload_checksum=checksum
                )
                session.add(rec)
                session.commit()
        finally:
            session.close()

    def probe_prior_state(self, contract: GoalContract) -> PriorStateProbeResult:
        """
        State-Aware Check: Queries recipient mailbox audit logs to verify if this message
        was already delivered in a previous attempt.
        """
        params = contract.parameters or {}
        tracking_id = params.get("tracking_id")
        recipient = params.get("recipient")

        session = get_mock_session()
        try:
            rec = session.query(AuditMailboxRecord).filter_by(message_id=tracking_id).first()
            if rec:
                return PriorStateProbeResult(
                    already_succeeded=True,
                    authoritative_source=f"Mailbox Store: audit_mailbox_records [MSG: {rec.message_id}]",
                    persisted_record={
                        "message_id": rec.message_id,
                        "recipient": rec.recipient,
                        "subject": rec.subject,
                        "status": rec.status,
                        "checksum": rec.payload_checksum
                    },
                    probe_details="Prior attempt already delivered email to mailbox store. Duplicate dispatch prevented."
                )
            return PriorStateProbeResult(already_succeeded=False, authoritative_source="Mailbox Store", probe_details="No message found in mailbox.")
        finally:
            session.close()

    def execute_t2_verification(self, contract: GoalContract, task: Task) -> Observation:
        """
        Authoritative T2 Independent Oracle: Reads back the real recipient mailbox audit record.
        Trust Level: T2.
        """
        params = contract.parameters or {}
        tracking_id = params.get("tracking_id")

        session = get_mock_session()
        try:
            rec = session.query(AuditMailboxRecord).filter_by(message_id=tracking_id).first()
            if rec and rec.status == "DELIVERED":
                return Observation(
                    observation_id=str(uuid.uuid4()),
                    task_id=task.task_id,
                    step_number=task.recovery_attempts + 1,
                    source=f"/api/v1/emails/{rec.message_id}",
                    status_code=200,
                    extracted_data={
                        "found": True,
                        "status": rec.status,
                        "message_id": rec.message_id,
                        "recipient": rec.recipient,
                        "subject": rec.subject,
                        "checksum": rec.payload_checksum
                    },
                    trust_level=TrustLevel.T2,
                    timestamp=datetime.now(timezone.utc)
                )
            else:
                return Observation(
                    observation_id=str(uuid.uuid4()),
                    task_id=task.task_id,
                    step_number=task.recovery_attempts + 1,
                    source=f"/api/v1/emails/{tracking_id}",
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
                client_signal="Dispatch Refused",
                error_message="Permanent data error in email payload: Autonomous retry halted.",
                attempt_index=attempt_index
            )
        return self.execute_action(attempt_index=attempt_index, contract=contract, fault_step=fault_step)
