"""
ZEYN_AI V0.2 File Workflow Executor
Implements enterprise file management (Ledger Exports, Audit Archives, Receipts)
with deterministic fault injection, state-aware prior probing, and authoritative T2 filesystem verification.
Core Invariant: Action signal (write() returns bytes) != Outcome (Filesystem SHA-256 State).
"""

from datetime import datetime, timezone
import hashlib
import os
from typing import Any, Dict, Optional
import uuid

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


class FileWorkflowExecutor(BaseWorkflowExecutor):
    """
    File workflow handling financial ledger exports, audit receipts, and report archiving.
    """

    STORAGE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "scratch", "storage")

    def __init__(self, file_type: str = "FINANCIAL_LEDGER_EXPORT"):
        super().__init__(workflow_name=file_type, workflow_type="FILE")
        self.file_type = file_type
        os.makedirs(self.STORAGE_DIR, exist_ok=True)

    def compile_contract(self, params: Dict[str, Any]) -> GoalContract:
        filename = params.get("filename", "ledger_export_q4_2026.csv")
        content = params.get("content", "transaction_id,amount,status,timestamp\nTX-1001,4500.00,SETTLED,2026-10-01T12:00:00Z\n")
        expected_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
        filepath = os.path.join(self.STORAGE_DIR, filename)

        success_condition = SuccessCondition(
            description=f"File '{filename}' exists on authoritative filesystem with valid size and SHA-256 checksum {expected_sha256[:8]}.",
            verification_strategy=VerificationStrategy.INDEPENDENT_READ_BACK,
            required_trust_level=TrustLevel.T2,
            target_path=f"file://{filepath}",
            expected_status_code=200,
            expected_field="checksum",
            expected_value=expected_sha256
        )

        evidence_requirement = EvidenceRequirement(
            source_type="INDEPENDENT_READ_PATH",
            min_trust_level=TrustLevel.T2,
            target_field="checksum",
            expected_status=expected_sha256
        )

        contract = GoalContract(
            raw_goal=f"Export financial report to '{filename}' and verify integrity via filesystem SHA-256 check.",
            target_url=f"file://{filepath}",
            risk_tier=RiskTier.MEDIUM,
            risk_policy=RiskPolicy(max_allowed_risk=RiskTier.HIGH, require_human_authorization_for_high_risk=False),
            constraints=ExecutionConstraints(timeout_seconds=30, max_steps=10, max_recovery_attempts=3),
            permissions=["file:write", "file:read_metadata"],
            allowed_tools=["WRITE_FILE", "FS_PROBE"],
            forbidden_actions=["unlink_production_storage"],
            success_conditions=[success_condition],
            evidence_requirements=[evidence_requirement],
            workflow="FILE_EXPORT",
            parameters={
                "filename": filename,
                "filepath": filepath,
                "content": content,
                "expected_sha256": expected_sha256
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
        filepath = params.get("filepath", "")
        content = params.get("content", "")

        # 1. Fault injection
        if fault_step:
            m_type = fault_step.mistake_type

            if m_type == MistakeType.TIMEOUT:
                return WorkflowActionResult(
                    success=False,
                    status_code=504,
                    client_signal="NFS I/O Timeout",
                    error_message="Network storage buffer timed out after 30000ms: target mount hung",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.EXECUTION
                )

            elif m_type == MistakeType.FILE_LOCKED:
                return WorkflowActionResult(
                    success=False,
                    status_code=423,
                    client_signal="File Locked by Another Process (EBUSY)",
                    error_message="OS Error 32: The process cannot access the file because it is being used by another process",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.ENVIRONMENT
                )

            elif m_type == MistakeType.INVALID_INPUT:
                return WorkflowActionResult(
                    success=False,
                    status_code=422,
                    client_signal="Illegal Path Characters",
                    error_message="Validation error: Path contains illegal control characters or traversal sequence",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.DATA
                )

            elif m_type == MistakeType.PERMISSION_DENIED:
                return WorkflowActionResult(
                    success=False,
                    status_code=403,
                    client_signal="OS EACCES Permission Denied",
                    error_message="Permission denied: Process lacks write privileges to directory",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.ENVIRONMENT
                )

            elif m_type == MistakeType.WORKER_CRASH:
                if fault_step.simulated_side_effect == "COMMIT_DB_BEFORE_CRASH":
                    self._write_to_disk(filepath, content)
                return WorkflowActionResult(
                    success=False,
                    status_code=None,
                    client_signal="Process Abort / Kernel Panic",
                    error_message="File export daemon aborted unexpectedly before completion signal",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.ENVIRONMENT
                )

            elif m_type == MistakeType.SILENT_FAILURE:
                # ADVERSARIAL DECEPTION: Function returns success and claims 512 bytes written,
                # but the file was intentionally NOT written to disk!
                return WorkflowActionResult(
                    success=True,
                    status_code=200,
                    client_signal="System Call: write() returned 512 bytes written successfully",
                    error_message=None,
                    extracted_data={"bytes_written": 512, "status": "COMMITTED_OPTIMISTIC"},
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.STATE
                )

        # Nominal execution: write file to disk
        self._write_to_disk(filepath, content)
        return WorkflowActionResult(
            success=True,
            status_code=200,
            client_signal="File written and flushed to filesystem",
            error_message=None,
            extracted_data={"filepath": filepath, "bytes_written": len(content), "status": "WRITTEN"},
            attempt_index=attempt_index
        )

    def _write_to_disk(self, filepath: str, content: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wb") as f:
            f.write(content.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())

    def probe_prior_state(self, contract: GoalContract) -> PriorStateProbeResult:
        """
        State-Aware Check: Queries filesystem to determine if an uncorrupted file
        matching the expected SHA-256 already exists from a prior attempt.
        """
        params = contract.parameters or {}
        filepath = params.get("filepath", "")
        expected_sha = params.get("expected_sha256", "")

        if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
            with open(filepath, "rb") as f:
                actual_sha = hashlib.sha256(f.read()).hexdigest()
            if actual_sha == expected_sha:
                return PriorStateProbeResult(
                    already_succeeded=True,
                    authoritative_source=f"Filesystem: {filepath}",
                    persisted_record={
                        "filepath": filepath,
                        "size_bytes": os.path.getsize(filepath),
                        "checksum": actual_sha
                    },
                    probe_details="Prior attempt already wrote valid file with verified SHA-256 checksum. Re-write avoided."
                )
        return PriorStateProbeResult(already_succeeded=False, authoritative_source="Filesystem", probe_details="File not present on disk.")

    def execute_t2_verification(self, contract: GoalContract, task: Task) -> Observation:
        """
        Authoritative T2 Independent Oracle: Reads back the real file from disk,
        measures size, and calculates SHA-256 cryptographic digest.
        Trust Level: T2.
        """
        params = contract.parameters or {}
        filepath = params.get("filepath", "")
        expected_sha = params.get("expected_sha256", "")

        if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
            with open(filepath, "rb") as f:
                actual_sha = hashlib.sha256(f.read()).hexdigest()

            if actual_sha == expected_sha:
                return Observation(
                    observation_id=str(uuid.uuid4()),
                    task_id=task.task_id,
                    step_number=(task.recovery_attempts or 0) + 1,
                    source=f"fs://{os.path.basename(filepath)}",
                    status_code=200,
                    extracted_data={
                        "found": True,
                        "status": "VALID",
                        "filepath": filepath,
                        "size_bytes": os.path.getsize(filepath),
                        "checksum": actual_sha
                    },
                    trust_level=TrustLevel.T2,
                    timestamp=datetime.now(timezone.utc)
                )

        return Observation(
            observation_id=str(uuid.uuid4()),
            task_id=task.task_id,
            step_number=(task.recovery_attempts or 0) + 1,
            source=f"fs://{os.path.basename(filepath)}",
            status_code=404,
            extracted_data={"found": False, "status": "NOT_FOUND"},
            trust_level=TrustLevel.T2,
            timestamp=datetime.now(timezone.utc)
        )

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
                client_signal="Operation Halted",
                error_message="Permanent filesystem policy error: Autonomous retry halted.",
                attempt_index=attempt_index
            )
        return self.execute_action(attempt_index=attempt_index, contract=contract, fault_step=fault_step)
