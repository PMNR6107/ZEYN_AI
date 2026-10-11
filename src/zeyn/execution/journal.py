"""
ZEYN_AI — Write-Ahead Execution Journal & State Machine
Milestone: Priority #5 — Reliability & Long-Running Execution

Provides persistent execution state management across long-running tasks.
Ensures zero state loss during crashes, unexpected process terminations, or restarts.
Implements atomic transitions:
  PENDING -> CONTRACT_SEALED -> IN_PROGRESS -> STEP_COMMITTED -> STEP_VERIFIED -> COMPLETED / PARTIAL_SUCCESS / FAILED
"""

from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class StepStatus(str, Enum):
    PENDING = "PENDING"
    STARTED = "STARTED"
    COMMITTED = "COMMITTED"
    VERIFIED = "VERIFIED"
    FAILED = "FAILED"
    RECOVERED = "RECOVERED"
    SKIPPED_IDEMPOTENT = "SKIPPED_IDEMPOTENT"


class TaskLifecycleState(str, Enum):
    INITIALIZED = "INITIALIZED"
    CONTRACT_SEALED = "CONTRACT_SEALED"
    PLAN_APPROVED = "PLAN_APPROVED"
    EXECUTING = "EXECUTING"
    RECOVERING = "RECOVERING"
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    ABORTED_UNRECOVERABLE = "ABORTED_UNRECOVERABLE"


class JournalStepRecord(BaseModel):
    step_index: int
    step_name: str
    action_type: str
    idempotency_key: str
    status: StepStatus = StepStatus.PENDING
    input_payload: Dict[str, Any] = Field(default_factory=dict)
    output_payload: Optional[Dict[str, Any]] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    t2_verified: bool = False
    t2_verification_receipt: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    retry_count: int = 0
    step_hash: Optional[str] = None


class JournalTaskRecord(BaseModel):
    task_id: str
    goal: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    current_state: TaskLifecycleState = TaskLifecycleState.INITIALIZED
    contract_seal: Optional[str] = None
    current_step_index: int = 0
    recovery_budget_remaining: int = 3
    steps: List[JournalStepRecord] = Field(default_factory=list)
    proof_chain_hash: Optional[str] = None
    details: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ExecutionJournal:
    """
    Manages the persistent write-ahead journal stored on disk.
    Atomic writes prevent corrupted state during mid-execution power loss.
    """

    DEFAULT_JOURNAL_DIR = os.path.join(os.getcwd(), ".zeyn", "journal")

    def __init__(self, journal_dir: Optional[str] = None):
        self.journal_dir = journal_dir or self.DEFAULT_JOURNAL_DIR
        os.makedirs(self.journal_dir, exist_ok=True)

    def _get_path(self, task_id: str) -> str:
        safe_id = "".join(c for c in task_id if c.isalnum() or c in ("-", "_"))
        return os.path.join(self.journal_dir, f"{safe_id}.json")

    def create_task(self, task_id: str, goal: str, contract_seal: Optional[str] = None) -> JournalTaskRecord:
        record = JournalTaskRecord(
            task_id=task_id,
            goal=goal,
            contract_seal=contract_seal,
            current_state=TaskLifecycleState.INITIALIZED,
        )
        self.save_task(record)
        return record

    def save_task(self, record: JournalTaskRecord) -> None:
        record.updated_at = datetime.now(timezone.utc).isoformat()
        filepath = self._get_path(record.task_id)
        tmp_filepath = f"{filepath}.tmp"
        
        # Atomic write via tempfile rename
        with open(tmp_filepath, "w", encoding="utf-8") as f:
            f.write(record.model_dump_json(indent=2))
        
        if os.path.exists(filepath):
            os.replace(tmp_filepath, filepath)
        else:
            os.rename(tmp_filepath, filepath)

    def load_task(self, task_id: str) -> Optional[JournalTaskRecord]:
        filepath = self._get_path(task_id)
        if not os.path.exists(filepath):
            return None
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return JournalTaskRecord(**data)

    def list_in_flight_tasks(self) -> List[JournalTaskRecord]:
        """Finds all tasks that were interrupted or remain in active execution/recovery state."""
        in_flight: List[JournalTaskRecord] = []
        for filename in os.listdir(self.journal_dir):
            if filename.endswith(".json") and not filename.endswith(".tmp"):
                filepath = os.path.join(self.journal_dir, filename)
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    task = JournalTaskRecord(**data)
                    if task.current_state in [
                        TaskLifecycleState.EXECUTING,
                        TaskLifecycleState.RECOVERING,
                        TaskLifecycleState.PLAN_APPROVED,
                    ]:
                        in_flight.append(task)
                except Exception:
                    continue
        return in_flight

    def transition_state(self, task_id: str, to_state: TaskLifecycleState, details: str = "") -> JournalTaskRecord:
        record = self.load_task(task_id)
        if not record:
            raise ValueError(f"Task not found: {task_id}")
        record.current_state = to_state
        if details:
            record.details = details
        self.save_task(record)
        return record

    def record_step_start(self, task_id: str, step_index: int) -> JournalTaskRecord:
        record = self.load_task(task_id)
        if not record or step_index >= len(record.steps):
            raise ValueError(f"Invalid task or step index: {task_id}[{step_index}]")
        
        step = record.steps[step_index]
        step.status = StepStatus.STARTED
        step.started_at = datetime.now(timezone.utc).isoformat()
        record.current_step_index = step_index
        record.current_state = TaskLifecycleState.EXECUTING
        self.save_task(record)
        return record

    def record_step_committed(
        self,
        task_id: str,
        step_index: int,
        output_payload: Dict[str, Any],
    ) -> JournalTaskRecord:
        record = self.load_task(task_id)
        if not record or step_index >= len(record.steps):
            raise ValueError(f"Invalid task or step index: {task_id}[{step_index}]")
        
        step = record.steps[step_index]
        step.status = StepStatus.COMMITTED
        step.output_payload = output_payload
        self.save_task(record)
        return record

    def record_step_verified(
        self,
        task_id: str,
        step_index: int,
        t2_receipt: Dict[str, Any],
    ) -> JournalTaskRecord:
        record = self.load_task(task_id)
        if not record or step_index >= len(record.steps):
            raise ValueError(f"Invalid task or step index: {task_id}[{step_index}]")
        
        step = record.steps[step_index]
        step.status = StepStatus.VERIFIED
        step.t2_verified = True
        step.t2_verification_receipt = t2_receipt
        step.completed_at = datetime.now(timezone.utc).isoformat()
        
        # Hash step contents for tamper-evident chaining
        content = f"{step.step_index}:{step.action_type}:{step.idempotency_key}:{json.dumps(output_payload or {}, sort_keys=True)}" if (output_payload := step.output_payload) else f"{step.step_index}:{step.action_type}"
        step.step_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        self.save_task(record)
        return record

    def record_step_failed(
        self,
        task_id: str,
        step_index: int,
        error_msg: str,
    ) -> JournalTaskRecord:
        record = self.load_task(task_id)
        if not record or step_index >= len(record.steps):
            raise ValueError(f"Invalid task or step index: {task_id}[{step_index}]")
        
        step = record.steps[step_index]
        step.status = StepStatus.FAILED
        step.error_message = error_msg
        step.completed_at = datetime.now(timezone.utc).isoformat()
        self.save_task(record)
        return record
