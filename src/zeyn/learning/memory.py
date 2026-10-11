"""
ZEYN_AI V0.4 Experience Memory Store
Manages persistent storage, snapshot versioning, and frozen evaluation enforcement
for learning-assisted recovery.

Invariants:
1. Stored in dedicated table (zeyn_experience_memory).
2. Action result is strictly separated from verified outcome.
3. Context fingerprint is strictly (workflow, fault_mode, layout_variant). No instance IDs.
4. During frozen evaluation pass (Stage 2), Experience Memory is strictly read-only.
   Write attempts are rejected or error-logged.
"""

from datetime import datetime, timezone
import json
import os
from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy.orm import Session

from src.zeyn.core.db import get_engine, init_db
from src.zeyn.learning.models import ExperienceRecord


class ExperienceMemoryStore:
    """
    Manages persistent experience records in PostgreSQL with snapshot freezing
    and strict read-only enforcement during benchmark evaluation passes.
    """

    def __init__(self, session_factory=None, is_frozen: bool = False, active_snapshot_id: Optional[str] = None):
        self._SessionFactory = session_factory or init_db()
        self.is_frozen = is_frozen
        self.active_snapshot_id = active_snapshot_id
        self._in_memory_snapshot_cache: Optional[List[Dict[str, Any]]] = None

    @staticmethod
    def compute_context_fingerprint(workflow: str, fault_mode: str, layout_variant: str = "default") -> str:
        """
        Computes the canonical context fingerprint tuple:
          (workflow, fault_mode, layout_variant)
        
        Strict constraint (Section 4.3):
        Must NOT include employee_id, task_id, or any instance-specific identifier.
        """
        # Defensive check against passing instance IDs
        for val in [workflow, fault_mode, layout_variant]:
            val_lower = str(val).lower()
            if any(forbidden in val_lower for forbidden in ["emp_", "task_", "seed_", "trial_"]):
                raise ValueError(
                    f"Forbidden instance identifier detected in context fingerprint component: '{val}'. "
                    f"Fingerprints must strictly use (workflow, fault_mode, layout_variant) to avoid cross-trial leakage."
                )

        clean_wf = str(workflow).strip().upper()
        clean_fm = str(fault_mode).strip().upper()
        clean_lv = str(layout_variant).strip().lower()
        return f"{clean_wf}::{clean_fm}::{clean_lv}"

    def set_frozen(self, frozen: bool, snapshot_id: Optional[str] = None):
        """Toggles frozen evaluation mode."""
        self.is_frozen = frozen
        if snapshot_id:
            self.active_snapshot_id = snapshot_id

    def record_experience(
        self,
        model_id: str,
        workflow: str,
        fault_mode: str,
        failed_action: str,
        recovery_strategy: str,
        attempt_number: int,
        outcome: str,
        verification_result: str,
        task_id: str,
        layout_variant: str = "default",
        snapshot_id: Optional[str] = None,
        metadata_payload: Optional[Dict[str, Any]] = None
    ) -> Optional[ExperienceRecord]:
        """
        Records a recovery experience into persistent storage.
        
        Section 8 & 13 Test 9:
        During a frozen evaluation pass, Experience Memory is strictly READ-ONLY.
        Any write attempt is rejected with an error.
        """
        if self.is_frozen:
            raise PermissionError(
                f"[ExperienceMemoryStore] Frozen Evaluation Violation: Attempted to write experience during "
                f"a frozen evaluation pass (snapshot_id='{self.active_snapshot_id}'). "
                f"Experience Memory must remain strictly read-only to preserve the IID assumption."
            )

        fingerprint = self.compute_context_fingerprint(workflow, fault_mode, layout_variant)
        
        # Invariant check: outcome (tool result) vs verification_result (T2 result)
        clean_outcome = str(outcome).strip().upper()
        clean_ver = str(verification_result).strip().upper()
        if clean_ver not in ["VERIFIED", "UNVERIFIED"]:
            raise ValueError(f"Invalid verification_result: '{verification_result}'. Must be 'VERIFIED' or 'UNVERIFIED'.")

        session: Session = self._SessionFactory()
        try:
            record = ExperienceRecord(
                model_id=str(model_id).strip(),
                workflow=str(workflow).strip().upper(),
                fault_mode=str(fault_mode).strip().upper(),
                failed_action=str(failed_action).strip(),
                recovery_strategy=str(recovery_strategy).strip().upper(),
                attempt_number=int(attempt_number),
                outcome=clean_outcome,
                verification_result=clean_ver,
                task_id=str(task_id).strip(),
                context_fingerprint=fingerprint,
                experience_memory_snapshot_id=snapshot_id or self.active_snapshot_id,
                metadata_payload=metadata_payload or {}
            )
            session.add(record)
            session.commit()
            session.refresh(record)
            return record
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    def get_experiences_for_context(
        self,
        context_fingerprint: str,
        model_id: str,
        snapshot_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieves verified historical recovery experiences for a given context fingerprint.
        Enforces Model Isolation (Section 5): Only retrieves experiences matching the exact model_id.
        """
        # If in frozen mode with a preloaded memory snapshot, read from cache for speed and reproducibility
        if self._in_memory_snapshot_cache is not None:
            return [
                rec for rec in self._in_memory_snapshot_cache
                if rec["context_fingerprint"] == context_fingerprint
                and rec["model_id"] == model_id
                and (snapshot_id is None or rec.get("experience_memory_snapshot_id") == snapshot_id)
            ]

        session: Session = self._SessionFactory()
        try:
            query = session.query(ExperienceRecord).filter(
                ExperienceRecord.context_fingerprint == context_fingerprint,
                ExperienceRecord.model_id == model_id
            )
            if snapshot_id:
                query = query.filter(ExperienceRecord.experience_memory_snapshot_id == snapshot_id)

            records = query.all()
            return [r.to_dict() for r in records]
        finally:
            session.close()

    def create_snapshot(self, snapshot_id: str, export_filepath: Optional[str] = None) -> str:
        """
        Exports all current experience records for a snapshot into a frozen JSON artifact.
        Section 4.4: A System D result is not reproducible unless the exact snapshot is versioned.
        """
        session: Session = self._SessionFactory()
        try:
            records = session.query(ExperienceRecord).all()
            data = [r.to_dict() for r in records]
            
            if not export_filepath:
                export_filepath = os.path.join("benchmark", "results", f"experience_snapshot_{snapshot_id}.json")
            
            os.makedirs(os.path.dirname(export_filepath), exist_ok=True)
            with open(export_filepath, "w", encoding="utf-8") as f:
                json.dump({
                    "snapshot_id": snapshot_id,
                    "exported_at": datetime.now(timezone.utc).isoformat(),
                    "total_records": len(data),
                    "records": data
                }, f, indent=2)
            
            return export_filepath
        finally:
            session.close()

    def load_snapshot_from_file(self, filepath: str) -> List[Dict[str, Any]]:
        """
        Loads a frozen Experience Memory snapshot from a JSON artifact and pins it in memory
        for evaluation passes.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Snapshot file not found: {filepath}")
        
        with open(filepath, "r", encoding="utf-8") as f:
            payload = json.load(f)

        records = payload.get("records", [])
        self._in_memory_snapshot_cache = records
        self.active_snapshot_id = payload.get("snapshot_id")
        self.is_frozen = True
        return records
