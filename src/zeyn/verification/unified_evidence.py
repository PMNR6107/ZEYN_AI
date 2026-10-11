"""
ZEYN_AI — Unified Evidence Chain (Phase 9)
Constructs an immutable, cryptographically chained evidence stream for single
and multi-workflow executions:
GOAL -> CONTRACT -> PLAN -> ACTION_1 -> OBSERVATION_1 -> VERIFICATION_1 -> ACTION_2 -> ... -> FINAL PROOF
Guarantees that final claims are based on verified state (Level T2), never model confidence.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field as PydanticField


class EvidenceNodeType(str, Enum):
    GOAL = "GOAL"
    CONTRACT = "CONTRACT"
    PLAN = "PLAN"
    ACTION = "ACTION"
    OBSERVATION = "OBSERVATION"
    VERIFICATION = "VERIFICATION"
    FINAL_PROOF = "FINAL_PROOF"


class EvidenceNode(BaseModel):
    node_id: str
    node_type: EvidenceNodeType
    workflow: str  # "CALENDAR", "GMAIL", "DRIVE", "SYSTEM"
    step_index: int
    payload: Dict[str, Any]
    parent_hash: str = ""
    node_hash: str = ""
    timestamp_utc: str = PydanticField(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class UnifiedEvidenceChain(BaseModel):
    """
    Immutable chained ledger connecting Goal to Final Proof.
    Hash chain: H_i = SHA256(H_{i-1} || Node_Type || Payload)
    """
    chain_id: str
    goal_id: str
    nodes: List[EvidenceNode] = PydanticField(default_factory=list)
    root_proof_hash: str = ""
    is_fully_verified: bool = False
    verdict: str = "PENDING"
    discrepancies: List[str] = PydanticField(default_factory=list)

    def add_node(
        self,
        node_type: EvidenceNodeType,
        workflow: str,
        step_index: int,
        payload: Dict[str, Any],
    ) -> EvidenceNode:
        parent_hash = self.nodes[-1].node_hash if self.nodes else "0" * 64
        serialized = json.dumps(payload, sort_keys=True, default=str)
        raw = f"{parent_hash}:{node_type.value}:{workflow}:{step_index}:{serialized}"
        node_hash = hashlib.sha256(raw.encode()).hexdigest()

        node = EvidenceNode(
            node_id=f"node_{len(self.nodes) + 1}",
            node_type=node_type,
            workflow=workflow,
            step_index=step_index,
            payload=payload,
            parent_hash=parent_hash,
            node_hash=node_hash,
        )
        self.nodes.append(node)
        self.root_proof_hash = node_hash
        return node

    def record_goal(self, raw_goal: str, user_email: str) -> EvidenceNode:
        return self.add_node(
            EvidenceNodeType.GOAL,
            "SYSTEM",
            0,
            {"raw_goal": raw_goal, "user_email": user_email},
        )

    def record_contract(self, seal_id: str, parameters: Dict[str, Any]) -> EvidenceNode:
        return self.add_node(
            EvidenceNodeType.CONTRACT,
            "SYSTEM",
            0,
            {"seal_id": seal_id, "parameters": parameters},
        )

    def record_plan(self, workflow_type: str, stages: List[Dict[str, Any]]) -> EvidenceNode:
        return self.add_node(
            EvidenceNodeType.PLAN,
            workflow_type,
            0,
            {"workflow_type": workflow_type, "stages": stages},
        )

    def record_action(self, workflow: str, step_index: int, action: str, params: Dict[str, Any]) -> EvidenceNode:
        return self.add_node(
            EvidenceNodeType.ACTION,
            workflow,
            step_index,
            {"action": action, "params": params},
        )

    def record_observation(self, workflow: str, step_index: int, observation: Dict[str, Any]) -> EvidenceNode:
        return self.add_node(
            EvidenceNodeType.OBSERVATION,
            workflow,
            step_index,
            {"observation": observation},
        )

    def record_verification(
        self,
        workflow: str,
        step_index: int,
        verified: bool,
        oracle_type: str,
        proof_data: Dict[str, Any],
    ) -> EvidenceNode:
        if not verified:
            self.discrepancies.append(f"Step {step_index} ({workflow}) failed T2 verification.")
        return self.add_node(
            EvidenceNodeType.VERIFICATION,
            workflow,
            step_index,
            {
                "verified": verified,
                "oracle_type": oracle_type,
                "proof_data": proof_data,
            },
        )

    def seal_final_proof(self, overall_success: bool, verdict: str) -> EvidenceNode:
        self.is_fully_verified = overall_success and (len(self.discrepancies) == 0)
        self.verdict = verdict
        return self.add_node(
            EvidenceNodeType.FINAL_PROOF,
            "SYSTEM",
            len(self.nodes),
            {
                "overall_success": overall_success,
                "verdict": verdict,
                "discrepancies": self.discrepancies,
                "is_fully_verified": self.is_fully_verified,
            },
        )

    def verify_integrity(self) -> bool:
        """Verifies mathematical integrity of the hash chain from node 0 to N."""
        if not self.nodes:
            return True
        parent = "0" * 64
        for node in self.nodes:
            if node.parent_hash != parent:
                return False
            serialized = json.dumps(node.payload, sort_keys=True, default=str)
            raw = f"{parent}:{node.node_type.value}:{node.workflow}:{node.step_index}:{serialized}"
            expected_hash = hashlib.sha256(raw.encode()).hexdigest()
            if node.node_hash != expected_hash:
                return False
            parent = node.node_hash
        return True
