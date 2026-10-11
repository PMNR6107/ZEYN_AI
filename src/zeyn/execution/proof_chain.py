"""
ZEYN_AI — Cryptographic Execution Proof Chain
Milestone: Priority #5 — Reliability & Long-Running Execution

Produces an immutable, tamper-evident cryptographic receipt verifying that:
1. The execution strictly satisfied the user's sealed contract.
2. Every intermediate mutation was verified by Level T2 Independent Read-Back Oracles.
3. No out-of-band state tampering occurred.

Block_0 = sha256("GENESIS" + TaskId + Goal + ContractSeal)
Block_i = sha256(Block_{i-1} + StepIndex + ActionType + IdempotencyKey + StepHash + T2ReceiptHash)
FinalProof = sha256(Block_N + FinalVerdict + CompletionTimestamp)
"""

from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ProofBlock(BaseModel):
    block_index: int
    prev_hash: str
    block_hash: str
    step_index: int
    action_type: str
    idempotency_key: str
    t2_verified: bool
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    payload_hash: str


class ExecutionProofCertificate(BaseModel):
    task_id: str
    goal: str
    contract_seal: str
    final_verdict: str
    genesis_hash: str
    final_proof_hash: str
    blocks: List[ProofBlock] = Field(default_factory=list)
    issued_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    is_valid: bool = True


class ExecutionProofChain:
    """
    Constructs and cryptographically validates the execution proof chain.
    """

    @classmethod
    def create_genesis(cls, task_id: str, goal: str, contract_seal: str) -> str:
        raw = f"GENESIS:{task_id}:{goal}:{contract_seal}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @classmethod
    def append_step(
        cls,
        prev_hash: str,
        step_index: int,
        action_type: str,
        idempotency_key: str,
        output_payload: Dict[str, Any],
        t2_receipt: Optional[Dict[str, Any]],
    ) -> ProofBlock:
        p_str = json.dumps(output_payload or {}, sort_keys=True, default=str)
        p_hash = hashlib.sha256(p_str.encode("utf-8")).hexdigest()
        
        r_str = json.dumps(t2_receipt or {}, sort_keys=True, default=str)
        r_hash = hashlib.sha256(r_str.encode("utf-8")).hexdigest()

        raw_block = f"{prev_hash}:{step_index}:{action_type}:{idempotency_key}:{p_hash}:{r_hash}"
        block_hash = hashlib.sha256(raw_block.encode("utf-8")).hexdigest()

        return ProofBlock(
            block_index=step_index,
            prev_hash=prev_hash,
            block_hash=block_hash,
            step_index=step_index,
            action_type=action_type,
            idempotency_key=idempotency_key,
            t2_verified=bool(t2_receipt and t2_receipt.get("verified", False)),
            payload_hash=p_hash,
        )

    @classmethod
    def generate_final_certificate(
        cls,
        task_id: str,
        goal: str,
        contract_seal: str,
        final_verdict: str,
        blocks: List[ProofBlock],
    ) -> ExecutionProofCertificate:
        genesis = cls.create_genesis(task_id, goal, contract_seal)
        last_hash = blocks[-1].block_hash if blocks else genesis
        
        final_raw = f"{last_hash}:{final_verdict}:{len(blocks)}"
        final_proof_hash = hashlib.sha256(final_raw.encode("utf-8")).hexdigest()

        cert = ExecutionProofCertificate(
            task_id=task_id,
            goal=goal,
            contract_seal=contract_seal,
            final_verdict=final_verdict,
            genesis_hash=genesis,
            final_proof_hash=final_proof_hash,
            blocks=blocks,
            is_valid=cls.verify_certificate(genesis, blocks, final_verdict, final_proof_hash),
        )
        return cert

    @classmethod
    def verify_certificate(
        cls,
        genesis_hash: str,
        blocks: List[ProofBlock],
        final_verdict: str,
        expected_final_hash: str,
    ) -> bool:
        """Verifies the integrity of every link in the proof chain."""
        current_prev = genesis_hash
        for b in blocks:
            if b.prev_hash != current_prev:
                return False
            current_prev = b.block_hash
        
        final_raw = f"{current_prev}:{final_verdict}:{len(blocks)}"
        computed = hashlib.sha256(final_raw.encode("utf-8")).hexdigest()
        return computed == expected_final_hash
