"""
Verification Engine Focused Trust Tests (Week 4 Gate 3 & 6)
Explicitly tests Section 10E Trust Hierarchy:
- T0 (model self-report / assumption) -> CANNOT produce VERIFIED
- T1 (same-session visual confirmation banner / HTTP 200) -> CANNOT produce VERIFIED
- T2 (independent application state) -> CAN produce VERIFIED when success condition matches
- Evidence integrity: EvidenceRecord must reference actual T2 observation; no evidence manufactured for NOT_VERIFIED.
"""

import pytest
from sqlalchemy import text
from src.zeyn.contracts.compiler import GoalContractCompiler
from src.zeyn.core.db import get_engine, get_session
from src.zeyn.core.models import (
    EvidenceRecord,
    Observation,
    OutcomeType,
    Task,
    TaskState,
    TrustLevel,
)
from src.zeyn.verification.engine import VerificationEngine, VerificationResult


@pytest.fixture
def db_session():
    """Provides a native PostgreSQL session with a clean test task."""
    session = get_session()
    task = Task(
        goal_raw="Test verification trust levels",
        system_type="TEST",
        current_state=TaskState.VERIFYING
    )
    session.add(task)
    session.commit()
    yield session, task
    session.close()


def test_t0_self_report_cannot_produce_verified(db_session):
    """
    T0 (Model self-report / assumption) can NEVER produce VERIFIED.
    """
    session, task = db_session
    contract = GoalContractCompiler.compile_vendor_registration(
        company_name="T0 Test Corp",
        tax_id="11-223344",
        email="t0@test.com"
    )

    t0_obs = Observation(
        task_id=task.task_id,
        step_number=1,
        source="MODEL_GATEWAY:REASONING",
        status_code=None,
        dom_snapshot=None,
        extracted_data={"claim": "I have successfully registered the vendor."},
        trust_level=TrustLevel.T0  # Model self-declaration
    )
    session.add(t0_obs)
    session.commit()

    result = VerificationEngine.verify_outcome(
        contract=contract,
        task=task,
        observations=[t0_obs],
        session=session
    )

    assert result.is_verified is False
    assert result.outcome == OutcomeType.NOT_VERIFIED
    assert result.evidence_record_id is None
    assert "disqualified" in result.reason.lower() or "rejected" in result.reason.lower()

    # Verify zero EvidenceRecords manufactured in PostgreSQL
    evidence_count = session.query(EvidenceRecord).filter_by(task_id=task.task_id).count()
    assert evidence_count == 0


def test_t1_visual_confirmation_cannot_produce_verified(db_session):
    """
    T1 (Same-session visual confirmation banner / HTTP 200 from browser action)
    is WEAK and can NEVER alone be sufficient for VERIFIED.
    """
    session, task = db_session
    contract = GoalContractCompiler.compile_vendor_registration(
        company_name="T1 Test Corp",
        tax_id="22-334455",
        email="t1@test.com"
    )

    t1_obs = Observation(
        task_id=task.task_id,
        step_number=2,
        source="TOOL:CLICK",
        status_code=200,
        dom_snapshot="<div>Application Submitted Successfully! Reference: VND-2026-T1TEST</div>",
        extracted_data={"reference_id": "VND-2026-T1TEST", "banner": "Success"},
        trust_level=TrustLevel.T1  # Client DOM signal
    )
    session.add(t1_obs)
    session.commit()

    result = VerificationEngine.verify_outcome(
        contract=contract,
        task=task,
        observations=[t1_obs],
        session=session
    )

    assert result.is_verified is False
    assert result.outcome == OutcomeType.NOT_VERIFIED
    assert result.evidence_record_id is None
    assert "disqualified" in result.reason.lower() or "rejected" in result.reason.lower()

    # Verify zero EvidenceRecords manufactured in PostgreSQL
    evidence_count = session.query(EvidenceRecord).filter_by(task_id=task.task_id).count()
    assert evidence_count == 0


def test_t2_persisted_state_produces_verified_with_evidence(db_session):
    """
    T2 (Independent application read path) CAN produce VERIFIED
    when the authoritative state matches the success condition.
    Must produce an EvidenceRecord referencing the T2 observation.
    """
    session, task = db_session
    contract = GoalContractCompiler.compile_vendor_registration(
        company_name="T2 Test Corp",
        tax_id="33-445566",
        email="t2@test.com"
    )

    # 1. Add T1 action observation (insufficient alone)
    t1_obs = Observation(
        task_id=task.task_id,
        step_number=1,
        source="TOOL:CLICK",
        status_code=200,
        dom_snapshot="<div>Application Submitted Successfully! Reference: VND-2026-T2REAL</div>",
        extracted_data={"reference_id": "VND-2026-T2REAL"},
        trust_level=TrustLevel.T1
    )
    # 2. Add independent T2 read-path observation
    t2_obs = Observation(
        task_id=task.task_id,
        step_number=2,
        source="TOOL:STATUS_LOOKUP",
        status_code=200,
        dom_snapshot=None,
        extracted_data={
            "reference_id": "VND-2026-T2REAL",
            "status": "PENDING_REVIEW",
            "found": True,
            "company_name": "T2 Test Corp"
        },
        trust_level=TrustLevel.T2  # Independent application state read
    )
    session.add_all([t1_obs, t2_obs])
    session.commit()

    result = VerificationEngine.verify_outcome(
        contract=contract,
        task=task,
        observations=[t1_obs, t2_obs],
        session=session
    )

    assert result.is_verified is True
    assert result.outcome == OutcomeType.VERIFIED
    assert result.observation_id == t2_obs.observation_id
    assert result.trust_level == TrustLevel.T2
    assert result.evidence_record_id is not None

    # Verify EvidenceRecord in native PostgreSQL
    evidence = session.query(EvidenceRecord).filter_by(evidence_id=result.evidence_record_id).one()
    assert evidence.observation_id == t2_obs.observation_id
    assert evidence.trust_level == TrustLevel.T2
    assert evidence.is_valid is True
    assert "PENDING_REVIEW" in evidence.verified_claim


def test_t2_not_found_returns_not_verified_without_evidence(db_session):
    """
    When T2 lookup returns NOT_FOUND (404), verification must honestly report NOT_VERIFIED.
    No EvidenceRecord may be manufactured.
    """
    session, task = db_session
    contract = GoalContractCompiler.compile_vendor_registration(
        company_name="Phantom Corp",
        tax_id="44-556677",
        email="phantom@test.com"
    )

    t2_obs_not_found = Observation(
        task_id=task.task_id,
        step_number=2,
        source="TOOL:STATUS_LOOKUP",
        status_code=404,
        dom_snapshot=None,
        extracted_data={"reference_id": "VND-2026-GHOST", "status": "NOT_FOUND", "found": False},
        trust_level=TrustLevel.T2
    )
    session.add(t2_obs_not_found)
    session.commit()

    result = VerificationEngine.verify_outcome(
        contract=contract,
        task=task,
        observations=[t2_obs_not_found],
        session=session
    )

    assert result.is_verified is False
    assert result.outcome == OutcomeType.NOT_VERIFIED
    assert result.evidence_record_id is None

    # Ensure zero evidence records in PostgreSQL
    evidence_count = session.query(EvidenceRecord).filter_by(task_id=task.task_id).count()
    assert evidence_count == 0
