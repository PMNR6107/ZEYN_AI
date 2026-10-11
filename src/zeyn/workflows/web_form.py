"""
ZEYN_AI V0.2 Web Form Workflow Executor
Implements enterprise form submission (Employee Profile Update / Vendor Registration)
with deterministic fault injection, state-aware prior probing, and authoritative T2 database verification.
"""

from datetime import datetime, timezone
import random
import string
from typing import Any, Dict, Optional
import uuid

from mock_env.database import (
    EmployeeProfileUpdate,
    VendorApplication,
    get_mock_session,
)
from src.zeyn.contracts.compiler import GoalContractCompiler
from src.zeyn.contracts.schema import GoalContract
from src.zeyn.core.models import Observation, Task, TrustLevel
from src.zeyn.taxonomy.composition import FaultStepPlan
from src.zeyn.taxonomy.failure_types import FailureCategory, MistakeType
from src.zeyn.workflows.base import (
    BaseWorkflowExecutor,
    PriorStateProbeResult,
    WorkflowActionResult,
)


class WebFormWorkflowExecutor(BaseWorkflowExecutor):
    """
    Web Form workflow handling HR employee profile updates and vendor registrations.
    """

    def __init__(self, form_type: str = "EMPLOYEE_PROFILE_UPDATE"):
        super().__init__(workflow_name=form_type, workflow_type="WEB_FORM")
        self.form_type = form_type

    def compile_contract(self, params: Dict[str, Any]) -> GoalContract:
        if self.form_type == "EMPLOYEE_PROFILE_UPDATE":
            emp_id = params.get("employee_id", 1001)
            dept = params.get("department", "Engineering")
            eff_date = params.get("effective_date", "2026-11-01")
            mgr_email = params.get("manager_email", "dept_mgr@enterprise.corp")
            notes = params.get("notes", "Annual organizational review")
            return GoalContractCompiler.compile_employee_profile_update(
                employee_id=emp_id,
                department=dept,
                effective_date=eff_date,
                manager_email=mgr_email,
                notes=notes
            )
        elif self.form_type == "VENDOR_REGISTRATION":
            company = params.get("company_name", "Apex Global Solutions")
            tax_id = params.get("tax_id", "11-9876543")
            email = params.get("email", "contact@apexglobal.com")
            tier = params.get("service_tier", "STRATEGIC")
            return GoalContractCompiler.compile_vendor_registration(
                company_name=company,
                tax_id=tax_id,
                email=email,
                service_tier=tier
            )
        elif self.form_type == "VENDOR_CANCELLATION":
            ref_id = params.get("reference_id", "VND-2026-DEMO01")
            reason = params.get("reason", "Vendor restructuring")
            return GoalContractCompiler.compile_vendor_cancellation(
                reference_id=ref_id,
                reason=reason
            )
        else:
            raise ValueError(f"Unsupported web form type: {self.form_type}")

    def execute_action(
        self,
        attempt_index: int,
        contract: GoalContract,
        fault_step: Optional[FaultStepPlan] = None
    ) -> WorkflowActionResult:
        params = contract.parameters or {}

        # 1. Check if fault injected on this attempt
        if fault_step:
            m_type = fault_step.mistake_type

            if m_type == MistakeType.TIMEOUT:
                return WorkflowActionResult(
                    success=False,
                    status_code=504,
                    client_signal="Gateway Timeout (504)",
                    error_message="Network or server navigation timeout: Target endpoint failed to respond within 30000ms",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.EXECUTION
                )

            elif m_type in [MistakeType.LAYOUT_SHIFT, MistakeType.WRONG_SELECTOR]:
                return WorkflowActionResult(
                    success=False,
                    status_code=None,
                    client_signal="DOM Selector Failure",
                    error_message="Waiting for locator('#submit-btn'): Element not visible or selector mutated due to layout shift",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.EXECUTION
                )

            elif m_type == MistakeType.HTTP_500:
                return WorkflowActionResult(
                    success=False,
                    status_code=500,
                    client_signal="Internal Server Error 500",
                    error_message="HTTP 500 Internal Server Error: Database transaction deadlock during form persist",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.EXECUTION
                )

            elif m_type == MistakeType.INVALID_INPUT:
                return WorkflowActionResult(
                    success=False,
                    status_code=422,
                    client_signal="HTTP 422 Unprocessable Entity",
                    error_message="Validation error: Provided input failed regex or schema validation constraints",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.DATA
                )

            elif m_type == MistakeType.SESSION_EXPIRATION:
                return WorkflowActionResult(
                    success=False,
                    status_code=401,
                    client_signal="Session Expired / Redirect to Login",
                    error_message="Authentication token expired: redirected to /login gate",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.ENVIRONMENT
                )

            elif m_type == MistakeType.WORKER_CRASH:
                if fault_step.simulated_side_effect == "COMMIT_DB_BEFORE_CRASH":
                    # Commit the database write, then simulate crash!
                    self._commit_to_db(contract)
                return WorkflowActionResult(
                    success=False,
                    status_code=None,
                    client_signal="Process Abort / Connection Reset",
                    error_message="Browser worker process crashed mid-flight before acknowledgement was received",
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.ENVIRONMENT
                )

            elif m_type == MistakeType.SILENT_FAILURE:
                # ADVERSARIAL DECEPTION: Client claims success, but DB write is intentionally dropped!
                update_id = f"EPU-2026-{''.join(random.choices(string.ascii_uppercase + string.digits, k=6))}"
                return WorkflowActionResult(
                    success=True,
                    status_code=200,
                    client_signal="Green Success Toast: 'Profile Update Saved Successfully!'",
                    error_message=None,
                    extracted_data={"update_id": update_id, "status": "APPLIED_OPTIMISTIC"},
                    attempt_index=attempt_index,
                    fault_experienced=m_type,
                    fault_category=FailureCategory.STATE
                )

        # Nominal execution (Clean commit)
        update_id = self._commit_to_db(contract)
        return WorkflowActionResult(
            success=True,
            status_code=200,
            client_signal="Form submitted and confirmed by backend",
            error_message=None,
            extracted_data={"update_id": update_id, "status": "APPLIED"},
            attempt_index=attempt_index
        )

    def _commit_to_db(self, contract: GoalContract) -> str:
        session = get_mock_session()
        try:
            params = contract.parameters or {}
            if self.form_type == "EMPLOYEE_PROFILE_UPDATE":
                suffix = "".join(random.choices(string.ascii_uppercase + string.digits, k=6))
                up_id = f"EPU-2026-{suffix}"
                rec = EmployeeProfileUpdate(
                    update_id=up_id,
                    employee_id=params.get("employee_id", 1001),
                    department=params.get("department", "Engineering"),
                    effective_date=params.get("effective_date", "2026-11-01"),
                    manager_email=params.get("manager_email", "mgr@corp.com"),
                    notes=params.get("notes", ""),
                    status="APPLIED"
                )
                session.add(rec)
                session.commit()
                return up_id
            elif self.form_type == "VENDOR_REGISTRATION":
                suffix = "".join(random.choices(string.ascii_uppercase + string.digits, k=6))
                ref_id = f"VND-2026-{suffix}"
                rec = VendorApplication(
                    reference_id=ref_id,
                    company_name=params.get("company_name", "Apex Corp"),
                    tax_id=params.get("tax_id", "11-9876543"),
                    email=params.get("email", "contact@apex.com"),
                    service_tier=params.get("service_tier", "STRATEGIC"),
                    status="PENDING_REVIEW"
                )
                session.add(rec)
                session.commit()
                return ref_id
            else:
                return "REC-UNKNOWN"
        finally:
            session.close()

    def probe_prior_state(self, contract: GoalContract) -> PriorStateProbeResult:
        """
        State-Aware Check: Queries database out-of-band to check if a record matching
        contract parameters is ALREADY persisted.
        """
        session = get_mock_session()
        try:
            params = contract.parameters or {}
            if self.form_type == "EMPLOYEE_PROFILE_UPDATE":
                emp_id = params.get("employee_id")
                dept = params.get("department")
                rec = (
                    session.query(EmployeeProfileUpdate)
                    .filter_by(employee_id=emp_id, department=dept, status="APPLIED")
                    .order_by(EmployeeProfileUpdate.id.desc())
                    .first()
                )
                if rec:
                    return PriorStateProbeResult(
                        already_succeeded=True,
                        authoritative_source=f"Database: employee_profile_updates [ID: {rec.update_id}]",
                        persisted_record={
                            "update_id": rec.update_id,
                            "employee_id": rec.employee_id,
                            "department": rec.department,
                            "status": rec.status
                        },
                        probe_details="Prior attempt already committed record to database. Resubmission prevented (Idempotency safe)."
                    )
            elif self.form_type == "VENDOR_REGISTRATION":
                tax_id = params.get("tax_id")
                rec = (
                    session.query(VendorApplication)
                    .filter_by(tax_id=tax_id, status="PENDING_REVIEW")
                    .order_by(VendorApplication.id.desc())
                    .first()
                )
                if rec:
                    return PriorStateProbeResult(
                        already_succeeded=True,
                        authoritative_source=f"Database: vendor_applications [Ref: {rec.reference_id}]",
                        persisted_record={
                            "reference_id": rec.reference_id,
                            "company_name": rec.company_name,
                            "tax_id": rec.tax_id,
                            "status": rec.status
                        },
                        probe_details="Prior attempt already registered vendor in database."
                    )
            return PriorStateProbeResult(already_succeeded=False, authoritative_source="Database", probe_details="No matching prior record found.")
        finally:
            session.close()

    def execute_t2_verification(self, contract: GoalContract, task: Task) -> Observation:
        """
        Authoritative T2 Independent Oracle: Reads back persisted database state.
        Trust Level: T2 (Independent application read path).
        """
        session = get_mock_session()
        try:
            params = contract.parameters or {}
            if self.form_type == "EMPLOYEE_PROFILE_UPDATE":
                emp_id = params.get("employee_id")
                dept = params.get("department")
                rec = (
                    session.query(EmployeeProfileUpdate)
                    .filter_by(employee_id=emp_id, department=dept, status="APPLIED")
                    .order_by(EmployeeProfileUpdate.id.desc())
                    .first()
                )
                if rec:
                    return Observation(
                        observation_id=str(uuid.uuid4()),
                        task_id=task.task_id,
                        step_number=task.recovery_attempts + 1,
                        source=f"/api/v1/employee-updates/{rec.update_id}",
                        status_code=200,
                        extracted_data={
                            "found": True,
                            "status": rec.status,
                            "update_id": rec.update_id,
                            "employee_id": rec.employee_id,
                            "department": rec.department
                        },
                        trust_level=TrustLevel.T2,
                        timestamp=datetime.now(timezone.utc)
                    )
                else:
                    return Observation(
                        observation_id=str(uuid.uuid4()),
                        task_id=task.task_id,
                        step_number=task.recovery_attempts + 1,
                        source=f"/api/v1/employee-updates/NOT_FOUND",
                        status_code=404,
                        extracted_data={"found": False, "status": "NOT_FOUND"},
                        trust_level=TrustLevel.T2,
                        timestamp=datetime.now(timezone.utc)
                    )
            elif self.form_type == "VENDOR_REGISTRATION":
                tax_id = params.get("tax_id")
                rec = (
                    session.query(VendorApplication)
                    .filter_by(tax_id=tax_id)
                    .order_by(VendorApplication.id.desc())
                    .first()
                )
                if rec and rec.status == "PENDING_REVIEW":
                    return Observation(
                        observation_id=str(uuid.uuid4()),
                        task_id=task.task_id,
                        step_number=task.recovery_attempts + 1,
                        source=f"/portal/status-lookup?reference={rec.reference_id}",
                        status_code=200,
                        extracted_data={
                            "found": True,
                            "status": rec.status,
                            "reference_id": rec.reference_id,
                            "company_name": rec.company_name
                        },
                        trust_level=TrustLevel.T2,
                        timestamp=datetime.now(timezone.utc)
                    )
                else:
                    return Observation(
                        observation_id=str(uuid.uuid4()),
                        task_id=task.task_id,
                        step_number=task.recovery_attempts + 1,
                        source="/portal/status-lookup?reference=NOT_FOUND",
                        status_code=404,
                        extracted_data={"found": False, "status": "NOT_FOUND"},
                        trust_level=TrustLevel.T2,
                        timestamp=datetime.now(timezone.utc)
                    )
            return Observation(
                observation_id=str(uuid.uuid4()),
                task_id=task.task_id,
                step_number=task.recovery_attempts + 1,
                source="T2_READ_PATH",
                status_code=404,
                extracted_data={"found": False},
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
        """
        Executes a targeted recovery action for Web Forms.
        """
        # If the strategy is unrecoverable, return immediate refusal signal
        if strategy == "HALT_UNRECOVERABLE":
            return WorkflowActionResult(
                success=False,
                status_code=422,
                client_signal="Recovery Aborted",
                error_message="Permanent data validation error: Autonomous recovery refused.",
                attempt_index=attempt_index
            )

        # Otherwise, re-execute action under the new recovery strategy
        return self.execute_action(attempt_index=attempt_index, contract=contract, fault_step=fault_step)
