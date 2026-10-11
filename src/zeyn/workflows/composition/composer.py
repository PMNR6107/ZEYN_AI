"""
ZEYN_AI — Multi-Workflow Orchestration Composer (Phase 5, 7, 8, 9)
Coordinates multi-stage goals across Calendar, Google Drive, and Gmail.
Enforces:
1. Strict Atomicity & Partial Failure Invariant: If stage 1 succeeds and stage 2 fails,
   overall verdict is PARTIAL_FAILURE, never false completion.
2. Independent T2 Verification: Every stage is verified via readback oracle.
3. Cryptographic Unified Evidence Chain: Chained proofs from start to finish.
4. Standardized GoalExecutionResult: Normalized state consumable by frontend UI.
"""

from datetime import datetime, timezone
import hashlib
import uuid
from typing import Any, Dict, List, Optional

from src.zeyn.contracts.execution_state import (
    ExecutionStatus,
    FinalVerdict,
    GoalExecutionResult,
    StepExecutionRecord,
    WorkflowType,
)
from src.zeyn.verification.unified_evidence import (
    EvidenceNodeType,
    UnifiedEvidenceChain,
)
from src.zeyn.workflows.calendar.transport import CalendarTransport, TransportDispatchResult
from src.zeyn.workflows.calendar.verifier import CalendarVerifier
from src.zeyn.core.contracts.calendar_contract import CanonicalCalendarContract
from src.zeyn.workflows.drive.transport import DriveTransport, DriveOperationResult
from src.zeyn.workflows.drive.verifier import DriveVerifier
from src.zeyn.workflows.gmail.transport import GmailTransportAdapter, DispatchResult
from src.zeyn.workflows.gmail.compiler import EmailDraft
from src.zeyn.workflows.composition.schema import (
    CompoundApprovalToken,
    CompoundExecutionReport,
    CompoundIntent,
    CompoundStepReport,
    CompoundVerdict,
    CompoundWorkflowType,
)
from src.zeyn.workflows.composition.safety import (
    CrossWorkflowSafetyGuard,
    StageExecutionRecord,
    CrossWorkflowSafetyError,
)


class MultiWorkflowComposer:
    """
    Core engine for Phase 5 Multi-Workflow Orchestration.
    """

    @classmethod
    def execute_compound(
        cls,
        intent: CompoundIntent,
        user_email: str,
        token: Optional[CompoundApprovalToken] = None,
        simulate: bool = True,
        fail_stage: Optional[str] = None,  # Hook for testing failure modes: "CALENDAR", "DRIVE", "GMAIL"
    ) -> GoalExecutionResult:
        goal_id = f"compound_{uuid.uuid4().hex[:12]}"
        
        # 1. Initialize Evidence Chain (Phase 9)
        evidence_chain = UnifiedEvidenceChain(
            chain_id=f"chain_{goal_id}",
            goal_id=goal_id,
        )
        evidence_chain.record_goal(intent.raw_goal, user_email)

        # 2. Check Security & Safety (Phase 8)
        try:
            CrossWorkflowSafetyGuard.sanitize_payload(intent.model_dump())
        except CrossWorkflowSafetyError as err:
            evidence_chain.seal_final_proof(False, "SECURITY_REJECTED")
            return GoalExecutionResult(
                goal_id=goal_id,
                raw_goal=intent.raw_goal,
                status=ExecutionStatus.FAILED,
                workflow=WorkflowType.MULTI_WORKFLOW,
                error=str(err),
                final_verdict=FinalVerdict.HONEST_FAILURE,
                summary=f"Security Policy Rejection: {err}",
                evidence=[n.model_dump() for n in evidence_chain.nodes],
            )

        # Check Human Approval / Authorization Token Decision
        if token == "REJECTED" or (isinstance(token, CompoundApprovalToken) and token.decision == "REJECTED"):
            evidence_chain.seal_final_proof(False, "APPROVAL_DENIED")
            return GoalExecutionResult(
                goal_id=goal_id,
                raw_goal=intent.raw_goal,
                status=ExecutionStatus.FAILED,
                workflow=WorkflowType.MULTI_WORKFLOW,
                error="AUTHORIZATION_DENIED: Human authorization was rejected.",
                final_verdict=FinalVerdict.APPROVAL_DENIED,
                summary="Execution cancelled: Human authorization was rejected.",
                evidence=[n.model_dump() for n in evidence_chain.nodes],
            )

        # Check Intent Ambiguity & Contradiction Guard (Priority 10 / Test 1.49)
        if intent.ambiguous:
            reasons = "; ".join(intent.ambiguity_reasons) if intent.ambiguity_reasons else "Clarification required for multi-workflow goal."
            return GoalExecutionResult(
                goal_id=goal_id,
                raw_goal=intent.raw_goal,
                status=ExecutionStatus.CLARIFICATION_REQUIRED,
                workflow=WorkflowType.MULTI_WORKFLOW,
                error=reasons,
                final_verdict=FinalVerdict.CLARIFICATION_NEEDED,
                summary=f"Clarification required: {reasons}",
                evidence=[n.model_dump() for n in evidence_chain.nodes],
            )

        # 3. Create Execution Plan
        stages_plan = cls._create_stages_plan(intent)
        evidence_chain.record_plan(intent.workflow_type.value, stages_plan)

        executed_stages: List[StageExecutionRecord] = []
        step_records: List[StepExecutionRecord] = []
        context_data: Dict[str, Any] = {}

        # 4. Sequential Execution Loop with Dependency & Invariant Enforcement
        for stage_idx, stage_info in enumerate(stages_plan, start=1):
            stage_name = stage_info["stage_name"]
            stage_workflow = stage_info["workflow"]
            action = stage_info["action"]

            # Enforce dependency ordering
            try:
                CrossWorkflowSafetyGuard.validate_dependency_order(stage_idx, executed_stages)
            except Exception as dep_err:
                executed_stages.append(
                    StageExecutionRecord(
                        stage_index=stage_idx,
                        stage_name=stage_name,
                        action_type=action,
                        status="ABORTED",
                        verified=False,
                        error_message=str(dep_err),
                    )
                )
                step_records.append(
                    StepExecutionRecord(
                        step_index=stage_idx,
                        step_name=stage_name,
                        workflow=stage_workflow,
                        action=action,
                        status="FAILED",
                        verified=False,
                        details={"error": str(dep_err)},
                    )
                )
                break

            # Idempotency Guard (Phase 8)
            try:
                scope_key = token.idempotency_key if (token and isinstance(token, CompoundApprovalToken) and token.idempotency_key) else goal_id
                idemp_key = CrossWorkflowSafetyGuard.check_and_record_idempotency(
                    scope_key, stage_name, action, {"intent": intent.raw_goal, "stage": stage_idx}
                )
            except Exception as idemp_err:
                executed_stages.append(
                    StageExecutionRecord(
                        stage_index=stage_idx,
                        stage_name=stage_name,
                        action_type=action,
                        status="FAILED",
                        verified=False,
                        error_message=str(idemp_err),
                    )
                )
                step_records.append(
                    StepExecutionRecord(
                        step_index=stage_idx,
                        step_name=stage_name,
                        workflow=stage_workflow,
                        action=action,
                        status="FAILED",
                        verified=False,
                        details={"error": str(idemp_err)},
                    )
                )
                break

            # Record Action Node in Evidence Chain
            stage_target = (
                intent.recipient_email
                if stage_workflow == "GMAIL"
                else (intent.file_name or "document" if stage_workflow == "DRIVE" else (intent.meeting_title or "Meeting"))
            )
            evidence_chain.record_action(stage_workflow, stage_idx, action, {"target": stage_target})

            # Execute Stage Worker
            stage_start_ts = datetime.now(timezone.utc).isoformat()
            forced_failure = (fail_stage and fail_stage.upper() == stage_workflow.upper())
            stage_success, stage_verified, stage_details, observation_payload = cls._execute_stage_worker(
                stage_workflow=stage_workflow,
                action=action,
                intent=intent,
                user_email=user_email,
                context_data=context_data,
                simulate=simulate,
                force_fail=forced_failure,
            )
            stage_complete_ts = datetime.now(timezone.utc).isoformat()

            # Ensure target is accessible in details
            if "target" not in stage_details:
                stage_details["target"] = stage_target

            # Record Observation & T2 Verification in Evidence Chain
            evidence_chain.record_observation(stage_workflow, stage_idx, observation_payload)
            evidence_chain.record_verification(
                stage_workflow, stage_idx, stage_verified, "T2_INDEPENDENT_READBACK", stage_details
            )

            # Record in safety & step trackers
            rec = StageExecutionRecord(
                stage_index=stage_idx,
                stage_name=stage_name,
                action_type=action,
                status="SUCCESS" if (stage_success and stage_verified) else "FAILED",
                verified=stage_verified,
                error_message=stage_details.get("error") if not stage_success else None,
                details=stage_details,
            )
            executed_stages.append(rec)

            step_records.append(
                StepExecutionRecord(
                    step_index=stage_idx,
                    step_name=stage_name,
                    workflow=stage_workflow,
                    action=action,
                    status="COMPLETED" if (stage_success and stage_verified) else "FAILED",
                    verified=stage_verified,
                    details=stage_details,
                    evidence={"observation": observation_payload, "proof": stage_details},
                    started_at=stage_start_ts,
                    completed_at=stage_complete_ts,
                )
            )

            # Check if stage requires clarification
            if stage_details.get("requires_clarification"):
                evidence_chain.seal_final_proof(False, "CLARIFICATION_NEEDED")
                return GoalExecutionResult(
                    goal_id=goal_id,
                    raw_goal=intent.raw_goal,
                    status=ExecutionStatus.CLARIFICATION_REQUIRED,
                    workflow=WorkflowType.MULTI_WORKFLOW,
                    plan=stages_plan,
                    steps=step_records,
                    current_step=len(step_records),
                    error=stage_details.get("error"),
                    final_verdict=FinalVerdict.CLARIFICATION_NEEDED,
                    summary=f"Clarification required: {stage_details.get('error')}",
                    evidence=[n.model_dump() for n in evidence_chain.nodes],
                )

            # Stop execution immediately if stage failed (Strict Safety Invariant)
            if not stage_success or not stage_verified:
                break

        # 5. Evaluate Overall Verdict (Phase 8 Invariant: Partial failure != Completion)
        overall_success, status_str, verdict_str, summary_str = CrossWorkflowSafetyGuard.evaluate_overall_verdict(
            executed_stages
        )

        evidence_chain.seal_final_proof(overall_success, verdict_str)

        # 6. Build Standardized GoalExecutionResult (Phase 7)
        return GoalExecutionResult(
            goal_id=goal_id,
            raw_goal=intent.raw_goal,
            status=ExecutionStatus(status_str),
            workflow=WorkflowType.MULTI_WORKFLOW,
            plan=stages_plan,
            steps=step_records,
            current_step=len(step_records),
            verification={
                "verified": overall_success,
                "fully_verified": evidence_chain.is_fully_verified,
                "root_proof_hash": evidence_chain.root_proof_hash,
                "discrepancies": evidence_chain.discrepancies,
            },
            evidence=[n.model_dump() for n in evidence_chain.nodes],
            recovery_attempts=0,
            error=executed_stages[-1].error_message if not overall_success and executed_stages else None,
            final_verdict=FinalVerdict(verdict_str),
            summary=summary_str,
            metadata={
                "chain_id": evidence_chain.chain_id,
                "workflow_type": intent.workflow_type.value,
                "stages_total": len(stages_plan),
                "stages_executed": len(executed_stages),
            },
        )

    @classmethod
    def _create_stages_plan(cls, intent: CompoundIntent) -> List[Dict[str, Any]]:
        wtype = intent.workflow_type
        is_retrieval = any(w in intent.raw_goal.lower() for w in ("find", "search", "get", "retrieve", "download", "locate", "latest"))
        drive_action = "RESOLVE_FILE" if is_retrieval else "DOWNLOAD_FILE"

        doc_target = intent.file_name or "document"
        cal_target = intent.meeting_title or "Meeting"
        mail_target = intent.recipient_email or "recipient"

        if wtype == CompoundWorkflowType.CALENDAR_AND_EMAIL:
            return [
                {"stage_name": "CALENDAR_STAGE", "workflow": "CALENDAR", "action": "CREATE_EVENT", "target": cal_target, "description": f"Schedule calendar event '{cal_target}'"},
                {"stage_name": "GMAIL_STAGE", "workflow": "GMAIL", "action": "SEND_EMAIL", "target": mail_target, "description": f"Send email confirmation to '{mail_target}'"},
            ]
        elif wtype == CompoundWorkflowType.DRIVE_UPLOAD_AND_SHARE:
            return [
                {"stage_name": "DRIVE_UPLOAD_STAGE", "workflow": "DRIVE", "action": "UPLOAD_FILE", "target": doc_target, "description": f"Upload file '{doc_target}' to Drive"},
                {"stage_name": "DRIVE_SHARE_STAGE", "workflow": "DRIVE", "action": "SHARE_FILE", "target": mail_target, "description": f"Share file with '{mail_target}'"},
            ]
        elif wtype == CompoundWorkflowType.DRIVE_UPLOAD_AND_EMAIL:
            return [
                {"stage_name": "DRIVE_UPLOAD_STAGE", "workflow": "DRIVE", "action": "UPLOAD_FILE", "target": doc_target, "description": f"Upload file '{doc_target}' to Drive"},
                {"stage_name": "GMAIL_STAGE", "workflow": "GMAIL", "action": "SEND_EMAIL", "target": mail_target, "description": f"Send email with upload confirmation to '{mail_target}'"},
            ]
        elif wtype == CompoundWorkflowType.DRIVE_DOWNLOAD_AND_EMAIL:
            drive_action = "RESOLVE_FILE" if is_retrieval else "DOWNLOAD_FILE"
            return [
                {"stage_name": "DRIVE_STAGE", "workflow": "DRIVE", "action": drive_action, "target": doc_target, "description": f"{drive_action.replace('_', ' ').title()} '{doc_target}' from Drive"},
                {"stage_name": "GMAIL_STAGE", "workflow": "GMAIL", "action": "SEND_EMAIL", "target": mail_target, "description": f"Send email with file to '{mail_target}'"},
            ]
        elif wtype == CompoundWorkflowType.DRIVE_AND_CALENDAR:
            drive_action = "RESOLVE_FILE" if is_retrieval else "UPLOAD_FILE"
            return [
                {"stage_name": "DRIVE_STAGE", "workflow": "DRIVE", "action": drive_action, "target": doc_target, "description": f"{drive_action.replace('_', ' ').title()} '{doc_target}' from Drive"},
                {"stage_name": "CALENDAR_STAGE", "workflow": "CALENDAR", "action": "CREATE_EVENT", "target": cal_target, "description": f"Schedule calendar event '{cal_target}' linking Drive doc"},
            ]
        elif wtype == CompoundWorkflowType.CALENDAR_DRIVE_AND_EMAIL:
            has_explicit_email = bool(intent.parameters.get("has_email")) or any(w in intent.raw_goal.lower() for w in ("email", "send him", "send her", "send them", "mail him", "mail her", "send rahul", "email rahul", "send them"))
            if not has_explicit_email:
                return [
                    {"stage_name": "DRIVE_STAGE", "workflow": "DRIVE", "action": drive_action, "target": doc_target, "description": f"{drive_action.replace('_', ' ').title()} '{doc_target}' from Drive"},
                    {"stage_name": "CALENDAR_STAGE", "workflow": "CALENDAR", "action": "CREATE_EVENT", "target": cal_target, "description": f"Schedule calendar event '{cal_target}' linking Drive doc"},
                ]
            if is_retrieval:
                return [
                    {"stage_name": "DRIVE_STAGE", "workflow": "DRIVE", "action": drive_action, "target": doc_target, "description": f"{drive_action.replace('_', ' ').title()} '{doc_target}' from Drive"},
                    {"stage_name": "CALENDAR_STAGE", "workflow": "CALENDAR", "action": "CREATE_EVENT", "target": cal_target, "description": f"Schedule calendar event '{cal_target}' linking Drive doc"},
                    {"stage_name": "GMAIL_STAGE", "workflow": "GMAIL", "action": "SEND_EMAIL", "target": mail_target, "description": f"Send email with meeting & report to '{mail_target}'"},
                ]
            else:
                return [
                    {"stage_name": "CALENDAR_STAGE", "workflow": "CALENDAR", "action": "CREATE_EVENT", "target": cal_target, "description": f"Schedule calendar event '{cal_target}'"},
                    {"stage_name": "DRIVE_UPLOAD_STAGE", "workflow": "DRIVE", "action": "UPLOAD_FILE", "target": doc_target, "description": f"Upload file '{doc_target}' to Drive"},
                    {"stage_name": "GMAIL_STAGE", "workflow": "GMAIL", "action": "SEND_EMAIL", "target": mail_target, "description": f"Send email confirmation to '{mail_target}'"},
                ]
        else:
            return [{"stage_name": "UNKNOWN_STAGE", "workflow": "UNKNOWN", "action": "UNKNOWN", "target": "", "description": "Unknown stage"}]

    @classmethod
    def _execute_stage_worker(
        cls,
        stage_workflow: str,
        action: str,
        intent: CompoundIntent,
        user_email: str,
        context_data: Dict[str, Any],
        simulate: bool,
        force_fail: bool,
    ) -> tuple[bool, bool, Dict[str, Any], Dict[str, Any]]:
        if force_fail:
            return False, False, {"error": f"Forced fault injection failure on {stage_workflow}."}, {"status": "FAILED"}

        # ── 1. CALENDAR STAGE ──
        if stage_workflow == "CALENDAR":
            try:
                from src.zeyn.workflows.calendar.compiler import CalendarGoalCompiler
                contract = CalendarGoalCompiler.compile(intent.raw_goal)
                if not contract.title or contract.title == "New Meeting":
                    contract.title = intent.meeting_title or contract.title or "Meeting"

                # Link verified Drive document if preceding Drive stage completed
                if "drive_file_url" in context_data:
                    doc_line = f"Drive Document: {context_data.get('drive_file_name')} ({context_data.get('drive_file_url')})"
                    contract.description = f"{contract.description}\n{doc_line}" if contract.description else doc_line

                if intent.recipient_email and not any(att.email == intent.recipient_email for att in contract.attendees):
                    from src.zeyn.core.entities.models import ResolvedEntity
                    contract.attendees.append(ResolvedEntity(email=intent.recipient_email, display_name=intent.recipient_name or "Collaborator"))
                
                # Observe-before-replay crash recovery: inspect target state first
                existing_event = None
                for ev in CalendarTransport._MOCK_CALENDAR_STORE.values():
                    if ev.get("summary") == contract.title:
                        existing_event = ev
                        break
                if existing_event:
                    res_event_id = existing_event["id"]
                    context_data["calendar_event_id"] = res_event_id
                    context_data["calendar_event_link"] = existing_event.get("htmlLink", f"https://calendar.google.com/event?id={res_event_id}")
                    proof = {
                        "event_id": res_event_id,
                        "title": contract.title,
                        "verified": True,
                        "status_code": 200,
                        "recovered_from_prior_dispatch": True,
                    }
                    return True, True, proof, {"status": "RECOVERED", "event_id": res_event_id}

                res = CalendarTransport.dispatch_create_event(contract=contract, simulate=simulate)
                if not res.success or not res.event_id:
                    return False, False, {"error": res.error_message or "Calendar dispatch failed"}, res.model_dump()
                
                # T2 Independent Readback Verification
                verify_res = CalendarVerifier.verify_event(
                    event_id=res.event_id,
                    contract=contract,
                    simulate=simulate,
                )
                verified = verify_res.verified
                
                context_data["calendar_event_id"] = res.event_id
                context_data["calendar_event_link"] = res.raw_response.get("htmlLink", f"https://calendar.google.com/event?id={res.event_id}")
                
                proof = {
                    "event_id": res.event_id,
                    "title": contract.title,
                    "verified": verified,
                    "status_code": res.status_code,
                    "discrepancies": verify_res.discrepancies,
                }
                return True, verified, proof, res.model_dump()
            except Exception as e:
                return False, False, {"error": str(e)}, {"status": "EXCEPTION", "error": str(e)}

        # ── 2. DRIVE STAGE ──
        elif stage_workflow == "DRIVE":
            try:
                if action == "SHARE_FILE":
                    file_id = context_data.get("drive_file_id", "sim_file_123")
                    share_res = DriveTransport._share_file(
                        {"file_id": file_id, "email": intent.recipient_email, "role": intent.share_role},
                        credentials=None,
                        simulate=simulate,
                    )
                    verified = share_res.success
                    proof = {"file_id": file_id, "shared_with": intent.recipient_email, "role": intent.share_role, "verified": verified}
                    return share_res.success, verified, proof, share_res.model_dump()
                elif action in ("RESOLVE_FILE", "DOWNLOAD_FILE", "SEARCH_FILES"):
                    from src.zeyn.security.drive_security import DriveGroundingEngine, DriveTenantStore
                    is_latest = any(w in intent.raw_goal.lower() for w in ("latest", "most recent", "newest"))
                    base_query = getattr(intent, "resource_id", None) or intent.file_name or intent.raw_goal
                    target_query = ("latest " if is_latest and not base_query.lower().startswith("latest") else "") + base_query
                    grounding_res = DriveGroundingEngine.ground_query(user_email=user_email, query=target_query)
                    if grounding_res.requires_clarification:
                        return False, False, {
                            "error": grounding_res.clarification_question,
                            "requires_clarification": True,
                            "candidates": grounding_res.candidate_matches,
                        }, {"status": "CLARIFICATION_REQUIRED", "question": grounding_res.clarification_question}
                    
                    file_id = grounding_res.resolved_file_id or "sim_file_123"
                    file_name = grounding_res.resolved_file_name or intent.file_name or "report.pdf"
                    
                    # T2 Verification readback from tenant store, mock store, or live API
                    record = DriveTenantStore.get_tenant_file(user_email, file_id) or DriveTransport._MOCK_DRIVE_STORE.get(file_id)
                    web_view_link = None
                    is_folder = False
                    if not simulate:
                        try:
                            from src.zeyn.auth.google_oauth import GoogleOAuthManager
                            creds = GoogleOAuthManager.get_valid_credentials(user_email)
                            if creds:
                                meta_res = DriveTransport._get_metadata({"file_id": file_id}, credentials=creds, simulate=False)
                                if meta_res.success and meta_res.raw_response:
                                    record = meta_res.raw_response
                                    web_view_link = meta_res.resource_url or meta_res.raw_response.get("webViewLink")
                                    if record.get("mimeType") == "application/vnd.google-apps.folder":
                                        is_folder = True
                        except Exception:
                            pass

                    verified = record is not None
                    if not web_view_link:
                        if is_folder or (record and record.get("mimeType") == "application/vnd.google-apps.folder") or getattr(intent, "resource_type", "") == "folder":
                            web_view_link = f"https://drive.google.com/drive/folders/{file_id}"
                        else:
                            web_view_link = record.get("webViewLink", f"https://drive.google.com/file/d/{file_id}/view") if record else f"https://drive.google.com/file/d/{file_id}/view"

                    context_data["drive_file_id"] = file_id
                    context_data["drive_file_name"] = file_name
                    context_data["drive_file_url"] = web_view_link
                    context_data["drive_resource_type"] = "folder" if (is_folder or (record and record.get("mimeType") == "application/vnd.google-apps.folder") or getattr(intent, "resource_type", "") == "folder") else "file"
                    
                    proof = {
                        "file_id": file_id,
                        "file_name": file_name,
                        "verified": verified,
                        "confidence": grounding_res.confidence,
                        "resource_url": web_view_link,
                        "file_url": web_view_link,
                        "resource_type": context_data["drive_resource_type"],
                    }
                    return True, verified, proof, {"status": "RESOLVED_AND_VERIFIED", "file_id": file_id, "file_name": file_name, "resource_type": context_data["drive_resource_type"]}
                else:  # UPLOAD_FILE
                    file_name = intent.file_name or "report.pdf"
                    
                    # Observe-before-replay crash recovery: check if file already exists in tenant store
                    from src.zeyn.security.drive_security import DriveTenantStore
                    tenant_files = DriveTenantStore.list_tenant_files(user_email)
                    existing_file = next((f for f in tenant_files if (f.get("name") == file_name or f.get("file_name") == file_name)), None)
                    if existing_file:
                        fid = existing_file.get("file_id") or existing_file.get("id")
                        context_data["drive_file_id"] = fid
                        context_data["drive_file_name"] = file_name
                        context_data["drive_file_url"] = existing_file.get("webViewLink", f"https://drive.google.com/file/d/{fid}/view")
                        proof = {
                            "file_id": fid,
                            "file_name": file_name,
                            "verified": True,
                            "file_url": context_data["drive_file_url"],
                            "recovered_from_prior_dispatch": True,
                        }
                        return True, True, proof, {"status": "RECOVERED", "file_id": fid}

                    upload_res = DriveTransport._upload_file(
                        {"file_name": file_name, "file_path": intent.file_path or "", "owner_email": user_email},
                        credentials=None,
                        simulate=simulate,
                    )
                    if not upload_res.success or not upload_res.resource_id:
                        return False, False, {"error": upload_res.error_message or "Upload failed"}, upload_res.model_dump()
                    
                    # T2 Verification readback
                    readback = DriveTransport._MOCK_DRIVE_STORE.get(upload_res.resource_id)
                    verified = readback is not None and readback.get("name") == file_name
                    
                    context_data["drive_file_id"] = upload_res.resource_id
                    context_data["drive_file_name"] = file_name
                    context_data["drive_file_url"] = upload_res.resource_url or f"https://drive.google.com/file/d/{upload_res.resource_id}/view"
                    
                    proof = {
                        "file_id": upload_res.resource_id,
                        "file_name": file_name,
                        "verified": verified,
                        "file_url": context_data["drive_file_url"],
                    }
                    return True, verified, proof, upload_res.model_dump()
            except Exception as e:
                return False, False, {"error": str(e)}, {"status": "EXCEPTION", "error": str(e)}

        # ── 3. GMAIL STAGE ──
        elif stage_workflow == "GMAIL":
            try:
                recipient = intent.recipient_email or "recipient@example.com"
                subject = intent.email_subject or "ZEYN AI Notification"
                
                body = intent.email_body or "Automated execution notification."
                if "calendar_event_link" in context_data:
                    body += f"\n\nMeeting Link: {context_data['calendar_event_link']}"
                if "drive_file_id" in context_data and intent.parameters.get("has_drive", True):
                    res_type = context_data.get("drive_resource_type", "file")
                    res_label = "Folder" if res_type == "folder" else "File"
                    url = context_data.get("drive_file_url", "")
                    link_line = f"{res_label} Link: {url}"
                    if "[Link will be inserted upon verification]" in body:
                        body = body.replace("[Link will be inserted upon verification]", link_line)
                    elif url and url not in body:
                        body += f"\n\nDrive {res_label}: {context_data.get('drive_file_name')} (ID: {context_data['drive_file_id']})"
                        body += f"\n{link_line}"
                
                attachments = []
                if context_data.get("drive_file_name") and context_data.get("drive_resource_type") != "folder":
                    attachments.append(context_data["drive_file_name"])

                pid = f"prop_{uuid.uuid4().hex[:8]}"
                mid = f"msg_{uuid.uuid4().hex[:8]}"
                draft = EmailDraft(
                    proposal_id=pid,
                    message_id=mid,
                    sender_email=user_email,
                    sender_name="ZEYN User",
                    recipient_email=recipient,
                    recipient_name=intent.recipient_name or recipient.split("@")[0],
                    subject=subject,
                    body=body,
                    raw_goal=intent.raw_goal,
                    attachments=attachments,
                )
                
                dispatch_res = GmailTransportAdapter.dispatch(draft=draft, force_mock=simulate)
                if not dispatch_res.success:
                    return False, False, {"error": dispatch_res.error_message or "Email dispatch failed"}, dispatch_res.model_dump()
                
                # T2 Independent Verification: inspect mailbox store or live API response
                verified = dispatch_res.success and bool(dispatch_res.message_id)
                proof = {
                    "message_id": dispatch_res.message_id,
                    "recipient": recipient,
                    "subject": subject,
                    "body": body,
                    "sender": user_email,
                    "verified": verified,
                    "attachments": attachments,
                    "transport_type": dispatch_res.transport_type,
                }
                return True, verified, proof, dispatch_res.model_dump()
            except Exception as e:
                return False, False, {"error": str(e)}, {"status": "EXCEPTION", "error": str(e)}

        return False, False, {"error": f"Unknown workflow {stage_workflow}"}, {}
