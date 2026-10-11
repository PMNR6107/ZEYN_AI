"""
ZEYN_AI — Cross-Workflow Idempotency Engine
Milestone: Priority #5 — Reliability & Long-Running Execution

Enforces the core principle:
NEVER PERFORM DUPLICATE MUTATIONS ON RETRIES OR AFTER CRASH RECOVERY.

Computes canonical idempotency keys:
  IdempotencyKey = sha256(ContractSeal + StepIndex + ActionType + NormalizedParameters)

Performs pre-flight reality probes across Gmail, Calendar, and Files before any mutating API dispatch.
"""

from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class IdempotencyProbeResult(BaseModel):
    already_exists: bool = False
    existing_resource_id: Optional[str] = None
    idempotency_key: str
    action_type: str
    match_method: Optional[str] = None
    details: str = ""
    adopted_payload: Dict[str, Any] = Field(default_factory=dict)


class IdempotencyEngine:
    """
    Computes deterministic idempotency keys and runs non-mutating pre-flight probes.
    """

    @classmethod
    def generate_key(
        cls,
        contract_seal: str,
        step_index: int,
        action_type: str,
        parameters: Dict[str, Any],
    ) -> str:
        """
        Generates an immutable SHA-256 idempotency key based on canonical parameters.
        """
        # Normalize params by sorting keys and serializing datetimes
        clean_params = {}
        for k, v in sorted(parameters.items()):
            if isinstance(v, datetime):
                clean_params[k] = v.isoformat()
            else:
                clean_params[k] = v

        serialized = json.dumps(clean_params, sort_keys=True, default=str)
        raw = f"{contract_seal}:{step_index}:{action_type.lower()}:{serialized}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @classmethod
    def probe_calendar(
        cls,
        idempotency_key: str,
        summary: str,
        start_time_iso: str,
        existing_events: Optional[List[Dict[str, Any]]] = None,
    ) -> IdempotencyProbeResult:
        """
        Pre-flight probe to verify if a matching calendar event was already created
        (e.g. prior to an unexpected crash or network timeout).
        """
        events = existing_events or []
        for ev in events:
            # Check by explicit idempotency key in extendedProperties or icalUID
            props = ev.get("extendedProperties", {}).get("private", {})
            if props.get("zeyn_idempotency_key") == idempotency_key:
                return IdempotencyProbeResult(
                    already_exists=True,
                    existing_resource_id=ev.get("id"),
                    idempotency_key=idempotency_key,
                    action_type="create_event",
                    match_method="EXACT_IDEMPOTENCY_KEY",
                    details=f"Event with exact idempotency key already exists (ID: {ev.get('id')}).",
                    adopted_payload=ev,
                )
            # Check by exact title + start time collision
            ev_start = ev.get("start", {}).get("dateTime") or ev.get("start", {}).get("date")
            if ev.get("summary") == summary and ev_start == start_time_iso:
                return IdempotencyProbeResult(
                    already_exists=True,
                    existing_resource_id=ev.get("id"),
                    idempotency_key=idempotency_key,
                    action_type="create_event",
                    match_method="EXACT_TITLE_AND_TIME_COLLISION",
                    details=f"Event collision detected at {start_time_iso} with identical title '{summary}'. Adopting existing event.",
                    adopted_payload=ev,
                )

        return IdempotencyProbeResult(
            already_exists=False,
            idempotency_key=idempotency_key,
            action_type="create_event",
            details="No existing calendar event found matching idempotency key.",
        )

    @classmethod
    def probe_gmail(
        cls,
        idempotency_key: str,
        recipient: str,
        subject: str,
        sent_messages: Optional[List[Dict[str, Any]]] = None,
    ) -> IdempotencyProbeResult:
        """
        Pre-flight probe to verify if an email was already transmitted to the recipient
        (preventing embarrassing duplicate email sends).
        """
        messages = sent_messages or []
        for msg in messages:
            headers = msg.get("headers", {})
            if headers.get("X-Zeyn-Idempotency-Key") == idempotency_key:
                return IdempotencyProbeResult(
                    already_exists=True,
                    existing_resource_id=msg.get("id"),
                    idempotency_key=idempotency_key,
                    action_type="send_email",
                    match_method="EXACT_IDEMPOTENCY_KEY_HEADER",
                    details=f"Email with exact idempotency key was already transmitted (ID: {msg.get('id')}).",
                    adopted_payload=msg,
                )
            # Check matching recipient and subject
            if msg.get("recipient") == recipient and msg.get("subject") == subject:
                return IdempotencyProbeResult(
                    already_exists=True,
                    existing_resource_id=msg.get("id"),
                    idempotency_key=idempotency_key,
                    action_type="send_email",
                    match_method="EXACT_RECIPIENT_AND_SUBJECT_COLLISION",
                    details=f"Email to '{recipient}' with subject '{subject}' already dispatched. Adopting sent state.",
                    adopted_payload=msg,
                )

        return IdempotencyProbeResult(
            already_exists=False,
            idempotency_key=idempotency_key,
            action_type="send_email",
            details="No sent email found matching idempotency key.",
        )
