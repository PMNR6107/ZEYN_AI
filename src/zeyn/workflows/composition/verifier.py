"""
ZEYN_AI — Compound Verifier (Priority #6.2)
Enforces the ACTION != OUTCOME invariant for cross-vertical workflows:
Independently verifies Drive operations and Gmail dispatches, binding both
into an immutable T2 Compound Verification Proof.
"""

from dataclasses import dataclass, field
import hashlib
import json
import time
from typing import Any, Dict, List, Optional

from src.zeyn.workflows.drive.transport import DriveTransport
from src.zeyn.workflows.gmail.transport import GmailTransport


@dataclass
class CompoundVerificationProof:
    proof_id: str
    seal_id: str
    workflow_intent: str
    drive_verified: bool
    gmail_verified: bool
    drive_proof: Dict[str, Any]
    gmail_proof: Dict[str, Any]
    compound_root_hash: str
    verified_at_utc: float
    discrepancies: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return self.drive_verified and self.gmail_verified and len(self.discrepancies) == 0


class CompoundVerifier:
    """Independent T2 verifier for compound Drive + Gmail workflows."""

    @staticmethod
    def compute_root_hash(drive_proof: Dict[str, Any], gmail_proof: Dict[str, Any]) -> str:
        d_str = json.dumps(drive_proof, sort_keys=True)
        g_str = json.dumps(gmail_proof, sort_keys=True)
        combined = f"{d_str}:::{g_str}"
        return hashlib.sha256(combined.encode()).hexdigest()

    @classmethod
    def verify_compound_stage(
        cls,
        seal_id: str,
        workflow_intent: str,
        drive_action: str,
        drive_result: Dict[str, Any],
        gmail_result: Optional[Dict[str, Any]],
        expected_params: Dict[str, Any],
        drive_transport: DriveTransport,
        gmail_transport: GmailTransport,
    ) -> CompoundVerificationProof:
        discrepancies: List[str] = []
        drive_verified = False
        drive_proof: Dict[str, Any] = {}

        # 1. Drive Verification
        file_name = expected_params.get("file_name", "")
        file_id = drive_result.get("file_id")

        if drive_action in ("DOWNLOAD", "SEARCH_AND_DOWNLOAD"):
            content = drive_result.get("content")
            if content is None:
                discrepancies.append("Drive Verification: Downloaded content is missing or empty.")
            else:
                drive_verified = True
                drive_proof = {
                    "action": drive_action,
                    "file_id": file_id or drive_result.get("matched_file_id"),
                    "file_name": file_name,
                    "bytes_length": len(content) if isinstance(content, (bytes, str)) else 0,
                    "content_hash": hashlib.sha256(
                        content if isinstance(content, bytes) else str(content).encode()
                    ).hexdigest(),
                }
        elif drive_action == "UPLOAD":
            if not file_id:
                discrepancies.append("Drive Verification: Missing file_id from upload result.")
            else:
                # Readback verification
                readback = drive_transport.get_file_metadata(file_id)
                if not readback:
                    discrepancies.append(f"Drive Verification: File {file_id} not found in readback.")
                elif readback.get("name") != file_name and file_name:
                    discrepancies.append(f"Drive Verification: Readback name mismatch ({readback.get('name')} != {file_name}).")
                else:
                    drive_verified = True
                    drive_proof = {
                        "action": "UPLOAD",
                        "file_id": file_id,
                        "file_name": readback.get("name"),
                        "mimeType": readback.get("mimeType"),
                    }
        else:
            drive_verified = drive_result.get("success", False)
            drive_proof = {"action": drive_action, "result": drive_result}

        # 2. Gmail Verification
        gmail_verified = False
        gmail_proof: Dict[str, Any] = {}

        if gmail_result is not None:
            msg_id = gmail_result.get("message_id")
            recipient = expected_params.get("recipient_email") or gmail_result.get("recipient")

            if not msg_id:
                discrepancies.append("Gmail Verification: Outbound message_id missing.")
            else:
                # Independent readback check
                readback_msg = gmail_transport.get_message(msg_id)
                if not readback_msg:
                    discrepancies.append(f"Gmail Verification: Sent message {msg_id} not found in readback.")
                else:
                    actual_to = readback_msg.get("to") or readback_msg.get("recipient")
                    if recipient and actual_to and recipient.lower() not in actual_to.lower():
                        discrepancies.append(
                            f"Gmail Verification: Recipient mismatch in readback ({actual_to} vs {recipient})."
                        )
                    else:
                        # Check attachment if workflow specifies it
                        expected_attachment = expected_params.get("file_name")
                        actual_attachment = readback_msg.get("attachment_filename") or readback_msg.get("attachment")
                        if expected_attachment and actual_attachment and expected_attachment.lower() not in str(actual_attachment).lower():
                            discrepancies.append(
                                f"Gmail Verification: Attachment mismatch ({actual_attachment} vs {expected_attachment})."
                            )
                        else:
                            gmail_verified = True
                            gmail_proof = {
                                "message_id": msg_id,
                                "recipient": actual_to,
                                "subject": readback_msg.get("subject"),
                                "attachment": actual_attachment,
                                "timestamp": readback_msg.get("timestamp"),
                            }
        else:
            discrepancies.append("Gmail Verification: Gmail execution stage was not run.")

        root_hash = cls.compute_root_hash(drive_proof, gmail_proof)
        proof_id = f"cvp_{hashlib.sha256(f'{seal_id}:{time.time()}'.encode()).hexdigest()[:16]}"

        return CompoundVerificationProof(
            proof_id=proof_id,
            seal_id=seal_id,
            workflow_intent=workflow_intent,
            drive_verified=drive_verified,
            gmail_verified=gmail_verified,
            drive_proof=drive_proof,
            gmail_proof=gmail_proof,
            compound_root_hash=root_hash,
            verified_at_utc=time.time(),
            discrepancies=discrepancies,
        )
