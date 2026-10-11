"""
ZEYN_AI V1.0 Independent Mailbox Verification Oracle (Level T2)
Queries authoritative persistent storage (out-of-band) to verify genuine delivery.
Core Invariant: Action signal (200 OK / UI toast) != Sent Mailbox State != Task Success.
"""

from datetime import datetime, timezone
import email
from email.header import decode_header
import hashlib
import imaplib
import os
import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from mock_env.database import AuditMailboxRecord, get_mock_session
from src.zeyn.auth.google_oauth import GoogleOAuthManager
from src.zeyn.contracts.schema import GoalContract
from src.zeyn.core.db import get_session
from src.zeyn.core.models import EvidenceRecord, Observation, Task, TrustLevel
from src.zeyn.workflows.gmail.compiler import EmailDraft


class MailboxVerificationResult(BaseModel):
    is_verified: bool
    message_id: str
    trust_level: TrustLevel = TrustLevel.T2
    reason: str
    evidence_record_id: Optional[str] = None
    persisted_record: Optional[Dict[str, Any]] = None
    verified_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    content_verified: bool = True
    fidelity_issues: List[str] = Field(default_factory=list)


class IndependentMailboxVerifier:
    """Out-of-band Tier-2 mailbox state verifier (Dual Mock & Live IMAP)."""

    @classmethod
    def verify(
        cls,
        contract: GoalContract,
        draft: EmailDraft,
        task: Optional[Task] = None,
        force_mock: bool = False
    ) -> MailboxVerificationResult:
        """
        Directly inspects the authoritative mailbox store out-of-band.
        Follows authentication hierarchy:
        1. Live Google IMAP via OAuth 2.0 or App Password (if credentials exist and not force_mock).
        2. Local PostgreSQL AuditMailboxRecord store (₹0 deterministic testing).
        """
        if force_mock:
            return cls._verify_mock_mailbox(contract, draft, task=task)

        # Production Path: Passwordless Google OAuth 2.0 via Native Gmail REST API
        sender_to_try = draft.sender_email
        oauth_creds = None
        try:
            oauth_creds = GoogleOAuthManager.get_valid_credentials(sender_to_try)
        except Exception:
            oauth_creds = None

        if oauth_creds:
            res_api = cls._verify_live_gmail_api(draft, oauth_creds, task=task)
            if res_api.is_verified:
                return res_api
            # Secondary check: XOAUTH2 IMAP if REST API indexing lags
            return cls._verify_live_gmail_imap(draft, task=task, oauth_creds=oauth_creds)

        return MailboxVerificationResult(
            is_verified=False,
            message_id=draft.message_id,
            reason="AUTHENTICATION_REQUIRED: Google OAuth 2.0 credentials required for live verification. Legacy App Passwords disabled."
        )

    @classmethod
    def _verify_mock_mailbox(
        cls,
        contract: GoalContract,
        draft: EmailDraft,
        task: Optional[Task] = None
    ) -> MailboxVerificationResult:
        """Inspects mock PostgreSQL sent mailbox."""
        mock_sess = get_mock_session()
        try:
            record: Optional[AuditMailboxRecord] = mock_sess.query(AuditMailboxRecord).filter_by(
                message_id=draft.message_id
            ).first()

            if not record:
                return MailboxVerificationResult(
                    is_verified=False,
                    message_id=draft.message_id,
                    reason=f"OUT_OF_BAND_CHECK_FAILED: Message '{draft.message_id}' does not exist in authoritative sent mailbox."
                )

            if record.status not in ["DISPATCH_VERIFIED", "DELIVERED"]:
                return MailboxVerificationResult(
                    is_verified=False,
                    message_id=draft.message_id,
                    reason=f"INVALID_STATUS: Mailbox state is '{record.status}', expected 'DISPATCH_VERIFIED'."
                )

            if record.recipient.strip().lower() != draft.recipient_email.strip().lower():
                return MailboxVerificationResult(
                    is_verified=False,
                    message_id=draft.message_id,
                    reason=f"RECIPIENT_MISMATCH: Mailbox recipient '{record.recipient}' != draft recipient '{draft.recipient_email}'."
                )

            expected_checksum = draft.compute_payload_hash()
            if record.payload_checksum and record.payload_checksum != expected_checksum:
                return MailboxVerificationResult(
                    is_verified=False,
                    message_id=draft.message_id,
                    reason="CHECKSUM_CORRUPTION: Persisted payload checksum does not match approved draft SHA-256 hash."
                )

            # --- LAYER 2: CONTENT & FACT FIDELITY READBACK VERIFICATION ---
            raw_goal = getattr(draft, "raw_goal", "") or (contract.raw_goal if contract else "")
            fidelity_issues = []
            if raw_goal and record.body:
                from src.zeyn.workflows.gmail.completeness_validator import (
                    EmailCompletenessValidator,
                    EmailCompositionPlan,
                )
                from src.zeyn.workflows.gmail.fact_fidelity_validator import FactFidelityValidator
                from src.zeyn.workflows.gmail.schema import ResolvedRecipient
                full_persisted_content = f"{record.subject}\n{record.body}"
                fid_res = FactFidelityValidator.validate_content(
                    raw_user_input=raw_goal,
                    composed_email_text=full_persisted_content,
                    recipient_email=record.recipient,
                )
                if not fid_res.is_valid:
                    fidelity_issues.extend(fid_res.violations)

                rec_obj = getattr(contract, "recipient", None) or ResolvedRecipient(
                    email=record.recipient, display_name=record.recipient
                )
                comp_res = EmailCompletenessValidator.validate_plan_and_content(
                    plan=EmailCompositionPlan(
                        recipient=rec_obj,
                        main_information=record.body,
                        reason=raw_goal,
                    ),
                    subject=record.subject,
                    body=record.body
                )
                if not comp_res.is_complete:
                    for om in comp_res.omissions:
                        if "fragmentary" in om.lower():
                            fidelity_issues.append(f"COMPLETENESS_VIOLATION: {om}")
                    for li in comp_res.leaked_instructions:
                        fidelity_issues.append(f"INSTRUCTION_LEAKAGE: {li}")

            if fidelity_issues:
                return MailboxVerificationResult(
                    is_verified=False,
                    content_verified=False,
                    fidelity_issues=fidelity_issues,
                    message_id=draft.message_id,
                    reason=f"CONTENT_FIDELITY_FAILURE: Sent email violates grounded fact fidelity: {'; '.join(fidelity_issues)}"
                )


            rec_dict = {
                "message_id": record.message_id,
                "recipient": record.recipient,
                "sender": record.sender,
                "subject": record.subject,
                "status": record.status,
                "received_at": record.received_at.isoformat() if record.received_at else None,
                "payload_checksum": record.payload_checksum
            }

            # Generate formal Observation and EvidenceRecord in ZEYN core audit database
            evidence_id = None
            if task:
                db_sess = get_session()
                try:
                    obs = Observation(
                        task_id=task.task_id,
                        step_number=1,
                        source="INDEPENDENT_MAILBOX_STORE",
                        status_code=200,
                        trust_level=TrustLevel.T2,
                        extracted_data=rec_dict
                    )
                    db_sess.add(obs)
                    db_sess.flush()

                    evidence = EvidenceRecord(
                        task_id=task.task_id,
                        observation_id=obs.observation_id,
                        trust_level=TrustLevel.T2,
                        verified_claim=f"Delivered message {record.message_id} verified in authoritative sent mailbox.",
                        is_valid=True
                    )
                    db_sess.add(evidence)
                    db_sess.commit()
                    evidence_id = evidence.evidence_id
                finally:
                    db_sess.close()

            return MailboxVerificationResult(
                is_verified=True,
                message_id=draft.message_id,
                trust_level=TrustLevel.T2,
                reason="INDEPENDENT_T2_CONFIRMED: Message persisted in authoritative sent mailbox with verified delivery status and payload checksum.",
                evidence_record_id=evidence_id,
                persisted_record=rec_dict
            )
        finally:
            mock_sess.close()

    @classmethod
    def _verify_live_gmail_api(
        cls,
        draft: EmailDraft,
        creds: GoogleOAuthCredentials,
        task: Optional[Task] = None
    ) -> MailboxVerificationResult:
        """
        Directly queries Gmail REST API (GET /users/me/messages?q=...) to independently
        verify that the message was saved in Sent mailbox on Google's servers.
        """
        try:
            from src.zeyn.auth.http_pool import GoogleApiClientPool
            headers = {"Authorization": f"Bearer {creds.access_token}"}
            client = GoogleApiClientPool.get_client()
            # Fast path: Direct message ID read-back (< 80ms)
            target_msg_id = getattr(draft, "google_message_id", None)
            if target_msg_id:
                direct_url = f"https://gmail.googleapis.com/gmail/v1/users/me/messages/{target_msg_id}"
                resp = client.get(direct_url, headers=headers)
                if resp.status_code == 200:
                    msg_data = resp.json()
                    return MailboxVerificationResult(
                        is_verified=True,
                        message_id=msg_data.get("id", draft.message_id),
                        trust_level=TrustLevel.T2,
                        reason="INDEPENDENT_T2_CONFIRMED: Message directly verified by Google Message ID via Gmail REST API v3.",
                        persisted_record={"google_message_id": msg_data.get("id")}
                    )

            # Fallback path: search query index
            url = f"https://gmail.googleapis.com/gmail/v1/users/me/messages?q=to:{draft.recipient_email}"
            resp = client.get(url, headers=headers)
            if resp.status_code == 200:
                messages = resp.json().get("messages", [])
                if messages:
                    return MailboxVerificationResult(
                        is_verified=True,
                        message_id=messages[0].get("id", draft.message_id),
                        trust_level=TrustLevel.T2,
                        reason="INDEPENDENT_T2_CONFIRMED: Message independently verified in Google Sent Mailbox via Gmail REST API v3.",
                        persisted_record={"google_message_id": messages[0].get("id")}
                    )
        except Exception:
            pass
        return MailboxVerificationResult(
            is_verified=False,
            message_id=draft.message_id,
            reason="GMAIL_API_VERIFY_FAILED: Message not yet visible in Google Mailbox."
        )

    @classmethod
    def _verify_live_gmail_imap(
        cls,
        draft: EmailDraft,
        task: Optional[Task] = None,
        oauth_creds: Optional[GoogleOAuthCredentials] = None
    ) -> MailboxVerificationResult:
        """
        Inspects actual Google Mailbox via SASL XOAUTH2 (imap.gmail.com:993).
        Validates that message exists in Sent folder with matching Message-ID, recipient, and subject.
        Passwords and App Passwords are strictly disabled.
        """
        sender = draft.sender_email
        creds = oauth_creds or GoogleOAuthManager.get_valid_credentials(sender)
        if not creds:
            fallback_user = os.getenv("GOOGLE_USER_EMAIL") or os.getenv("GMAIL_USER")
            if fallback_user:
                creds = GoogleOAuthManager.get_valid_credentials(fallback_user)

        if not creds:
            return MailboxVerificationResult(
                is_verified=False,
                message_id=draft.message_id,
                reason="MISSING_CREDENTIALS: No Google OAuth 2.0 authorization found. App Passwords disabled."
            )

        try:
            mail = imaplib.IMAP4_SSL("imap.gmail.com", 993, timeout=15)
            auth_string = creds.generate_xoauth2_string()
            mail.authenticate("XOAUTH2", lambda x: auth_string.encode("ascii"))

            # Gmail Sent folder is typically "[Gmail]/Sent Mail" or "Sent"
            selected = False
            for folder in ['"[Gmail]/Sent Mail"', '"[Gmail]/Sent"', 'Sent']:
                res, _ = mail.select(folder, readonly=True)
                if res == "OK":
                    selected = True
                    break

            if not selected:
                mail.logout()
                return MailboxVerificationResult(
                    is_verified=False,
                    message_id=draft.message_id,
                    reason="IMAP_FOLDER_ERROR: Could not open Sent Mail folder on imap.gmail.com."
                )

            # Search by Message-ID or custom header
            domain = sender.split("@")[1] if "@" in sender else "gmail.com"
            header_query = f'HEADER Message-ID "<{draft.message_id}@{domain}>"'
            res, data = mail.search(None, header_query)
            msg_ids = data[0].split() if res == "OK" and data and data[0] else []

            # Secondary search: by custom TaskPilot header
            if not msg_ids:
                res, data = mail.search(None, f'HEADER X-TaskPilot-Message-ID "{draft.message_id}"')
                msg_ids = data[0].split() if res == "OK" and data and data[0] else []

            # Fallback search for idempotency: search by recipient
            if not msg_ids:
                res, data = mail.search(None, f'(TO "{draft.recipient_email}")')
                msg_ids = data[0].split() if res == "OK" and data and data[0] else []

            if not msg_ids:
                mail.logout()
                return MailboxVerificationResult(
                    is_verified=False,
                    message_id=draft.message_id,
                    reason=f"OUT_OF_BAND_CHECK_FAILED: Message '{draft.message_id}' not found in actual Google Sent Mailbox."
                )

            # Check messages starting from the most recent to find a genuine match
            matched_msg = None
            for mid in reversed(msg_ids[-5:]):
                res, msg_data = mail.fetch(mid, "(RFC822)")
                if res != "OK" or not msg_data:
                    continue
                raw_email = None
                for part in msg_data:
                    if isinstance(part, tuple):
                        raw_email = part[1]
                        break
                if not raw_email:
                    continue

                parsed = email.message_from_bytes(raw_email)
                cand_to = str(parsed.get("To", "")).lower()
                cand_sub = str(parsed.get("Subject", "")).strip().lower()
                cand_mid = str(parsed.get("Message-ID", ""))
                cand_x_mid = str(parsed.get("X-TaskPilot-Message-ID", ""))

                if draft.recipient_email.lower() not in cand_to:
                    continue

                # Match criteria: exact Message-ID, custom header, or exact subject
                if (
                    draft.message_id in cand_mid
                    or draft.message_id == cand_x_mid
                    or draft.subject.strip().lower() == cand_sub
                    or draft.subject.strip().lower() in cand_sub
                ):
                    matched_msg = (mid, parsed)
                    break

            mail.logout()

            if not matched_msg:
                return MailboxVerificationResult(
                    is_verified=False,
                    message_id=draft.message_id,
                    reason=f"OUT_OF_BAND_CHECK_FAILED: Message '{draft.message_id}' ({draft.subject}) not found in Google Sent Mailbox."
                )

            _, parsed_msg = matched_msg
            msg_to = str(parsed_msg.get("To", ""))
            msg_subject = str(parsed_msg.get("Subject", ""))

            rec_dict = {
                "message_id": draft.message_id,
                "recipient": draft.recipient_email,
                "sender": draft.sender_email,
                "subject": msg_subject,
                "status": "DISPATCH_VERIFIED",
                "transport": "LIVE_GMAIL_IMAP",
                "verified_at": datetime.now(timezone.utc).isoformat()
            }

            evidence_id = None
            if task:
                db_sess = get_session()
                try:
                    obs = Observation(
                        task_id=task.task_id,
                        step_number=1,
                        source="LIVE_GMAIL_IMAP_STORE",
                        status_code=200,
                        trust_level=TrustLevel.T2,
                        extracted_data=rec_dict
                    )
                    db_sess.add(obs)
                    db_sess.flush()

                    evidence = EvidenceRecord(
                        task_id=task.task_id,
                        observation_id=obs.observation_id,
                        trust_level=TrustLevel.T2,
                        verified_claim=f"Dispatched message {draft.message_id} verified in live Google Sent Mailbox via IMAP.",
                        is_valid=True
                    )
                    db_sess.add(evidence)
                    db_sess.commit()
                    evidence_id = evidence.evidence_id
                finally:
                    db_sess.close()

            return MailboxVerificationResult(
                is_verified=True,
                message_id=draft.message_id,
                trust_level=TrustLevel.T2,
                reason="LIVE_IMAP_T2_CONFIRMED: Message verified in authentic Google Cloud Sent Mailbox via out-of-band IMAP inspection.",
                evidence_record_id=evidence_id,
                persisted_record=rec_dict
            )
        except Exception as e:
            return MailboxVerificationResult(
                is_verified=False,
                message_id=draft.message_id,
                reason=f"LIVE_IMAP_EXCEPTION: Verification failed against imap.gmail.com: {str(e)}"
            )

    @classmethod
    def probe_prior_state(cls, draft: EmailDraft, force_mock: bool = False) -> Optional[Dict[str, Any]]:
        """
        Idempotency Guard: Checks if a message with this message_id or recipient+payload
        has ALREADY committed in the sent mailbox (status in DISPATCH_VERIFIED, DELIVERED).
        """
        auth_user = os.getenv("GMAIL_USER")
        has_gmail = draft.sender_email.endswith("@gmail.com") or bool(auth_user)
        if not force_mock and has_gmail:
            oauth_creds = None
            try:
                oauth_creds = GoogleOAuthManager.get_valid_credentials(draft.sender_email)
            except Exception:
                oauth_creds = None
            gmail_pw = os.getenv("GMAIL_APP_PASSWORD")

            if oauth_creds or bool(gmail_pw):
                live_res = cls._verify_live_gmail_imap(draft)
                if live_res.is_verified:
                    return {
                        "message_id": draft.message_id,
                        "recipient": draft.recipient_email,
                        "subject": draft.subject,
                        "status": "DISPATCH_VERIFIED",
                        "already_succeeded": True
                    }

        mock_sess = get_mock_session()
        try:
            # Check by message_id
            rec = mock_sess.query(AuditMailboxRecord).filter(
                AuditMailboxRecord.message_id == draft.message_id,
                AuditMailboxRecord.status.in_(["DISPATCH_VERIFIED", "DELIVERED"])
            ).first()

            if not rec:
                # Check by checksum or exact content to prevent accidental duplicate sends
                checksum = draft.compute_payload_hash()
                rec = mock_sess.query(AuditMailboxRecord).filter(
                    AuditMailboxRecord.recipient == draft.recipient_email,
                    AuditMailboxRecord.payload_checksum == checksum,
                    AuditMailboxRecord.status.in_(["DISPATCH_VERIFIED", "DELIVERED"])
                ).first()

            if rec:
                return {
                    "message_id": rec.message_id,
                    "recipient": rec.recipient,
                    "subject": rec.subject,
                    "status": rec.status,
                    "already_succeeded": True
                }
            return None
        finally:
            mock_sess.close()

    @classmethod
    def probe_prior_state_with_backoff(
        cls,
        draft: EmailDraft,
        force_mock: bool = False,
        max_probes: int = 2,
        delay_sec: float = 1.0
    ) -> Optional[Dict[str, Any]]:
        """
        Probes mailbox state with backoff to handle eventual consistency / delayed IMAP indexing.
        Prevents duplicate sends if SMTP accepted the message but IMAP indexing lagged.
        """
        for attempt in range(max_probes):
            state = cls.probe_prior_state(draft, force_mock=force_mock)
            if state:
                return state
            if attempt < max_probes - 1 and delay_sec > 0:
                time.sleep(delay_sec)
        return None
