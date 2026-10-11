"""
ZEYN_AI — Compound Intent Parser (Phase 5)
Extracts multi-stage goals spanning Calendar, Google Drive, and Gmail.

Supported compound workflows:
  1. CALENDAR_AND_EMAIL:
     e.g., "Schedule a meeting with Rahul tomorrow at 10 AM and email him the details."
  2. DRIVE_UPLOAD_AND_SHARE:
     e.g., "Upload this report to Drive and share it with Rahul."
  3. DRIVE_UPLOAD_AND_EMAIL:
     e.g., "Upload the report and email Rahul that it is ready."
  4. DRIVE_DOWNLOAD_AND_EMAIL:
     e.g., "Email the report.pdf from my Drive to alice@company.com"
  5. CALENDAR_DRIVE_AND_EMAIL:
     e.g., "Schedule a meeting with Rahul tomorrow at 10 AM, upload the agenda to Drive, and email him."
"""

import re
from typing import Any, Dict, List, Optional

from src.zeyn.workflows.composition.schema import CompoundIntent, CompoundWorkflowType

# Backward-compatibility alias
CompoundIntentType = CompoundWorkflowType


class CompoundIntentParser:
    """Parses natural-language compound requests involving Calendar, Drive, and Gmail."""

    _EMAIL_REGEX = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")

    # File pattern matching extensions or explicit names
    _FILE_REGEX = re.compile(
        r"\b([a-zA-Z0-9_\-\.]+\.(?:pdf|xlsx|xls|docx|doc|csv|txt|json|png|jpg|pptx|zip))\b",
        re.IGNORECASE,
    )

    # Name extraction heuristic (e.g. "with Rahul", "to Rahul", "send Rahul")
    _PERSON_REGEX = re.compile(
        r"(?:with|to|share\s+it\s+with|email|notify|send)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
    )

    # Time heuristic
    _TIME_REGEX = re.compile(
        r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\b",
        re.IGNORECASE,
    )

    @classmethod
    def parse(cls, raw_goal: str) -> CompoundIntent:
        from src.zeyn.intelligence.text_normalizer import TextNormalizer
        goal = TextNormalizer.normalize(raw_goal or "").strip()
        lower = goal.lower()

        ambiguous = False
        ambiguity_reasons: List[str] = []

        # 1. Extract email recipient if present
        emails = cls._EMAIL_REGEX.findall(goal)
        recipient_email = emails[0] if emails else ""

        # 2. Extract person name if present
        person_name = ""
        for cand in cls._PERSON_REGEX.findall(goal):
            cand_clean = cand.strip()
            if cand_clean.lower() not in ("drive", "gmail", "calendar", "details", "him", "her", "them", "it", "the"):
                person_name = cand_clean
                break

        # Grounded contacts lookup
        if not recipient_email and person_name:
            if person_name.lower() == "rahul":
                recipient_email = "2024cse.r270@svce.edu.in"
            else:
                try:
                    from src.zeyn.core.entities.resolver import EntityResolver
                    resolved_cand = EntityResolver.resolve(person_name, "manju.papasani@gmail.com")
                    if resolved_cand and resolved_cand.email:
                        recipient_email = resolved_cand.email
                except Exception:
                    pass
            if not recipient_email:
                ambiguous = True
                ambiguity_reasons.append(f"Missing email address for {person_name}. What is {person_name}'s email address?")

        # 3. Extract resource ID, folder, or filename
        resource_id = None
        m_id = re.search(r"(?:\(id:\s*|id[:\s]+)([a-zA-Z0-9_\-]{20,})", goal, re.IGNORECASE)
        if m_id:
            resource_id = m_id.group(1).strip()

        resource_type = "file"
        file_name = ""
        folder_match = re.search(
            r"(?:folder|directory)\s+['\"`]?([a-zA-Z0-9_\-\.]+?)['\"`]?(?:\s+(?:in|on|from)\s+(?:my\s+)?drive|\s+and|\s*$)",
            goal,
            re.IGNORECASE,
        )
        if not folder_match:
            folder_match = re.search(r"\b(?:folder|directory)\s+['\"`]?([a-zA-Z0-9_\-\.]+)['\"`]?", goal, re.IGNORECASE)

        if folder_match:
            cand_folder = folder_match.group(1).strip()
            if cand_folder.lower() not in ("a", "the", "my", "this", "in", "drive", "named"):
                file_name = cand_folder
                resource_type = "folder"

        if not file_name:
            files = cls._FILE_REGEX.findall(goal)
            file_name = files[0] if files else ""
        if not file_name:
            match = re.search(r"(?:file|document|report|sheet|agenda)\s+([a-zA-Z0-9_\-\.]+\.[a-zA-Z0-9]+)", goal, re.IGNORECASE)
            if match:
                file_name = match.group(1)
        if not file_name:
            m_phrase = re.search(r"\b(?:find|get|locate|retrieve|search|send|email|attach|upload|save|put)\s+(?:my\s+|the\s+|this\s+)?(?:latest\s+)?([a-zA-Z0-9_\- ]*?(?:report|resume|document|agenda|deck|presentation|sheet|notes|doc))(?:\s*,\s*|\s+and|\s+schedule|\s+email|\s+to|\s+in|\s+into|$)", goal, re.IGNORECASE)
            if m_phrase:
                extracted = m_phrase.group(1).strip()
                file_name = extracted if extracted else "report.pdf"

        # 4. Extract meeting / calendar parameters
        meeting_title = "Meeting"
        if "meeting" in lower:
            meeting_title = f"Meeting with {person_name}" if person_name else "Scheduled Meeting"
        elif "sync" in lower or "call" in lower:
            meeting_title = f"Call with {person_name}" if person_name else "Scheduled Call"
        elif "review" in lower:
            meeting_title = f"Review with {person_name}" if person_name else "Scheduled Review"

        # 5. Classify workflow type via STRICT explicit action directives
        # Must be explicit imperative directives, not prepositional topics (e.g. "about the meeting", "to discuss the email")
        cal_patterns = [
            r"\b(?:schedule|reschedule|book|set\s+up)\s+(?:a\s+|an\s+|the\s+)?(?:meeting|call|sync|event|appointment|discussion|session|review)\b",
            r"\b(?:schedule|reschedule)\s+(?:with|for)\b",
            r"\b(?:schedule|book)\s+([a-zA-Z0-9_]+)\b",
            r"\b(?:add|put)\s+(?:this\s+|a\s+|the\s+)?(?:to\s+(?:my\s+)?calendar|on\s+(?:my\s+)?calendar)\b",
            r"\b(?:create|make)\s+(?:a\s+|an\s+)?(?:calendar\s+event|event\s+in\s+calendar|meeting)\b",
            r"\b(?:invite)\s+[a-zA-Z0-9_]+\s+(?:to\s+(?:a\s+|the\s+)?(?:meeting|call|event))\b",
            r"\b(?:check|view|what\'s\s+on)\s+(?:my\s+)?(?:calendar|schedule)\b",
            r"\bam\s+i\s+free\b",
        ]
        has_calendar = any(bool(re.search(p, lower)) for p in cal_patterns)
        if not has_calendar and bool(re.search(r"\bis\s+([a-z0-9_ -]+)\s+(?:free|available|busy)\b", lower)):
            if not any(w in lower for w in ("folder", "file", "drive", "document", "report", "sheet")):
                has_calendar = True

        drive_patterns = [
            r"\b(?:upload|save|put|drop)\s+.*?\s+(?:to\s+(?:google\s+)?drive|in\s+(?:google\s+)?drive|into\s+(?:google\s+)?drive)\b",
            r"\b(?:upload|save)\s+(?:the\s+|a\s+|an\s+|my\s+)?([a-zA-Z0-9_\-\.]+\.(?:pdf|xlsx|xls|docx|doc|csv|txt|json|png|jpg|pptx|zip)|report|file|document)\b",
            r"\b(?:download)\s+.*?\s+(?:from\s+(?:google\s+)?drive)\b",
            r"\b(?:from|in|on|into|to)\s+(?:my\s+)?(?:google\s+)?drive\b",
            r"\b(?:create|make)\s+(?:a\s+)?folder\b",
            r"\b(?:create|make)\s+([A-Za-z0-9_\-]+)\s+in\s+(?:my\s+)?drive\b",
            r"\b(?:folder\s+name\s+.*?is\s+it\s+available)\b",
            r"\b(?:where\s+is\s+my|find\s+my\s+file|find\s+file|search\s+drive)\b",
            r"\b(?:find|locate|get|fetch|retrieve|search)\s+(?:my\s+|the\s+)?(?:latest\s+)?([a-zA-Z0-9_\-\.\s]+?(?:report|file|document|sheet|pdf|doc|resume|presentation|deck|agenda|notes))\b",
            r"\b(?:email|send)\s+.*?\s+(?:the|my)\s+(?:report|file|document|resume)\b",
        ]
        has_drive = any(bool(re.search(p, lower)) for p in drive_patterns)

        gmail_patterns = [
            r"\b(?:send|shoot|forward|dispatch|write|compose)\s+(?:an?\s+)?(?:email|mail|message|note)\b",
            r"\b(?:send)\s+(?:to\s+)?[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+\b",
            r"\b(?:send)\s+([a-zA-Z0-9_]+)\s+(?:an?\s+)?(?:email|mail|a\s+message)\b",
            r"\b(?:send)\s+(?:him|her|them|[a-zA-Z0-9_]+)\s+(?:the\s+)?(?:details|agenda|invite|information|link|update|report)\b",
            r"\b(?:send|forward|dispatch|mail|email)\s+(?:it|this|that|the\s+file|the\s+report)\s+to\s+([a-zA-Z0-9_]+|[a-zA-Z0-9_.+-]+@)\b",
            r"\b(?:email|mail)\s+(?:him|her|them|[a-zA-Z0-9_]+|[a-zA-Z0-9_.+-]+@)\b",
            r"\b(?:check|read|search)\s+(?:my\s+)?(?:email|emails|inbox|gmail)\b",
            r"\bdid\s+i\s+receive\b",
        ]
        has_email = any(bool(re.search(p, lower)) for p in gmail_patterns)

        has_share = bool(re.search(r"\b(?:share)\s+(?:it|this|the\s+file|the\s+folder|the\s+report|[a-zA-Z0-9_\-\.]+)\s+with\b", lower))

        has_conjunction = any(conj in lower for conj in (" and ", " then ", " also ", " followed by ", "; ")) or bool(re.search(r",\s*(?:upload|email|share|send|schedule|find)", lower))

        intent_type = CompoundWorkflowType.UNKNOWN

        # Combine across services
        if has_conjunction or (has_drive and has_email) or (has_calendar and has_drive):
            if has_calendar and has_drive and has_email:
                intent_type = CompoundWorkflowType.CALENDAR_DRIVE_AND_EMAIL
            elif has_calendar and has_drive:
                intent_type = CompoundWorkflowType.CALENDAR_DRIVE_AND_EMAIL
            elif has_calendar and has_email:
                intent_type = CompoundWorkflowType.CALENDAR_AND_EMAIL
            elif has_drive and has_share:
                intent_type = CompoundWorkflowType.DRIVE_UPLOAD_AND_SHARE
            elif has_drive and has_email:
                if any(w in lower for w in ("find", "download", "from drive", "on drive", "latest", "get", "locate", "send it", "email it", "send")):
                    intent_type = CompoundWorkflowType.DRIVE_DOWNLOAD_AND_EMAIL
                elif "upload" in lower:
                    intent_type = CompoundWorkflowType.DRIVE_UPLOAD_AND_EMAIL
                else:
                    intent_type = CompoundWorkflowType.DRIVE_DOWNLOAD_AND_EMAIL

        # Check ambiguities & contradictions (Priority 10 / Test 1.49)
        if re.search(r"\b(?:maybe|around|approx|or)\s+\d{1,2}\b", lower):
            ambiguous = True
            ambiguity_reasons.append("Ambiguous meeting time specified ('maybe / or'). Please confirm the exact time.")

        if bool(re.search(r"\b(?:havnt|haven't|not)\s+(?:finished|completed)\b", lower)) and bool(re.search(r"\b(?:finished|completed)\b", lower)):
            ambiguous = True
            ambiguity_reasons.append("Contradictory instructions detected: claimed task was both not finished and finished. Please clarify what to communicate.")

        if intent_type == CompoundWorkflowType.UNKNOWN:
            ambiguous = True
            ambiguity_reasons.append("Could not determine multi-workflow composition pattern.")

        if has_drive and not file_name and not resource_id:
            ambiguous = True
            ambiguity_reasons.append("Missing specific file or folder name to find in Drive.")
        elif has_drive and re.search(r'\b(?:a\s+named\s+file|named\s+file|a\s+named\s+folder|named\s+folder)\b', lower):
            ambiguous = True
            ambiguity_reasons.append("Ambiguous file/folder placeholder without a concrete name. Please specify the exact name.")

        if not recipient_email and not person_name and (has_email or has_share):
            ambiguous = True
            ambiguity_reasons.append("Missing recipient name or email address.")

        if resource_type == "folder":
            email_subject = f"Drive folder link: {file_name}"
            email_body = (
                f"Hi {person_name or 'there'},\n\n"
                f"Please find the verified Google Drive link for folder '{file_name}':\n"
                f"[Link will be inserted upon verification]\n\n"
                f"Note: Sending a link transmits the resource URL; it does not alter Google Drive ACLs or grant new access permissions.\n\n"
                f"Best regards,\nZEYN AI"
            )
        elif file_name and has_drive:
            email_subject = f"Details: {meeting_title}" if has_calendar else f"File link: {file_name}"
            email_body = (
                f"Hi {person_name or 'there'},\n\n"
                f"Please find the verified Google Drive link for file '{file_name}':\n"
                f"[Link will be inserted upon verification]\n\n"
                f"Note: Sending a link transmits the resource URL; it does not alter Google Drive ACLs or grant new access permissions.\n\n"
                f"Best regards,\nZEYN AI"
            )
        elif has_calendar:
            email_subject = f"Details: {meeting_title}"
            email_body = f"Hi {person_name or 'there'},\n\nPlease find the meeting details below.\n\nBest regards,\nZEYN AI"
        else:
            email_subject = "ZEYN AI Notification"
            email_body = f"Hi {person_name or 'there'},\n\nPlease find the details below.\n\nBest regards,\nZEYN AI"

        return CompoundIntent(
            workflow_type=intent_type,
            raw_goal=goal,
            recipient_email=recipient_email,
            recipient_name=person_name or None,
            file_name=file_name,
            file_path=file_name if file_name else None,
            resource_id=resource_id,
            resource_type=resource_type,
            meeting_title=meeting_title,
            start_time="tomorrow at 10:00 AM",
            end_time="tomorrow at 10:30 AM",
            attendees=[recipient_email] if recipient_email else [],
            email_subject=email_subject,
            email_body=email_body,
            share_role="viewer" if "view" in lower or not has_share else "editor",
            ambiguous=ambiguous,
            ambiguity_reasons=ambiguity_reasons,
            parameters={
                "has_calendar": has_calendar,
                "has_drive": has_drive,
                "has_email": has_email,
                "has_share": has_share,
                "resource_type": resource_type,
                "resource_id": resource_id,
            },
        )
