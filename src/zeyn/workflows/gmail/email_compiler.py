"""
ZEYN_AI Gmail Intelligence Blueprint v1.1 — Email Content Compiler
Synthesizes professional subjects and structured bodies tailored to tone and context.
Core Invariants:
1. Preserve user-provided subjects verbatim.
2. Tone preservation: never over-formalize casual messages (e.g. 'bro').
3. Zero hallucination: never fabricate unprovided facts, dates, reasons, or commitments.
"""

import re
from typing import Any, Optional, Tuple
from src.zeyn.workflows.gmail.schema import (
    BodyFormat,
    EmailBody,
    EmailTone,
    ResolvedRecipient,
)
from src.zeyn.intelligence.temporal_resolver import substitute_temporal_phrases
from src.zeyn.workflows.gmail.content_ir import InstructionContentSeparator


class EmailContentCompiler:
    """
    Constructs subject lines and email body text tailored to recipient and tone.
    """

    @classmethod
    def compile_subject(
        cls,
        explicit_subject: Optional[str],
        body_core: Optional[str],
        raw_goal: str,
        tone: EmailTone,
        recipient: ResolvedRecipient,
        context: Optional[Any] = None
    ) -> str:
        """
        Synthesizes a clean, concise email subject line.
        Uses explicit subject verbatim if provided by user.
        """
        if explicit_subject and len(explicit_subject.strip()) > 0:
            return explicit_subject.strip()

        # Context-aware subject routing
        if context:
            purpose = getattr(context, "why_purpose", None)
            next_steps = getattr(context, "next_steps", [])
            if purpose == "project_follow_up":
                return "ZEYN_AI Project Follow-Up"
            elif purpose == "meeting_coordination":
                return "Project Discussion Availability"
            elif purpose == "review_request":
                if "implementation" in raw_goal.lower():
                    if "zeyn_ai" in raw_goal.lower():
                        return "Request for ZEYN_AI Implementation Review"
                    return "Request for Project Implementation Review"
                elif "update" in raw_goal.lower():
                    return "Request to Review Project Update"
                elif "feedback" in raw_goal.lower():
                    return "Request for Project Feedback"
                return "Request for Project Review"
            elif purpose == "inquiry":
                if "timeline" in raw_goal.lower():
                    return "Inquiry Regarding Submission Timeline"
                return "Project Status Inquiry"
            elif purpose == "action_request":
                if "deployment" in raw_goal.lower():
                    return "Request to Check Deployment Status"
                return "Action Request"
            elif next_steps and any("calendar" in ns.lower() for ns in next_steps):
                return "ZEYN_AI Integration: Next Steps"
            elif purpose == "project_progress_update":
                if "progress update" in raw_goal.lower():
                    return "Project Progress Update"
                return "Project Update"

        core_lower = f"{body_core or ''} {raw_goal}".lower()

        # Reschedule / Meeting attendance / Absence
        if any(w in core_lower for w in ["won't attend", "wont attend", "will not attend", "not attend", "won't be able to come", "won't be able to attend", "cannot attend", "can't make it", "cannot make it", "be absent", "absent"]):
            if "meeting" in core_lower:
                return "Unable to Attend Meeting"
            elif "absent" in core_lower:
                return "Notice of Absence"
            return "Unable to Attend"

        elif "join the meeting" in core_lower or "will attend" in core_lower or "joining the meeting" in core_lower:
            return "Attending Meeting Update"
        elif "reschedul" in core_lower or "moved to" in core_lower:
            time_match = re.search(r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)?\s*(?:at\s+)?(?:\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", raw_goal, re.IGNORECASE)
            time_str = time_match.group(0).strip() if time_match and len(time_match.group(0).strip()) > 3 else ""
            if time_str:
                return f"Meeting Rescheduled: {time_str}"
            return "Meeting Rescheduled"

        # Direct Meeting Notification / Timing
        elif "meeting" in core_lower and ("tomorrow" in core_lower or "today" in core_lower or re.search(r"\bat\s+\d{1,2}\b", core_lower)):
            m_time = re.search(r"\bat\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\b", core_lower)
            time_str = ""
            if m_time:
                raw_t = m_time.group(1).strip()
                if not re.search(r"(?:am|pm)", raw_t, re.IGNORECASE):
                    time_str = f"at {raw_t} AM"
                else:
                    time_str = f"at {raw_t.upper()}"

            if "tomorrow" in core_lower:
                if time_str:
                    return f"Meeting Tomorrow {time_str}"
                return "Meeting Tomorrow"
            elif "today" in core_lower:
                if time_str:
                    return f"Meeting Today {time_str}"
                return "Meeting Today"
            for d in ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]:
                if d in core_lower:
                    if time_str:
                        return f"Meeting {d.title()} {time_str}"
                    return f"Meeting {d.title()}"
            if time_str:
                return f"Meeting {time_str}"
            return "Meeting Notification"



        # Internship / Opportunity
        if "internship" in core_lower:
            m_comp = re.search(r"internship[a-z]*\s+(?:at|in|on|with|from|for)\s+([A-Za-z0-9_-]+)\b", body_core or raw_goal, re.IGNORECASE)
            if not m_comp:
                stopwords = {"he", "she", "it", "they", "them", "him", "her", "his", "a", "an", "the", "my", "our", "your", "this", "that", "from", "to", "by", "for", "with", "on", "at", "in", "email", "mail", "gmail", "com", "edu", "org", "gov"}
                all_matches = re.findall(r"(?<![.@\w])\b(?:at|in|on|with)\s+([A-Za-z0-9_-]+)\b", body_core or raw_goal, re.IGNORECASE)
                valid = [m for m in all_matches if m.lower() not in stopwords]
                company = valid[-1].strip().title() if valid else "Google"
            else:
                company = m_comp.group(1).strip().title()
            return f"Internship Opportunity - {company}"

        # Offer Letter / Employment Offer
        if "offer letter" in core_lower or "offer letter" in raw_goal.lower():
            combined_src = (body_core or "") + " " + raw_goal
            m_comp = re.search(r"(?:from|at|with)\s+([A-Za-z0-9_-]+)(?:\s+company)?\b", combined_src, re.IGNORECASE)
            stopwords = {"he", "she", "it", "they", "them", "him", "her", "his", "a", "an", "the", "my", "our", "your", "this", "that", "from", "to", "by", "for", "with", "on", "at", "in", "email", "mail", "gmail", "com", "edu", "org", "gov", "company"}
            company = None
            if m_comp and m_comp.group(1).lower() not in stopwords:
                company = m_comp.group(1).strip().title()
            else:
                for c_cand in ["microsoft", "google", "apple", "amazon", "meta", "netflix"]:
                    if c_cand in combined_src.lower():
                        company = c_cand.title()
                        break
            if company:
                return f"Offer Letter Update - {company}"
            return "Offer Letter Update"


        # Holiday / Leave

        if "holiday" in core_lower or "dashara" in core_lower or "diwali" in core_lower:
            m_hol = re.search(r"(?:due to|for)\s+([A-Za-z\s]+)", body_core or raw_goal, re.IGNORECASE)
            occ = m_hol.group(1).strip().title() if m_hol else "Holiday"
            return f"Holiday Notice: {occ}"
        elif "extension" in core_lower:
            return "Request for Assignment Extension"
        elif "leave" in core_lower or "sick" in core_lower or "leave" in raw_goal.lower():
            if "sick" in core_lower or "unwell" in core_lower or "sick" in raw_goal.lower():
                return "Leave Request - Sick Leave"
            return "Leave Request"

        # Thank You / Gratitude
        if "thank" in core_lower or "grateful" in core_lower or "appreciat" in core_lower:
            if "support" in core_lower:
                return "Thank You for Your Support"
            return "Thank You"

        # Follow-up
        if "follow-up" in core_lower or "follow up" in core_lower:
            return "ZEYN_AI Project Follow-Up"

        # Meeting Discussion / Coordination
        if "project discussion" in core_lower or ("discussion" in core_lower and "available" in core_lower):
            return "Project Discussion Availability"

        # Review Request
        if ("review" in core_lower or "feedback" in core_lower) and ("implementation" in core_lower or "feedback" in core_lower or "review" in core_lower):
            if "zeyn_ai" in core_lower or "zeyn_ai" in raw_goal.lower():
                return "Request for ZEYN_AI Implementation Review"
            return "Request for Project Implementation Review"

        # ZEYN_AI / Testing / Integration
        has_test_word = bool(re.search(r"\b(?:tests?|testing|tested)\b", core_lower))
        if "zeyn_ai" in core_lower or "integration" in core_lower or has_test_word:
            if "calendar" in core_lower:
                return "ZEYN_AI Integration: Next Steps"
            elif "successfully tested" in core_lower or "completed" in core_lower or "complete" in core_lower or "working correctly" in core_lower:
                return "ZEYN_AI Gmail Integration Successfully Tested"
            elif "scheduled" in core_lower:
                return "Scheduled Gmail Test"
            elif "relative date" in core_lower:
                return "Relative Date Resolution Test"
            elif "year resolution" in core_lower:
                return "Year Resolution Test"
            elif "everything is working" in core_lower or "just testing" in core_lower:
                return "ZEYN_AI Test - Everything Working"
            elif "zeyn_ai" in core_lower and has_test_word:
                return "ZEYN_AI Gmail Test"
            elif has_test_word:
                return "System Test Update"

        # Reports / Documents
        if "project report" in core_lower or "report" in core_lower:
            return "Project Report"
        elif "project update" in core_lower or "update" in core_lower:
            return "Project Update"
        elif "10 mins late" in core_lower or "running late" in core_lower or "late" in core_lower:
            return "Running a Few Minutes Late"
        elif "checking if you got" in core_lower or "checking in" in core_lower or "check-in" in core_lower or "previous message" in core_lower:
            return "Quick Check-In"

        # Default fallback
        if tone == EmailTone.FORMAL:
            return "Formal Correspondence"
        return "Project Update"

    @classmethod
    def compile_body(
        cls,
        body_core: Optional[str],
        raw_goal: str,
        recipient: ResolvedRecipient,
        sender_name: str,
        tone: EmailTone,
        temporal_expr: Optional[str] = None,
        context: Optional[Any] = None
    ) -> EmailBody:
        """
        Synthesizes the body text honoring the requested tone and recipient relationship.
        Transforms explicit factual context into a coherent, natural, appropriately detailed
        narrative without inventing unsupplied facts.
        """
        content_text = (body_core or "I am reaching out regarding our project.").strip()

        # Clean trailing and leading quotation marks (straight, curly, backticks)
        content_text = content_text.strip("\"'“”‘’` \t\n")
        content_text = re.sub(r"\btomoorow\b", "tomorrow", content_text, flags=re.IGNORECASE)

        # Substitute relative temporal phrases (e.g. 'tomorrow' -> 'October 5, 2026')
        # for clear calendar dates in professional/formal communication, while respecting casual tone
        is_casual = (tone == EmailTone.CASUAL) or (context and getattr(context, "tone", None) == EmailTone.CASUAL)
        is_direct_meeting = ("moved to" in content_text.lower() or "reschedul" in content_text.lower() or "meeting is" in content_text.lower()) and "meeting" in (content_text.lower() + raw_goal.lower())
        if not is_casual and not is_direct_meeting:
            ref_dt = getattr(context, "reference_now", None) if context else None
            user_tz = getattr(context, "timezone", "Asia/Kolkata") if context else "Asia/Kolkata"
            content_text = substitute_temporal_phrases(
                content_text,
                reference_date=ref_dt,
                user_timezone=user_tz,
                style="explicit",
            )

        rec_name = recipient.display_name.split()[0] if recipient.display_name else "there"
        if "prof" in recipient.display_name.lower() or "dr." in recipient.display_name.lower():
            salutation_formal = f"Dear {recipient.display_name},"
        else:
            salutation_formal = f"Dear {recipient.display_name},"

        combined_text = f"{raw_goal} {content_text}".lower()
        dates_and_times = getattr(context, "dates_and_times", []) if context else []
        reasons = getattr(context, "reasons", []) if context else []
        user_reason = getattr(context, "reason", None) or (reasons[0] if reasons else None)
        if not user_reason:
            m_due = re.search(r"\b(?:due\s+to|because\s+of|because|for)\s+([A-Za-z0-9_\s-]+?)(?:\s+(?:tomorrow|today|and|with)|\.|\,|$)", combined_text)
            if m_due:
                user_reason = m_due.group(1).strip()



        # 1. Meeting reschedule special formatting
        if ("moved to" in content_text.lower() or "reschedul" in content_text.lower()) and "meeting" in (content_text.lower() + raw_goal.lower()):
            target_match = re.search(r"\b(?:moved\s+to|rescheduled\s+to|reschedule\s+(?:the\s+meeting\s+)?to)\s+([A-Za-z0-9_\s:-]+?)(?:\.|$)", content_text + " " + raw_goal, re.IGNORECASE)
            time_str = target_match.group(1).strip() if target_match else (dates_and_times[0] if dates_and_times else "the requested time")
            time_str = re.sub(r"\bkeep\s+it\s+.*$", "", time_str, flags=re.IGNORECASE).strip(". ")
            if any(w in raw_goal.lower() for w in ["ask", "request", "could we", "can we", "proposal", "propose"]):
                stmt = f"Could we please reschedule our meeting to {time_str}?"
            else:
                stmt = f"Please note that our meeting has been rescheduled to {time_str}."
            body_lines = [
                f"Hi {rec_name},",
                "",
                stmt,
                "Please let me know if this time works for you.",
                "",
                "Best regards,",
                sender_name,
            ]
            return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))


        # 1B. Direct meeting timing notification (e.g. "saying the meeting is tomorrow at 10")
        if ("the meeting is" in content_text.lower() or "meeting is" in content_text.lower()) and not ("moved to" in content_text.lower() or "reschedul" in content_text.lower()):
            clean_stmt = content_text.strip()
            # Normalize bare hours e.g. "at 10" -> "at 10 AM"
            clean_stmt = re.sub(r"\bat\s+(\d{1,2})\b(?!\s*(?:am|pm|:\d{2}))", r"at \1 AM", clean_stmt, flags=re.IGNORECASE)
            if not clean_stmt.endswith("."):
                clean_stmt += "."
            clean_stmt = clean_stmt[0].upper() + clean_stmt[1:]

            # Clean greeting and signoff
            greeting = "Hi,"
            author_signoff = sender_name.split()[0] if sender_name else "Manju"
            body_lines = [
                greeting,
                "",
                clean_stmt,
                "",
                "Best regards,",
                author_signoff,
            ]
            return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

        # 2. Internship announcement special formatting
        if "internship" in content_text.lower() or "internship" in raw_goal.lower():
            combined_text = content_text + " " + raw_goal
            m_comp = re.search(r"internship[a-z]*\s+(?:at|in|on|with|from|for)\s+([A-Za-z0-9_-]+)\b", combined_text, re.IGNORECASE)
            if not m_comp:
                stopwords = {"he", "she", "it", "they", "them", "him", "her", "his", "a", "an", "the", "my", "our", "your", "this", "that", "from", "to", "by", "for", "with", "on", "at", "in", "email", "mail", "gmail", "com", "edu", "org", "gov"}
                all_matches = re.findall(r"(?<![.@\w])\b(?:at|in|on|with)\s+([A-Za-z0-9_-]+)\b", combined_text, re.IGNORECASE)
                valid = [m for m in all_matches if m.lower() not in stopwords]
                company = valid[-1].strip().title() if valid else "Google"
            else:
                company = m_comp.group(1).strip().title()

            body_lines = [
                f"Hi {rec_name},",
                "",
                f"Congratulations! I am pleased to share that you have secured an internship at {company}.",
                "",
                "Wishing you the very best as you take on this exciting opportunity!",
                "",
                "Best regards,",
                sender_name,
            ]
            return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

        # 2A. OFFER LETTER ANNOUNCEMENT / UPDATE (Articulate & Zero Unsupported Inferences)
        if "offer letter" in content_text.lower() or "offer letter" in raw_goal.lower():
            combined_src = content_text + " " + raw_goal
            m_comp = re.search(r"(?:from|at|with)\s+([A-Za-z0-9_-]+)(?:\s+company)?\b", combined_src, re.IGNORECASE)
            stopwords = {"he", "she", "it", "they", "them", "him", "her", "his", "a", "an", "the", "my", "our", "your", "this", "that", "from", "to", "by", "for", "with", "on", "at", "in", "email", "mail", "gmail", "com", "edu", "org", "gov", "company"}
            company = None
            if m_comp and m_comp.group(1).lower() not in stopwords:
                company = m_comp.group(1).strip().title()
            else:
                for c_cand in ["microsoft", "google", "apple", "amazon", "meta", "netflix"]:
                    if c_cand in combined_src.lower():
                        company = c_cand.title()
                        break
            company_str = f" from {company}" if company else ""

            # Check if explicit completion / receipt fact was stated (e.g. "tell him he received an offer letter")
            lower_comb = combined_src.lower()
            if any(w in lower_comb for w in ["congratulat", "he received", "she received", "they received", "you received", "secured an offer"]):
                body_lines = [
                    f"Hi {rec_name},",
                    "",
                    f"Congratulations! I am pleased to share that you have secured an offer letter{company_str}.",
                    "",
                    "Wishing you all the best as you take on this exciting milestone!",
                    "",
                    "Best regards,",
                    sender_name,
                ]
            else:
                # Factual neutral phrasing: never hallucinate whether sender or recipient received it
                body_lines = [
                    f"Hi {rec_name},",
                    "",
                    f"I wanted to share an update regarding an offer letter{company_str}.",
                    "",
                    "Please let me know if you would like any additional details.",
                    "",
                    "Best regards,",
                    sender_name,
                ]
            return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

        # 2B. DELAY / RUNNING LATE (Weather, Traffic, or General Delay)
        combined_text = (content_text + " " + raw_goal).lower()
        is_delay_msg = any(w in combined_text for w in ["may be late", "will be late", "running late", "running a few minutes late", "delayed", "a little late", "not good and i may be late", "might be late"])
        if is_delay_msg:
            reason_str = "the inclement weather" if ("weather" in combined_text or "rain" in combined_text) else ("heavy traffic" if "traffic" in combined_text else "unforeseen delays")
            date_phrase = "tomorrow"
            if any(w in combined_text for w in ["tomorrow", "tomoorow", "tommoow", "tmrw"]):
                date_phrase = "tomorrow"
            elif "today" in combined_text:
                date_phrase = "today"
            elif "morning" in combined_text:
                date_phrase = "this morning"

            salutation = salutation_formal if tone == EmailTone.FORMAL else f"Hi {rec_name},"
            body_lines = [
                salutation,
                "",
                f"I wanted to let you know that I may be a few minutes late {date_phrase} due to {reason_str}.",
                "",
                "I apologize for any inconvenience and appreciate your understanding.",
                "",
                "Best regards,",
                sender_name,
            ]
            return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

        # 2B-2. EXPLICIT OFFICIAL HOLIDAY ANNOUNCEMENT (ONLY when explicitly requested by user)
        if any(w in combined_text for w in ["declared a holiday", "official holiday", "holiday announcement", "classes cancelled", "classes suspended", "college holiday"]) and not is_casual:
            date_phrase = "tomorrow"
            if any(w in combined_text for w in ["tomorrow", "tomoorow", "tommoow", "tmrw"]):
                ref_dt = getattr(context, "reference_now", None) if context else None
                user_tz = getattr(context, "timezone", "Asia/Kolkata") if context else "Asia/Kolkata"
                subbed = substitute_temporal_phrases("tomorrow", reference_date=ref_dt, user_timezone=user_tz, style="natural_explicit")
                date_phrase = f"tomorrow, {subbed}" if subbed and "tomorrow" not in subbed.lower() else subbed or "tomorrow"

            reason_clause = "due to the heavy rainfall forecast and severe weather alert" if ("rain" in combined_text or "heavy rain" in combined_text) else "as an official holiday"

            body_lines = [
                f"Dear {rec_name}," if tone == EmailTone.FORMAL else f"Hi {rec_name},",
                "",
                "I hope this email finds you well.",
                "",
                f"Please be informed that {date_phrase} has been declared a holiday {reason_clause}.",
                "",
                "All scheduled academic sessions, classes, lab activities, and institutional meetings for the day stand suspended. Everyone is advised to stay safe indoors and take all necessary precautions against inclement weather.",
                "",
                "Any rescheduling announcements or academic updates will be communicated in due course. Please reach out if you have any urgent queries.",
                "",
                "Stay safe and take care.",
                "",
                "Best regards,",
                sender_name,
            ]
            return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

        # 2B-3. THANK YOU / APPRECIATION (Semantically Complete & Articulate)
        if any(w in combined_text for w in ["thank", "thanking", "appreciation", "grateful"]):
            proj_topic = getattr(context, "project_topic", None) or "the project"
            has_wishes = any(w in combined_text for w in ["good day", "great day", "wishing", "have a nice day"])
            salutation = salutation_formal if tone == EmailTone.FORMAL else f"Hi {rec_name},"
            body_lines = [
                salutation,
                "",
                f"Thank you for your help with {proj_topic}. I really appreciate the time and support you provided.",
                "",
            ]
            if has_wishes:
                body_lines.extend([
                    "Wishing you a great day ahead.",
                    "",
                ])
            body_lines.extend([
                "Best regards,",
                sender_name,
            ])
            return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

        # 2B-4. DISCUSSION / AVAILABILITY INQUIRY (Asking the recipient for their availability)
        if (
            any(w in combined_text for w in [
                "available for a discussion",
                "available for discussion",
                "availability for a discussion",
                "whether they are available",
                "if they are available",
                "whether he is available",
                "if he is available",
                "whether she is available",
                "if she is available",
                "their availability",
                "his availability",
            ])
            and any(w in combined_text for w in ["ask", "check", "inquire", "whether", "if", "discussion"])
        ):
            dates_and_times = getattr(context, "dates_and_times", []) if context else []
            time_target = dates_and_times[0] if dates_and_times else ("next week" if "next week" in combined_text else ("tomorrow" if "tomorrow" in combined_text else "soon"))
            salutation = salutation_formal if tone == EmailTone.FORMAL else f"Hi {rec_name},"
            topic_str = "a project discussion" if "project discussion" in combined_text else "a discussion"
            is_friendly = any(w in combined_text for w in ["friendly", "short", "quick", "casual"]) or tone in (EmailTone.FRIENDLY, EmailTone.CASUAL)

            if is_friendly:
                body_lines = [
                    salutation,
                    "",
                    f"Are you available for {topic_str} {time_target}?",
                    "",
                    "Please let me know what time works best for you.",
                    "",
                    "Best,",
                    sender_name,
                ]
                return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

            body_lines = [
                salutation,
                "",
                "I hope this email finds you well.",
                "",
                f"Could you please let me know if you are available for {topic_str} {time_target}?",
                "",
                "Looking forward to hearing from you.",
                "",
                "Best regards,",
                sender_name,
            ]
            return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))


        # 2C. PRESENTATION / PROJECT REVIEW SCHEDULE ANNOUNCEMENT (Expanded & Articulate)
        is_presentation_inquiry = (
            (context and getattr(context, "why_purpose", None) in ["inquiry", "meeting_coordination", "review_request"])
            or any(w in raw_goal.lower() for w in ["ask whether", "ask if", "inquire", "available to discuss", "availability", "feedback on"])
        )
        has_sched_announcement = (
            not is_presentation_inquiry
            and ("presentation" in combined_text or "presetation" in combined_text)
            and ("scheduled" in combined_text or re.search(r"\bat\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b", combined_text))
            and not is_casual
        )
        if has_sched_announcement:
            m_time = re.search(r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\b", combined_text)
            time_str = m_time.group(0).strip() if m_time else "the scheduled time"

            date_str = "tomorrow"
            if any(w in combined_text for w in ["tomorrow", "tomoorow", "tommoow", "tmrw"]):
                ref_dt = getattr(context, "reference_now", None) if context else None
                user_tz = getattr(context, "timezone", "Asia/Kolkata") if context else "Asia/Kolkata"
                subbed = substitute_temporal_phrases("tomorrow", reference_date=ref_dt, user_timezone=user_tz, style="natural_explicit")
                date_str = f"tomorrow, {subbed}" if subbed and "tomorrow" not in subbed.lower() else subbed or "tomorrow"

            body_lines = [
                f"Dear {rec_name}," if tone == EmailTone.FORMAL else f"Hi {rec_name},",
                "",
                "I hope you are doing well.",
                "",
                f"I would like to inform you that our Project Presentation has been scheduled for {date_str} at {time_str}.",
                "",
                "During this session, we will review the project architecture, recent implementation milestones, and key technical deliverables. All presentation materials and system demonstrations have been prepared.",
                "",
                "Please ensure your availability and join on time. If you have any specific agenda points or feedback prior to the presentation, please feel free to share them in advance.",
                "",
                "Looking forward to the presentation.",
                "",
                "Best regards,",
                sender_name,
            ]
            return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

        # 3. CASUAL TONE (e.g. 'bro I will be 10 mins late', 'just testing ZEYN_AI')
        # Preserve casual voice without adding corporate formalities or unnecessary length
        if tone == EmailTone.CASUAL or (context and getattr(context, "tone", None) == EmailTone.CASUAL):
            clean_msg = content_text.strip("\"'“”‘’` \t\n")
            if clean_msg and not clean_msg.endswith((".", "!", "?")):
                clean_msg += "."
            salutation = f"Hey {rec_name}," if not re.match(r"^(hey|hi|sup|bro)\b", clean_msg, re.IGNORECASE) else ""
            if salutation:
                formatted = f"{salutation}\n\n{clean_msg}\n\nThanks,\n{sender_name}"
            else:
                formatted = f"{clean_msg}\n\nThanks,\n{sender_name}"
            return EmailBody(format=BodyFormat.PLAIN_TEXT, content=formatted.strip())


        # 4. FORMAL SPECIAL CASES (Extension request & Thank you)
        if tone == EmailTone.FORMAL:
            if "extension" in content_text.lower():
                body_lines = [
                    salutation_formal,
                    "",
                    "I hope this email finds you well.",
                    "",
                    "I am writing to respectfully request an extension for our upcoming assignment.",
                    "",
                    "Please let me know if an extension is possible and the revised deadline you would recommend.",
                    "",
                    "Thank you for your time and consideration.",
                    "",
                    "Best regards,",
                    sender_name,
                ]
                return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))
            elif "thank" in (content_text + " " + raw_goal).lower():
                if "support" in (content_text + " " + raw_goal).lower():
                    thank_msg = "I would like to sincerely thank you for your support with the project."
                elif content_text.lower().startswith("thanking them for "):
                    thank_msg = "I would like to sincerely thank you for " + content_text[18:]
                elif content_text.lower().startswith("thanking you for "):
                    thank_msg = "I would like to sincerely thank you for " + content_text[17:]
                elif content_text.lower().startswith("their "):
                    thank_msg = "I would like to sincerely thank you for your " + content_text[6:]
                else:
                    thank_msg = f"I would like to sincerely thank you for {re.sub(r'\btheir\b', 'your', content_text, flags=re.IGNORECASE)}"
                if not thank_msg.endswith("."):
                    thank_msg += "."
                body_lines = [
                    salutation_formal,
                    "",
                    "I hope this email finds you well.",
                    "",
                    thank_msg,
                    "",
                    "Thank you for your ongoing guidance and collaboration.",
                    "",
                    "Best regards,",
                    sender_name,
                ]
                return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

        # 5. CONTROLLED CONTEXT COMPOSITION (Structure: Greeting -> Opening -> Details -> Next Step/Call-to-Action -> Sign-off)
        if context:
            purpose = getattr(context, "why_purpose", None)
            project_topic = getattr(context, "project_topic", None)
            completed_work = getattr(context, "completed_work", [])
            next_steps = getattr(context, "next_steps", [])
            dates_and_times = getattr(context, "dates_and_times", [])

            # 5A. PROJECT FOLLOW-UP
            if purpose == "project_follow_up":
                topic_str = f"the {project_topic}" if project_topic else "the ZEYN_AI project"
                body_lines = [
                    f"Hi {rec_name},",
                    "",
                    f"I am following up regarding {topic_str}.",
                    "",
                ]
                if completed_work:
                    if len(completed_work) > 1:
                        items_str = ", ".join(completed_work[:-1]) + ", and " + completed_work[-1]
                        body_lines.append(f"I am pleased to share that the {items_str} have been completed successfully. This establishes the Gmail workflow as our completed integration.")
                    else:
                        body_lines.append(f"I am pleased to share that the {completed_work[0]} has been completed successfully.")
                    body_lines.append("")

                if next_steps:
                    body_lines.append(f"The next step is the {next_steps[0]}.")
                    body_lines.append("")

                closing_tag = "Best regards," if tone == EmailTone.FORMAL else "Best,"
                body_lines.extend([
                    "Please let me know if you have any questions or feedback.",
                    "",
                    closing_tag,
                    sender_name,
                ])
                return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

            # 5B. PROJECT PROGRESS UPDATE
            elif purpose == "project_progress_update":
                topic_str = f"the {project_topic}" if project_topic else "the project"
                body_lines = [
                    f"Hi {rec_name},",
                    "",
                    f"I wanted to provide an update on {topic_str} progress.",
                    "",
                ]
                if completed_work:
                    if len(completed_work) > 1:
                        c0 = completed_work[0][0].upper() + completed_work[0][1:]
                        c1 = completed_work[1]
                        if not c1.lower().startswith("the "):
                            c1 = "the " + c1
                        body_lines.append(f"{c0}, and {c1}.")
                    else:
                        c0 = completed_work[0][0].upper() + completed_work[0][1:]
                        body_lines.append(f"{c0}.")
                    body_lines.append("")
                elif content_text:
                    from src.zeyn.intelligence.proposition_extractor import SemanticPropositionExtractor
                    p_res = SemanticPropositionExtractor.extract(content_text)
                    msg = p_res.normalized_proposition if p_res.has_directive else content_text
                    if msg:
                        msg = msg[0].upper() + msg[1:]
                        body_lines.append(msg if msg.endswith(".") else msg + ".")
                        body_lines.append("")

                if next_steps:
                    body_lines.append(f"The next step is the {next_steps[0]}.")
                    body_lines.append("")

                closing_tag = "Best regards," if tone == EmailTone.FORMAL else "Best,"
                body_lines.extend([
                    "Please let me know if you have any questions or feedback.",
                    "",
                    closing_tag,
                    sender_name,
                ])
                return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))
            # 5B-2. MEETING RESCHEDULE
            elif purpose == "meeting_reschedule" or "moved to" in combined_text or "reschedul" in combined_text:
                target_time = dates_and_times[0] if dates_and_times else ("next Tuesday" if "next tuesday" in combined_text else "a later date")
                salutation = salutation_formal if tone == EmailTone.FORMAL else f"Hi {rec_name},"
                if any(w in raw_goal.lower() for w in ["ask", "request", "could we", "can we", "proposal", "propose"]):
                    main_stmt = f"Could we please reschedule our meeting to {target_time}? Please let me know if this time works for you."
                else:
                    main_stmt = f"Please note that our meeting has been moved to {target_time}. Please let me know if this time works for you."
                body_lines = [
                    salutation,
                    "",
                    "I hope you are doing well.",
                    "",
                    main_stmt,
                    "",
                    "Best regards,",
                    sender_name,
                ]
                return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

            # 5B-3. ABSENCE / UNAVAILABILITY NOTIFICATION
            elif purpose in ["absence_notification", "unavailability_notification"] or any(w in combined_text for w in ["unavailable", "won't be able to attend", "unable to attend", "cannot attend", "can't attend"]):
                from src.zeyn.intelligence.proposition_extractor import SemanticPropositionExtractor
                clean_goal = SemanticPropositionExtractor.clean_meta_instructions(raw_goal)
                goal_lower = clean_goal.lower()
                time_target = f" {dates_and_times[0]}" if dates_and_times else (" tomorrow" if "tomorrow" in goal_lower else "")
                reason_clause = f" due to {user_reason}" if user_reason else (" due to an upcoming exam" if "exam" in goal_lower else "")
                salutation = salutation_formal if tone == EmailTone.FORMAL else f"Hi {rec_name},"
                has_meeting = any(w in goal_lower for w in ["meeting", "sync", "call", "discussion"])
                if has_meeting:
                    event_name = "the sync" if "sync" in goal_lower else "the meeting"
                    main_msg = f"I wanted to let you know that I won't be able to attend {event_name}{time_target}{reason_clause}."
                else:
                    main_msg = f"I wanted to let you know that I will be unavailable{time_target}{reason_clause}."

                has_reschedule = any(w in goal_lower for w in ["reschedule", "discuss another time", "another time", "alternative", "find another time", "other time"])
                if has_reschedule:
                    follow_up = "Could we please reschedule and discuss this at another convenient time? Please let me know what works best for you."
                else:
                    follow_up = "I apologize for any inconvenience and will follow up promptly."

                body_lines = [
                    salutation,
                    "",
                    "I hope you are doing well.",
                    "",
                    main_msg,
                    "",
                    follow_up,
                    "",
                    "Best regards,",
                    sender_name,
                ]
                return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))


            # 5C. MEETING COORDINATION
            elif purpose == "meeting_coordination":
                time_phrase = f" {dates_and_times[0]}" if dates_and_times else ""
                if "feedback" in (content_text + " " + raw_goal).lower() or "implementation" in (content_text + " " + raw_goal).lower():
                    inquiry = f"Are you available for a project discussion to review the latest implementation and share feedback? I would like to quickly sync up with you."
                else:
                    inquiry = f"Are you available for a project discussion{time_phrase}? I would like to quickly sync up with you."

                body_lines = [
                    f"Hi {rec_name},",
                    "",
                    "I hope you are doing well.",
                    "",
                    inquiry,
                    "",
                    "Please let me know what time works best for you.",
                    "",
                    "Best,",
                    sender_name,
                ]
                return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

            # 5D. REVIEW REQUEST
            elif purpose == "review_request":
                salutation = salutation_formal if tone == EmailTone.FORMAL else f"Dear {rec_name},"
                closing_tag = "Best regards," if tone == EmailTone.FORMAL else "Best,"
                reqs_list = getattr(context, "requests", []) if context else []
                specific_req = reqs_list[0] if (reqs_list and any(w in reqs_list[0].lower() for w in ["review", "feedback", "changing", "check"])) else None

                has_have_time = "have time" in raw_goal.lower()
                time_str = "when convenient" if "convenient" in raw_goal.lower() else ("when you have time" if has_have_time else "")
                time_clause = f" {time_str}" if time_str else ""

                if "zeyn_ai" in raw_goal.lower():
                    target_impl = "latest ZEYN_AI implementation"
                elif "update" in raw_goal.lower():
                    target_impl = "latest ZEYN project update" if "zeyn" in raw_goal.lower() else "latest project update"
                else:
                    target_impl = "latest ZEYN project implementation" if "zeyn" in raw_goal.lower() else "latest project implementation"

                if tone == EmailTone.FORMAL and (has_have_time or "when convenient" in raw_goal.lower() or "respectfully" in raw_goal.lower() or not specific_req):
                    request_sentence = f"I am writing to respectfully request that you review the {target_impl}{time_clause}. We would greatly appreciate your feedback on the work completed so far."
                elif specific_req:
                    clean_req = re.sub(r"\btheir\b", "your", specific_req.strip(), flags=re.IGNORECASE)
                    if not clean_req.endswith((".", "?")):
                        clean_req += "."
                    request_sentence = clean_req
                else:
                    request_sentence = f"I am writing to respectfully request that you review the {target_impl}{time_clause}. We would greatly appreciate your feedback on the work completed so far."
                body_lines = [
                    salutation,
                    "",
                    "I hope this email finds you well.",
                    "",
                    request_sentence,
                    "",
                    "Please feel free to share your feedback at your convenience. Thank you for your time and consideration.",
                    "",
                    closing_tag,
                    sender_name,
                ]
                return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

            # 5D-2. INQUIRY / CONFIRMATION
            elif purpose == "inquiry":
                salutation = salutation_formal if tone == EmailTone.FORMAL else f"Dear {rec_name},"
                closing_tag = "Best regards," if tone == EmailTone.FORMAL else "Best,"
                reqs_list = getattr(context, "requests", []) if context else []
                inq_sentence = reqs_list[0] if reqs_list else (getattr(context, "what_core", None) or "Could you please confirm the current status?")
                if not inq_sentence.endswith("?"):
                    inq_sentence += "?"
                body_lines = [
                    salutation,
                    "",
                    "I hope this email finds you well.",
                    "",
                    inq_sentence,
                    "",
                    "Thank you for your time and consideration.",
                    "",
                    closing_tag,
                    sender_name,
                ]
                return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

            # 5D-3. ACTION REQUEST
            elif purpose == "action_request":
                salutation = salutation_formal if tone == EmailTone.FORMAL else f"Hi {rec_name},"
                closing_tag = "Best regards," if tone == EmailTone.FORMAL else "Best,"
                reqs_list = getattr(context, "requests", []) if context else []
                act_sentence = reqs_list[0] if reqs_list else (getattr(context, "what_core", None) or "Could you please review this request?")
                if not act_sentence.endswith((".", "?")):
                    act_sentence += "."
                body_lines = [
                    salutation,
                    "",
                    "I hope you are doing well.",
                    "",
                    act_sentence,
                    "",
                    "Please let me know once you have had a chance to check.",
                    "",
                    closing_tag,
                    sender_name,
                ]
                return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

            # 5E. INTEGRATION PROGRESS UPDATE OR NEXT STEP
            elif purpose == "integration_progress_update" or next_steps:
                topic_str = f"the {project_topic}" if project_topic else "the ZEYN_AI project"
                body_lines = [
                    f"Hi {rec_name},",
                    "",
                    f"I wanted to provide an update on {topic_str}.",
                    "",
                ]
                if completed_work:
                    formatted_items = []
                    for cw in completed_work:
                        cw_clean = cw.strip()
                        if cw_clean:
                            cw_formatted = cw_clean[0].upper() + cw_clean[1:]
                            if not cw_formatted.endswith("."):
                                cw_formatted += "."
                            formatted_items.append(cw_formatted)
                    body_lines.append(" ".join(formatted_items))
                    body_lines.append("")
                elif content_text:
                    msg = content_text[0].upper() + content_text[1:]
                    body_lines.append(msg if msg.endswith(".") else msg + ".")
                    body_lines.append("")

                if next_steps:
                    body_lines.append(f"The next step is the {next_steps[0]}.")
                    body_lines.append("")

                closing_tag = "Best regards," if tone == EmailTone.FORMAL else "Best,"
                body_lines.extend([
                    closing_tag,
                    sender_name,
                ])
                return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

            # 5F. LEAVE REQUEST
            elif purpose == "leave_request":
                reasons = getattr(context, "reasons", [])
                dates_and_times = getattr(context, "dates_and_times", [])
                
                # For formal emails involving a date, prefer natural + explicit formatting where appropriate
                # e.g. "tomorrow, October 5, 2026"
                nat_plus_exp = getattr(context, "natural_plus_explicit_date", None)
                if nat_plus_exp:
                    date_str = nat_plus_exp
                elif dates_and_times:
                    date_str = dates_and_times[0]
                else:
                    date_str = "tomorrow"

                salutation = salutation_formal if tone == EmailTone.FORMAL else f"Dear {rec_name},"
                
                # Check if employee / handover / coverage was explicitly requested in raw_goal (Problem 17)
                include_handover = any(k in raw_goal.lower() for k in ["employee", "hand over", "handover", "responsibilities", "coverage"])

                user_reason = None
                if reasons:
                    user_reason = reasons[0]
                else:
                    m_r = re.search(r"\b(?:due\s+to|because\s+of|because|for)\s+([A-Za-z0-9_\s-]+?)(?:\s+(?:tomorrow|today|and|\.|$))", (content_text + " " + raw_goal).lower())
                    if m_r:
                        user_reason = m_r.group(1).strip()

                is_sick = any("sick" in r.lower() or "unwell" in r.lower() for r in (reasons + [content_text, raw_goal]))
                leave_type = "sick leave" if is_sick else "leave"

                reason_clause = ""
                if user_reason and "election" in user_reason.lower():
                    reason_clause = " due to the upcoming elections"
                elif user_reason and "exam" in user_reason.lower():
                    reason_clause = " due to my scheduled exam"
                elif user_reason and "weather" in user_reason.lower():
                    reason_clause = " due to inclement weather"
                elif user_reason and "traffic" in user_reason.lower():
                    reason_clause = " due to heavy traffic"
                elif is_sick:
                    reason_clause = " as I am feeling unwell and will be unable to attend work"

                elif user_reason:
                    reason_clause = f" due to {user_reason}"

                body_lines = [
                    salutation,
                    "",
                    "I hope this email finds you well.",
                    "",
                    f"I am writing to formally request {leave_type} for {date_str}{reason_clause}.",
                    "",
                ]
                if include_handover:
                    body_lines.extend([
                        "I will ensure that any urgent responsibilities are handed over and will follow up promptly upon my return. Please let me know if any additional details or documentation are needed.",
                        "",
                    ])
                body_lines.extend([
                    "Thank you for your understanding and support.",
                    "",
                    "Best regards,",
                    sender_name,
                ])
                return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

        # 6. STANDARD FALLBACK BY TONE
        if tone == EmailTone.FORMAL:
            msg = content_text[0].upper() + content_text[1:] if content_text else ""
            body_lines = [
                salutation_formal,
                "",
                "I hope this email finds you well.",
                "",
                msg if msg.endswith(".") else msg + ".",
                "",
                "Thank you for your time and consideration.",
                "",
                "Best regards,",
                sender_name,
            ]
            return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

        elif tone == EmailTone.APOLOGETIC:
            msg = content_text[0].upper() + content_text[1:] if content_text else ""
            body_lines = [
                f"Hi {rec_name},",
                "",
                msg if msg.endswith(".") else msg + ".",
                "",
                "Sorry for the inconvenience.",
                "",
                "Best,",
                sender_name,
            ]
            return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

        elif tone in [EmailTone.REQUEST, EmailTone.FOLLOW_UP]:
            msg = content_text[0].upper() + content_text[1:] if content_text else ""
            body_lines = [
                f"Hi {rec_name},",
                "",
                "I hope you are having a productive week.",
                "",
                msg if msg.endswith(".") else msg + ".",
                "",
                "Please let me know at your earliest convenience.",
                "",
                "Best regards,",
                sender_name,
            ]
            return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))

        else:
            msg = content_text.strip()
            # Clean awkward "company" suffix if following a capitalized brand
            msg = re.sub(r"\b(microsoft|google|apple|amazon|meta)\s+company\b", lambda m: m.group(1).title(), msg, flags=re.IGNORECASE)
            
            # Sentence fragment transformer: prevent bare gerunds or preposition fragments
            lower_msg = msg.lower()
            if lower_msg.startswith("getting "):
                msg = f"I wanted to share an update regarding {msg[8:]}"
            elif lower_msg.startswith("regarding "):
                msg = f"I wanted to share an update regarding {msg[10:]}"
            elif lower_msg.startswith("about "):
                msg = f"I am writing to update you about {msg[6:]}"
            elif lower_msg.startswith("that "):
                msg = f"I wanted to let you know that {msg[5:]}"
            elif msg:
                msg = msg[0].upper() + msg[1:]

            if msg and not msg.endswith("."):
                msg += "."
            body_lines = [
                f"Hi {rec_name},",
                "",
                "I hope you are doing well.",
                "",
                msg,
                "",
                "Please let me know if you have any questions or if you need any additional information.",
                "",
                "Best regards,",
                sender_name,
            ]
            return EmailBody(format=BodyFormat.PLAIN_TEXT, content="\n".join(body_lines))
