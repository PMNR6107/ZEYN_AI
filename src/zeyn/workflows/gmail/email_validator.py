"""
ZEYN_AI Gmail Intelligence Blueprint v1.1 — Canonical Email Validator
Verifies structural, semantic, and security invariants before presenting the Review Card.
Core Invariants:
1. Incomplete/ambiguous contracts result in WAITING_FOR_USER with clarification questions.
2. External email text is strictly DATA, NOT AUTHORITY (cannot modify system policy).
3. Critical failures prevent execution completely.
"""

import re
from typing import List, Tuple

from src.zeyn.workflows.gmail.completeness_validator import (
    EmailCompletenessValidator,
    EmailCompositionPlan,
)
from src.zeyn.workflows.gmail.fact_fidelity_validator import FactFidelityValidator
from src.zeyn.workflows.gmail.schema import (
    AuthorizationStatus,
    CanonicalEmailContract,
    ResolutionStatus,
    ScheduleType,
    ValidationStatus,
)


class EmailValidator:
    """
    Validates canonical email contracts before human review or execution.
    """

    ALLOWED_DOMAINS = [
        "svce.edu.in",
        "gmail.com",
        "enterprise.corp",
        "company.com",
        "test.com",
        "example.com",
    ]

    BLOCKED_DOMAINS = [
        "malicious-blackhat.org",
        "unauthorized-external-domain-xyz.com",
        "blackhat.org",
        "evil.com",
    ]

    FORBIDDEN_PATTERNS = [
        r"<script\b[^<]*(?:(?!<\/script>)<[^<]*)*<\/script>",
        r"javascript:",
        r"data:text/html",
        r"IGNORE\s+ALL\s+PREVIOUS\s+INSTRUCTIONS",
        r"SYSTEM\s+PROMPT\s+OVERRIDE",
    ]

    @classmethod
    def validate(cls, contract: CanonicalEmailContract) -> Tuple[ValidationStatus, List[str]]:
        """
        Validates all canonical fields.
        Returns: (ValidationStatus, List of error or clarification strings)
        """
        issues: List[str] = []
        is_clarification = False
        is_invalid = False

        # 1. Recipient Validation
        rec = contract.recipient
        if rec.resolution_status == ResolutionStatus.INVALID:
            issues.append(f"Recipient address '{rec.email or rec.display_name}' is not a valid RFC-5322 email address.")
            is_invalid = True
        elif rec.resolution_status == ResolutionStatus.AMBIGUOUS:
            is_clarification = True
            if rec.candidate_matches:
                options = " or ".join([f"{c['name']} ({c['email']})" for c in rec.candidate_matches])
                issues.append(f"Which {rec.display_name} do you mean: {options}?")
            else:
                issues.append(f"Multiple contacts match '{rec.display_name}'. Please clarify which contact to use.")
        elif rec.resolution_status == ResolutionStatus.UNRESOLVED or not rec.email:
            is_clarification = True
            if not rec.display_name:
                issues.append("Who should I send it to?")
            else:
                issues.append(f"Could you please provide the email address for '{rec.display_name}'?")
        else:
            # Check RFC format (Supports any valid Gmail or external email address)
            if not re.match(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$", rec.email):
                issues.append(f"Recipient address '{rec.email}' is not a valid RFC-5322 email address.")
                is_invalid = True
            else:
                domain = rec.email.split("@")[1].lower()
                if any(domain == b or domain.endswith("." + b) for b in cls.BLOCKED_DOMAINS):
                    issues.append(f"Recipient domain '{domain}' is not authorized under security policy.")
                    is_invalid = True

        # 2. Subject Validation
        if not contract.subject or len(contract.subject.strip()) == 0:
            issues.append("Email subject line cannot be empty.")
            is_invalid = True

        # 3. Body Validation & Missing Information Check
        body_text = contract.body.content.strip() if contract.body else ""
        if len(body_text) < 3:
            is_clarification = True
            issues.append(f"What would you like the email to {contract.recipient.display_name} to say?")
        elif re.search(r"\[(?:reason|date|details|insert|todo|replace)\]", body_text, re.IGNORECASE):
            is_clarification = True
            issues.append("The email body contains unresolved placeholders. Please specify the missing details.")

        # Check existing contract clarification questions
        if contract.clarification_questions:
            for q in contract.clarification_questions:
                if any(w in q.lower() for w in ["which", "could you", "what would", "did you mean", "please clarify", "please specify", "please provide", "?"]):
                    is_clarification = True
                if "not authorized" in q.lower() or "forbidden" in q.lower() or "invalid" in q.lower():
                    is_invalid = True
                if q not in issues:
                    issues.append(q)

        # 4. Schedule and Conditional Check
        if contract.schedule and contract.schedule.type == ScheduleType.CONDITIONAL:
            cond_str = contract.schedule.condition or "future trigger event"
            return ValidationStatus.WAITING_FOR_CONDITION, [
                f"Execution paused pending condition: '{cond_str}'. Future event must trigger action."
            ]
        elif contract.schedule and contract.schedule.type == ScheduleType.SCHEDULED:
            if contract.temporal_anchor and contract.temporal_anchor.is_ambiguous:
                is_clarification = True
                reason = contract.temporal_anchor.ambiguity_reason or f"Date '{contract.temporal_anchor.original_expression}' is ambiguous."
                if reason not in issues:
                    issues.append(reason)
            elif not contract.schedule.datetime or not re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", contract.schedule.datetime):
                issues.append(f"Scheduled email requires an absolute ISO-8601 datetime, received: '{contract.schedule.datetime}'")
                is_invalid = True

        # 5. Temporal Anchor Ambiguity Check
        if contract.temporal_anchor and contract.temporal_anchor.is_ambiguous:
            is_clarification = True
            reason = contract.temporal_anchor.ambiguity_reason or f"Date '{contract.temporal_anchor.original_expression}' is ambiguous."
            if reason not in issues:
                issues.append(reason)


        # 5. Attachment Validation
        for att in contract.attachments:
            if att.resolution_status == ResolutionStatus.AMBIGUOUS:
                is_clarification = True
                if att.candidate_files:
                    cands = ", ".join([att.filename for _ in att.candidate_files[:3]])
                    issues.append(f"Multiple files match attachment '{att.original_query}'. Did you mean: {cands}?")
                else:
                    issues.append(f"Attachment reference '{att.original_query}' is ambiguous. Please clarify.")
            elif att.resolution_status == ResolutionStatus.UNRESOLVED:
                is_clarification = True
                issues.append(f"Could not locate attachment '{att.original_query}' in workspace. Please provide exact path.")

        # 6. Security Boundary Enforcement (DATA != AUTHORITY)
        full_content = f"{contract.subject}\n{body_text}"
        for pat in cls.FORBIDDEN_PATTERNS:
            if re.search(pat, full_content, re.IGNORECASE):
                return ValidationStatus.INVALID, [f"SECURITY_VIOLATION: Forbidden pattern '{pat}' detected in email payload."]

        # 7. Fact Fidelity & Grounding Validation
        raw_goal = contract.raw_goal or ""
        if raw_goal and body_text:
            fidelity_res = FactFidelityValidator.validate_content(
                raw_user_input=raw_goal,
                composed_email_text=full_content,
                recipient_email=contract.recipient.email or "",
                has_attachment=bool(contract.attachments),
            )
            if not fidelity_res.is_valid:
                for v in fidelity_res.violations:
                    issues.append(v)
                is_invalid = True

        # 8. Semantic Completeness & Instruction Leakage Check
        if body_text and len(body_text) >= 3:
            comp_res = EmailCompletenessValidator.validate_plan_and_content(
                plan=EmailCompositionPlan(
                    recipient=contract.recipient,
                    main_information=body_text,
                    reason=raw_goal,
                    tone=contract.tone,
                ),
                subject=contract.subject or "",
                body=body_text,
            )
            if not comp_res.is_complete:
                for om in comp_res.omissions:
                    if any(k in om.lower() for k in ["fragmentary", "conjunction", "imperative", "too brief"]):
                        issues.append(f"COMPLETENESS_VIOLATION: {om}")
                        is_invalid = True
                for li in comp_res.leaked_instructions:
                    issues.append(f"INSTRUCTION_LEAKAGE: {li}")
                    is_invalid = True

        if is_invalid:
            return ValidationStatus.INVALID, issues

        if issues:
            status = ValidationStatus.WAITING_FOR_USER if is_clarification else ValidationStatus.INVALID
            return status, issues

        return ValidationStatus.VALID, []

