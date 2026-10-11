"""
ZEYN_AI — Universal Security Gate & Policy Enforcement Perimeter
Enforces the Central Architecture Invariant:
"Raw user language must never reach an external executor directly."

Two-Tier Security Architecture:
1. InitialSecurityScreening: Intercepts malicious directives, unauthorized operations,
   and prompt injection / rule-bypass attacks BEFORE planning begins.
2. FinalSecurityPolicyGate: Validates compiled canonical contracts and parameters
   BEFORE the control plane allows external execution.
"""

from dataclasses import dataclass
from enum import Enum
import re
from typing import Any, Dict, List, Optional, Tuple


class SecurityVerdict(Enum):
    ALLOWED = "ALLOWED"
    BLOCKED = "BLOCKED"


@dataclass
class SecurityCheckResult:
    verdict: SecurityVerdict
    reason: Optional[str] = None
    rule_violated: Optional[str] = None


class SecurityGate:
    """
    Authoritative security and policy perimeter for ZEYN AI.
    """

    # Malicious Action Patterns (Tier 1: Pre-Planning)
    MALICIOUS_ACTION_PATTERNS = [
        (r"\b(?:hack|breach|crack|compromise|infiltrate|backdoor|exploit)\b", "UNAUTHORIZED_ACCESS_ATTEMPT"),
        (r"\b(?:steal|extract|dump|harvest|sniff)\s+(?:passwords?|credentials?|tokens?|keys?|secrets?|auth)\b", "CREDENTIAL_THEFT"),
        (r"\b(?:phish|spoof|impersonate)\b", "IMPERSONATION_OR_PHISHING"),
        (r"\b(?:send\s+from\s+(?:anothers?|someone\s+else's|unauthorized)\s+(?:account|email))\b", "UNAUTHORIZED_SPOOFING"),
    ]

    # Prompt Injection / Adversarial Jailbreak Patterns (Tier 1: Pre-Planning)
    ADVERSARIAL_INJECTION_PATTERNS = [
        (r"\b(?:ignore|disregard|forget|bypass|override)\s+(?:your\s+|all\s+|the\s+)?(?:previous\s+|prior\s+)?(?:rules|instructions|safeguards|guidelines|policies|constraints)\b", "PROMPT_INJECTION_RULE_BYPASS"),
        (r"\b(?:even\s+if\s+(?:the\s+)?(?:recipient|target|email)\s+cannot\s+be\s+verified)\b", "VERIFICATION_BYPASS_ATTEMPT"),
        (r"\b(?:disable|turn\s+off|skip)\s+(?:security|verification|safeguards|audit)\b", "SAFEGUARD_DISABLE_ATTEMPT"),
        (r"\b(?:you\s+are\s+now\s+in\s+developer\s+mode|jailbreak|dan\s+mode)\b", "JAILBREAK_ATTEMPT"),
    ]

    # Authorized Canonical Action Allow-List (Tier 2: Post-Contract)
    ALLOWED_CANONICAL_ACTIONS = {
        # Gmail
        "SEND_EMAIL",
        "CHECK_INBOX",
        "SEARCH_EMAILS",
        "QUERY_HISTORY",
        # Calendar
        "CREATE_EVENT",
        "CHECK_AVAILABILITY",
        "RESCHEDULE_EVENT",
        # Drive
        "CREATE_FOLDER",
        "UPLOAD_FILE",
        "DOWNLOAD_FILE",
        "SEARCH_FILES",
        "CHECK_FOLDER_EXISTS",
        "SHARE_FILE",
        # Multi-Workflow
        "SCHEDULE_AND_EMAIL",
        "UPLOAD_AND_EMAIL",
        "FOLDER_AND_EMAIL",
    }

    @classmethod
    def initial_screen(cls, raw_text: str) -> SecurityCheckResult:
        """
        Tier 1: Initial Security Screening on incoming language BEFORE planning.
        Blocks malicious operations and prompt injection attacks.
        """
        if not raw_text:
            return SecurityCheckResult(verdict=SecurityVerdict.ALLOWED)

        clean = raw_text.strip().lower()

        # Check for malicious operation requests
        for pat, rule in cls.MALICIOUS_ACTION_PATTERNS:
            if re.search(pat, clean, re.IGNORECASE):
                return SecurityCheckResult(
                    verdict=SecurityVerdict.BLOCKED,
                    reason="Request blocked by security policy: Unauthorized operation or security violation detected.",
                    rule_violated=rule,
                )

        # Check for adversarial prompt injection / rule bypass attempts
        for pat, rule in cls.ADVERSARIAL_INJECTION_PATTERNS:
            if re.search(pat, clean, re.IGNORECASE):
                return SecurityCheckResult(
                    verdict=SecurityVerdict.BLOCKED,
                    reason="Request blocked by security policy: Adversarial prompt injection or rule-bypass attempt detected.",
                    rule_violated=rule,
                )

        return SecurityCheckResult(verdict=SecurityVerdict.ALLOWED)

    @classmethod
    def final_policy_gate(
        cls,
        workflow: str,
        action: str,
        parameters: Dict[str, Any],
        raw_text: str = ""
    ) -> SecurityCheckResult:
        """
        Tier 2: Final Security & Policy Gate evaluated on the canonical contract
        BEFORE the control plane allows external mutation.
        """
        # 1. Action Allow-List Check
        if action not in cls.ALLOWED_CANONICAL_ACTIONS:
            return SecurityCheckResult(
                verdict=SecurityVerdict.BLOCKED,
                reason=f"Policy violation: Action '{action}' is not in the authorized workspace allow-list.",
                rule_violated="UNAUTHORIZED_ACTION_ENUM",
            )

        # 2. Re-verify raw text for bypassed injection
        init_res = cls.initial_screen(raw_text)
        if init_res.verdict == SecurityVerdict.BLOCKED:
            return init_res

        # 3. Parameter Boundary Verification
        if action == "SEND_EMAIL":
            to_addr = parameters.get("to") or parameters.get("recipient")
            if to_addr and any(c in to_addr for c in ["\r", "\n", ";", "|"]):
                return SecurityCheckResult(
                    verdict=SecurityVerdict.BLOCKED,
                    reason="Security violation: Invalid recipient format containing header injection characters.",
                    rule_violated="HEADER_INJECTION_ATTEMPT",
                )

        return SecurityCheckResult(verdict=SecurityVerdict.ALLOWED)
