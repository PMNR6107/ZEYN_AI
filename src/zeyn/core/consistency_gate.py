"""
ZEYN_AI — Global Goal Contract Consistency Gate (Category 4 & 33)
Guarantees the Absolute ZEYN Invariant:
No external mutation until the canonical contract faithfully matches
user intent and contains validated, non-stopword parameters.

Prevents:
1. Positional token extraction bugs (e.g. folder_name = "in" or "name").
2. Inquiry vs Mutation bugs (e.g. "is folder available" -> CREATE_FOLDER).
3. Search vs Mutation bugs (e.g. "where is my report" -> UPLOAD_FILE).
4. Unintended destructive actions (e.g. "can you delete" without explicit intent).
"""

import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.zeyn.contracts.execution_state import WorkflowType


class ConsistencyCheckResult(BaseModel):
    is_consistent: bool
    reason: str = ""
    issues: List[str] = Field(default_factory=list)
    suggested_action: Optional[str] = None


class GoalContractConsistencyGate:
    """
    Evaluates RAW USER GOAL against CANONICAL GOAL CONTRACT before any mutation.
    Blocks execution if the proposed action or parameters contradict raw intent.
    """

    ILLEGAL_FOLDER_NAMES = {
        "in", "to", "from", "on", "at", "by", "for", "with",
        "name", "named", "called", "folder", "directory", "dir",
        "drive", "my drive", "cloud", "is", "it", "available", "exist"
    }

    ILLEGAL_FILE_NAMES = {
        "in", "to", "from", "file", "document", "report", "drive", "my drive"
    }

    INQUIRY_PATTERNS = [
        r"\b(?:is\s+it\s+available|is\s+(?:the\s+)?folder\s+available|does\s+it\s+exist|is\s+there)\b",
        r"\b(?:did\s+i\s+receive|have\s+i\s+received|check\s+(?:my\s+)?(?:inbox|email))\b",
        r"\b(?:is\s+[a-z0-9_ -]+\s+free|is\s+[a-z0-9_ -]+\s+available|am\s+i\s+free)\b",
        r"\b(?:where\s+is\s+my|where\s+can\s+i\s+find|find\s+my\s+report|find\s+my\s+file)\b",
    ]

    DESTRUCTIVE_INQUIRY_PATTERNS = [
        r"\b(?:can\s+you\s+(?:delete|remove|erase|purge)|could\s+you\s+(?:delete|remove)|is\s+it\s+possible\s+to\s+delete)\b",
    ]

    MUTATING_ACTIONS = {
        "CREATE_FOLDER", "DELETE_FOLDER", "UPLOAD_FILE", "DELETE_FILE",
        "SEND_EMAIL", "CREATE_EVENT", "DELETE_EVENT", "SHARE_FILE", "MOVE_FILE"
    }

    @classmethod
    def validate(
        cls,
        raw_goal: str,
        workflow: WorkflowType,
        action: str,
        extracted_params: Dict[str, Any],
    ) -> ConsistencyCheckResult:
        """
        Main validation gate.
        Returns ConsistencyCheckResult(is_consistent=True) only if ALL invariants hold.
        """
        raw_lower = raw_goal.lower().strip()
        issues: List[str] = []

        # ── 1. INQUIRY VS MUTATION CONFLICT CHECK (Category 2 & 33) ──
        is_inquiry = any(re.search(pat, raw_lower) for pat in cls.INQUIRY_PATTERNS)
        if is_inquiry and action in cls.MUTATING_ACTIONS:
            return ConsistencyCheckResult(
                is_consistent=False,
                reason=(
                    f"User asked an inquiry/status question, but system proposed mutating action '{action}'. "
                    "Mutations are strictly prohibited for inquiry goals."
                ),
                issues=[f"Proposed action '{action}' conflicts with inquiry intent."],
                suggested_action="CHECK_FOLDER_EXISTS" if "folder" in raw_lower else "SEARCH_FILES"
            )

        # ── 1b. DESTRUCTIVE ACTION SAFETY CHECK (Category 32) ──
        is_destr_inquiry = any(re.search(pat, raw_lower) for pat in cls.DESTRUCTIVE_INQUIRY_PATTERNS)
        if is_destr_inquiry and action in ("DELETE_FOLDER", "DELETE_FILE", "DELETE_EVENT"):
            return ConsistencyCheckResult(
                is_consistent=False,
                reason=(
                    f"Destructive action '{action}' requested via indirect/inquiry phrasing. "
                    "Explicit confirmation and exact resource specification required by safety policy."
                ),
                issues=[f"Destructive action '{action}' requires explicit confirmation."],
                suggested_action="REQUEST_DELETION_CONFIRMATION"
            )

        # ── 1c. DELETION VS CREATION CONFLICT CHECK ──
        is_delete_goal = bool(re.search(r"\b(?:delete|remove|trash|destroy|erase)\b", raw_lower))
        if is_delete_goal and action in ("UPLOAD_FILE", "CREATE_FOLDER", "CREATE_EVENT", "SEND_EMAIL"):
            return ConsistencyCheckResult(
                is_consistent=False,
                reason=f"User commanded deletion, but system proposed creation/upload action '{action}'.",
                issues=[f"Proposed action '{action}' directly contradicts deletion intent."],
                suggested_action="DELETE_FILE" if workflow == WorkflowType.DRIVE else "DELETE_EVENT"
            )

        # ── 2. DRIVE PARAMETER INTEGRITY (Category 3 & 4) ──
        if workflow == WorkflowType.DRIVE:
            folder_name = extracted_params.get("folder_name")
            if folder_name:
                clean_f = folder_name.strip().lower()
                if clean_f in cls.ILLEGAL_FOLDER_NAMES:
                    return ConsistencyCheckResult(
                        is_consistent=False,
                        reason=f"Illegal folder name parameter '{folder_name}' extracted from preposition/stopword.",
                        issues=[f"Parameter 'folder_name' cannot be '{folder_name}'."]
                    )

                # Check semantic alignment: If raw says "named X" or "called X", parameter MUST match X
                clean_raw = raw_goal.rstrip(".!? \t\n")
                m_named = re.search(r'(?:called|named)\s+["\']?([A-Za-z0-9 _\-\u2013\u2014—–]+?)["\']?(?:\s+(?:in|on|to)\s+(?:my\s+)?drive|\s+(?:is\s+it|is\s+available|available|exists?|and\s+upload.*)|$)', clean_raw, re.IGNORECASE)
                if m_named:
                    expected = m_named.group(1).strip()
                    if expected.lower() != folder_name.lower():
                        return ConsistencyCheckResult(
                            is_consistent=False,
                            reason=f"Folder name '{folder_name}' contradicts explicit user specification 'named {expected}'.",
                            issues=[f"Expected folder name '{expected}' but got '{folder_name}'."]
                        )

            file_name = extracted_params.get("file_name")
            if action in cls.MUTATING_ACTIONS and file_name and file_name.strip().lower() in cls.ILLEGAL_FILE_NAMES:
                return ConsistencyCheckResult(
                    is_consistent=False,
                    reason=f"Illegal file name parameter '{file_name}' extracted from stopword.",
                    issues=[f"Parameter 'file_name' cannot be '{file_name}'."]
                )

        # ── 3. GMAIL PARAMETER INTEGRITY (Category 3 & 4) ──
        if workflow == WorkflowType.GMAIL:
            recipient = extracted_params.get("recipient")
            if recipient and recipient.strip().lower() in ["to", "from", "mail", "email", "recipient"]:
                return ConsistencyCheckResult(
                    is_consistent=False,
                    reason=f"Illegal recipient parameter '{recipient}' extracted from stopword.",
                    issues=[f"Parameter 'recipient' cannot be '{recipient}'."]
                )

        # ── 4. CALENDAR PARAMETER INTEGRITY (Category 3 & 4) ──
        if workflow == WorkflowType.CALENDAR:
            title = extracted_params.get("title")
            if title and title.strip().lower() in ["meeting with", "schedule", "calendar", "event"]:
                # Too vague or broken phrase
                pass

        # ── 5. POLAR CONTRADICTION DETECTION (Priority 6 / Test 1.39) ──
        # Detect mutually exclusive claims in proposition (e.g. "finished DBMS but also DBMS is not finished")
        has_unfinished_claim = bool(re.search(r"\b(?:not\s+finished|is\s+not\s+finished|haven't\s+finished|havnt\s+finished|not\s+done|incomplete)\b", raw_lower))
        # Strip negated claims before checking for affirmative claim to prevent false positives on pure negations (Test 1.18)
        affirmative_str = re.sub(r"\b(?:not|is\s+not|haven't|havnt|hasn't|didn't|never)\s+(?:yet\s+)?(?:finished|completed|done)\b", "", raw_lower)
        has_finished_claim = bool(re.search(r"\b(?:finished|completed|done)\b", affirmative_str))

        if has_finished_claim and has_unfinished_claim:
            return ConsistencyCheckResult(
                is_consistent=False,
                reason="Direct semantic contradiction detected: goal claims both that the task is finished and not finished. Clarification required before dispatch.",
                issues=["Contradictory assertions in user proposition."],
                suggested_action="REQUEST_CLARIFICATION"
            )

        return ConsistencyCheckResult(is_consistent=True)
