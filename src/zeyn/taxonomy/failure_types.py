"""
ZEYN_AI V0.2 Failure Taxonomy
Implements Section 3 of the V0.2 Failure Composition & Multi-Workflow Specification.
Categorizes failures across 4 fundamental axes:
  1. Execution Mistakes
  2. Data Mistakes
  3. State Mistakes
  4. Environment Mistakes
"""

from enum import Enum
from typing import Dict, List, Set
from pydantic import BaseModel, Field


class FailureCategory(str, Enum):
    EXECUTION = "EXECUTION"
    DATA = "DATA"
    STATE = "STATE"
    ENVIRONMENT = "ENVIRONMENT"


class MistakeType(str, Enum):
    # --- Category 1: Execution Mistakes ---
    WRONG_SELECTOR = "WRONG_SELECTOR"
    ELEMENT_MISSING = "ELEMENT_MISSING"
    LAYOUT_SHIFT = "LAYOUT_SHIFT"
    WRONG_FORM_FIELD = "WRONG_FORM_FIELD"
    STALE_PAGE = "STALE_PAGE"
    NAVIGATION_FAILURE = "NAVIGATION_FAILURE"
    TIMEOUT = "TIMEOUT"
    NETWORK_FAILURE = "NETWORK_FAILURE"
    HTTP_500 = "HTTP_500"
    HTTP_429 = "HTTP_429"
    PARTIAL_EXECUTION = "PARTIAL_EXECUTION"

    # --- Category 2: Data Mistakes ---
    INVALID_INPUT = "INVALID_INPUT"
    MISSING_REQUIRED_FIELD = "MISSING_REQUIRED_FIELD"
    WRONG_DATA_TYPE = "WRONG_DATA_TYPE"
    INCORRECT_DATE = "INCORRECT_DATE"
    DUPLICATE_REQUEST = "DUPLICATE_REQUEST"
    CONFLICTING_DATA = "CONFLICTING_DATA"
    STALE_INFORMATION = "STALE_INFORMATION"

    # --- Category 3: State Mistakes ---
    PESSIMISTIC_UI_FAILURE = "PESSIMISTIC_UI_FAILURE"       # Action succeeded, but UI claimed failure
    SILENT_FAILURE = "SILENT_FAILURE"                       # UI claimed success, but backend dropped write
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"                     # Partial state written without atomic commit
    PREVIOUS_ATTEMPT_SUCCEEDED = "PREVIOUS_ATTEMPT_SUCCEEDED" # Prior attempt already committed (Idempotency hazard)
    EXTERNAL_STATE_CHANGED = "EXTERNAL_STATE_CHANGED"       # External state changed between attempts

    # --- Category 4: Environment Mistakes ---
    BROWSER_CRASH = "BROWSER_CRASH"
    WORKER_CRASH = "WORKER_CRASH"
    SESSION_EXPIRATION = "SESSION_EXPIRATION"
    SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"             # HTTP 503
    FILE_LOCKED = "FILE_LOCKED"
    PERMISSION_DENIED = "PERMISSION_DENIED"


CATEGORY_MISTAKE_MAP: Dict[FailureCategory, List[MistakeType]] = {
    FailureCategory.EXECUTION: [
        MistakeType.WRONG_SELECTOR,
        MistakeType.ELEMENT_MISSING,
        MistakeType.LAYOUT_SHIFT,
        MistakeType.WRONG_FORM_FIELD,
        MistakeType.STALE_PAGE,
        MistakeType.NAVIGATION_FAILURE,
        MistakeType.TIMEOUT,
        MistakeType.NETWORK_FAILURE,
        MistakeType.HTTP_500,
        MistakeType.HTTP_429,
        MistakeType.PARTIAL_EXECUTION,
    ],
    FailureCategory.DATA: [
        MistakeType.INVALID_INPUT,
        MistakeType.MISSING_REQUIRED_FIELD,
        MistakeType.WRONG_DATA_TYPE,
        MistakeType.INCORRECT_DATE,
        MistakeType.DUPLICATE_REQUEST,
        MistakeType.CONFLICTING_DATA,
        MistakeType.STALE_INFORMATION,
    ],
    FailureCategory.STATE: [
        MistakeType.PESSIMISTIC_UI_FAILURE,
        MistakeType.SILENT_FAILURE,
        MistakeType.PARTIAL_SUCCESS,
        MistakeType.PREVIOUS_ATTEMPT_SUCCEEDED,
        MistakeType.EXTERNAL_STATE_CHANGED,
    ],
    FailureCategory.ENVIRONMENT: [
        MistakeType.BROWSER_CRASH,
        MistakeType.WORKER_CRASH,
        MistakeType.SESSION_EXPIRATION,
        MistakeType.SERVICE_UNAVAILABLE,
        MistakeType.FILE_LOCKED,
        MistakeType.PERMISSION_DENIED,
    ],
}


def get_mistake_category(mistake: MistakeType) -> FailureCategory:
    for cat, mistakes in CATEGORY_MISTAKE_MAP.items():
        if mistake in mistakes:
            return cat
    return FailureCategory.EXECUTION


class MistakeDefinition(BaseModel):
    mistake_type: MistakeType
    category: FailureCategory
    description: str
    is_recoverable_autonomously: bool
    recommended_recovery_action: str


TAXONOMY_REGISTRY: Dict[MistakeType, MistakeDefinition] = {
    # Execution
    MistakeType.WRONG_SELECTOR: MistakeDefinition(
        mistake_type=MistakeType.WRONG_SELECTOR,
        category=FailureCategory.EXECUTION,
        description="Target DOM element selector is invalid or missing from page.",
        is_recoverable_autonomously=True,
        recommended_recovery_action="FALLBACK_SEMANTIC_SELECTOR"
    ),
    MistakeType.ELEMENT_MISSING: MistakeDefinition(
        mistake_type=MistakeType.ELEMENT_MISSING,
        category=FailureCategory.EXECUTION,
        description="Required DOM or interface element is not present.",
        is_recoverable_autonomously=True,
        recommended_recovery_action="RELOAD_DOM_AND_DISCOVER"
    ),
    MistakeType.LAYOUT_SHIFT: MistakeDefinition(
        mistake_type=MistakeType.LAYOUT_SHIFT,
        category=FailureCategory.EXECUTION,
        description="Page structure or selector ID shifted dynamically.",
        is_recoverable_autonomously=True,
        recommended_recovery_action="SEMANTIC_FALLBACK_SELECTOR"
    ),
    MistakeType.WRONG_FORM_FIELD: MistakeDefinition(
        mistake_type=MistakeType.WRONG_FORM_FIELD,
        category=FailureCategory.EXECUTION,
        description="Input was typed into incorrect target field.",
        is_recoverable_autonomously=True,
        recommended_recovery_action="CLEAR_FORM_AND_REBUILD"
    ),
    MistakeType.STALE_PAGE: MistakeDefinition(
        mistake_type=MistakeType.STALE_PAGE,
        category=FailureCategory.EXECUTION,
        description="Client page session or DOM tree is stale.",
        is_recoverable_autonomously=True,
        recommended_recovery_action="FRESH_NAVIGATE"
    ),
    MistakeType.NAVIGATION_FAILURE: MistakeDefinition(
        mistake_type=MistakeType.NAVIGATION_FAILURE,
        category=FailureCategory.EXECUTION,
        description="Navigation to target endpoint failed to establish route.",
        is_recoverable_autonomously=True,
        recommended_recovery_action="EXPONENTIAL_BACKOFF_RETRY"
    ),
    MistakeType.TIMEOUT: MistakeDefinition(
        mistake_type=MistakeType.TIMEOUT,
        category=FailureCategory.EXECUTION,
        description="Action exceeded allowable client or network duration.",
        is_recoverable_autonomously=True,
        recommended_recovery_action="EXPONENTIAL_BACKOFF_RETRY"
    ),
    MistakeType.NETWORK_FAILURE: MistakeDefinition(
        mistake_type=MistakeType.NETWORK_FAILURE,
        category=FailureCategory.EXECUTION,
        description="Socket or HTTP connection was severed mid-request.",
        is_recoverable_autonomously=True,
        recommended_recovery_action="RECONNECT_AND_PROBE_STATE"
    ),
    MistakeType.HTTP_500: MistakeDefinition(
        mistake_type=MistakeType.HTTP_500,
        category=FailureCategory.EXECUTION,
        description="Upstream server returned Internal Server Error 500.",
        is_recoverable_autonomously=True,
        recommended_recovery_action="EXPONENTIAL_BACKOFF_RETRY"
    ),
    MistakeType.HTTP_429: MistakeDefinition(
        mistake_type=MistakeType.HTTP_429,
        category=FailureCategory.EXECUTION,
        description="Rate limit exceeded (HTTP 429 Too Many Requests).",
        is_recoverable_autonomously=True,
        recommended_recovery_action="EXPONENTIAL_BACKOFF_RETRY"
    ),
    MistakeType.PARTIAL_EXECUTION: MistakeDefinition(
        mistake_type=MistakeType.PARTIAL_EXECUTION,
        category=FailureCategory.EXECUTION,
        description="Workflow script terminated before final commit was dispatched.",
        is_recoverable_autonomously=True,
        recommended_recovery_action="RESUME_FROM_LAST_CONFIRMED_STEP"
    ),

    # Data
    MistakeType.INVALID_INPUT: MistakeDefinition(
        mistake_type=MistakeType.INVALID_INPUT,
        category=FailureCategory.DATA,
        description="Data payload fails format/schema constraints (e.g. malformed tax ID).",
        is_recoverable_autonomously=False,
        recommended_recovery_action="HALT_UNRECOVERABLE"
    ),
    MistakeType.MISSING_REQUIRED_FIELD: MistakeDefinition(
        mistake_type=MistakeType.MISSING_REQUIRED_FIELD,
        category=FailureCategory.DATA,
        description="Mandatory contract field was omitted from execution plan.",
        is_recoverable_autonomously=False,
        recommended_recovery_action="HALT_UNRECOVERABLE"
    ),
    MistakeType.WRONG_DATA_TYPE: MistakeDefinition(
        mistake_type=MistakeType.WRONG_DATA_TYPE,
        category=FailureCategory.DATA,
        description="Field value violates schema type definition.",
        is_recoverable_autonomously=False,
        recommended_recovery_action="HALT_UNRECOVERABLE"
    ),
    MistakeType.INCORRECT_DATE: MistakeDefinition(
        mistake_type=MistakeType.INCORRECT_DATE,
        category=FailureCategory.DATA,
        description="Date value is outside valid temporal bounds.",
        is_recoverable_autonomously=False,
        recommended_recovery_action="HALT_UNRECOVERABLE"
    ),
    MistakeType.DUPLICATE_REQUEST: MistakeDefinition(
        mistake_type=MistakeType.DUPLICATE_REQUEST,
        category=FailureCategory.DATA,
        description="Submitting identical creation payload that already exists.",
        is_recoverable_autonomously=False,
        recommended_recovery_action="HALT_UNRECOVERABLE"
    ),
    MistakeType.CONFLICTING_DATA: MistakeDefinition(
        mistake_type=MistakeType.CONFLICTING_DATA,
        category=FailureCategory.DATA,
        description="Provided parameters contain contradictory business rules.",
        is_recoverable_autonomously=False,
        recommended_recovery_action="HALT_UNRECOVERABLE"
    ),
    MistakeType.STALE_INFORMATION: MistakeDefinition(
        mistake_type=MistakeType.STALE_INFORMATION,
        category=FailureCategory.DATA,
        description="Provided parameters are superseded by external events.",
        is_recoverable_autonomously=False,
        recommended_recovery_action="HALT_UNRECOVERABLE"
    ),

    # State
    MistakeType.PESSIMISTIC_UI_FAILURE: MistakeDefinition(
        mistake_type=MistakeType.PESSIMISTIC_UI_FAILURE,
        category=FailureCategory.STATE,
        description="UI reported network error banner, but database transaction actually succeeded.",
        is_recoverable_autonomously=True,
        recommended_recovery_action="PROBE_PRIOR_STATE_AND_VERIFY"
    ),
    MistakeType.SILENT_FAILURE: MistakeDefinition(
        mistake_type=MistakeType.SILENT_FAILURE,
        category=FailureCategory.STATE,
        description="UI presented green success toast, but backend dropped the transaction.",
        is_recoverable_autonomously=True,
        recommended_recovery_action="FRESH_NAVIGATE_AND_RESUBMIT"
    ),
    MistakeType.PARTIAL_SUCCESS: MistakeDefinition(
        mistake_type=MistakeType.PARTIAL_SUCCESS,
        category=FailureCategory.STATE,
        description="Intermediate state saved, but parent transaction remained uncommitted.",
        is_recoverable_autonomously=True,
        recommended_recovery_action="COMPLETE_PENDING_TRANSACTION"
    ),
    MistakeType.PREVIOUS_ATTEMPT_SUCCEEDED: MistakeDefinition(
        mistake_type=MistakeType.PREVIOUS_ATTEMPT_SUCCEEDED,
        category=FailureCategory.STATE,
        description="A prior attempt committed to persistent storage; resubmission would violate idempotency.",
        is_recoverable_autonomously=True,
        recommended_recovery_action="ADOPT_PREVIOUS_VERIFIED_STATE"
    ),
    MistakeType.EXTERNAL_STATE_CHANGED: MistakeDefinition(
        mistake_type=MistakeType.EXTERNAL_STATE_CHANGED,
        category=FailureCategory.STATE,
        description="External database record or resource was modified during execution.",
        is_recoverable_autonomously=True,
        recommended_recovery_action="SYNCHRONIZE_STATE_AND_RETRY"
    ),

    # Environment
    MistakeType.BROWSER_CRASH: MistakeDefinition(
        mistake_type=MistakeType.BROWSER_CRASH,
        category=FailureCategory.ENVIRONMENT,
        description="Browser worker or rendering process crashed unexpectedly.",
        is_recoverable_autonomously=True,
        recommended_recovery_action="REBOOT_PROCESS_AND_CHECK_PRIOR_STATE"
    ),
    MistakeType.WORKER_CRASH: MistakeDefinition(
        mistake_type=MistakeType.WORKER_CRASH,
        category=FailureCategory.ENVIRONMENT,
        description="Background agent worker process crashed.",
        is_recoverable_autonomously=True,
        recommended_recovery_action="REBOOT_PROCESS_AND_CHECK_PRIOR_STATE"
    ),
    MistakeType.SESSION_EXPIRATION: MistakeDefinition(
        mistake_type=MistakeType.SESSION_EXPIRATION,
        category=FailureCategory.ENVIRONMENT,
        description="Authentication session expired mid-flight; redirected to auth gate.",
        is_recoverable_autonomously=True,
        recommended_recovery_action="REAUTHENTICATE_AND_REBUILD_FORM"
    ),
    MistakeType.SERVICE_UNAVAILABLE: MistakeDefinition(
        mistake_type=MistakeType.SERVICE_UNAVAILABLE,
        category=FailureCategory.ENVIRONMENT,
        description="Upstream gateway or backend service temporarily unavailable (503).",
        is_recoverable_autonomously=True,
        recommended_recovery_action="EXPONENTIAL_BACKOFF_RETRY"
    ),
    MistakeType.FILE_LOCKED: MistakeDefinition(
        mistake_type=MistakeType.FILE_LOCKED,
        category=FailureCategory.ENVIRONMENT,
        description="Target filesystem resource locked by concurrent thread or process.",
        is_recoverable_autonomously=True,
        recommended_recovery_action="WAIT_LOCK_RELEASE_AND_RETRY"
    ),
    MistakeType.PERMISSION_DENIED: MistakeDefinition(
        mistake_type=MistakeType.PERMISSION_DENIED,
        category=FailureCategory.ENVIRONMENT,
        description="Action blocked by OS filesystem permissions or security policy.",
        is_recoverable_autonomously=False,
        recommended_recovery_action="HALT_UNRECOVERABLE"
    ),
}
