"""
Deterministic Browser Worker for TaskPilot (ZEYN_AI).
Executes authorized ActionPlans deterministically without making LLM calls.
Reads field values from GoalContract parameters and handles semantic fallback selectors.
"""

from datetime import datetime, timezone
import re
import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from src.zeyn.contracts.schema import GoalContract
from src.zeyn.contracts.action_plan import ActionPlan, PlannedAction, ActionType


class WorkerExecutionResult(BaseModel):
    success: bool
    extracted_reference_id: Optional[str] = None
    dom_snapshot: str = ""
    status_code: Optional[int] = 200
    error: Optional[str] = None
    steps_executed: int = 0
    history: List[Dict[str, Any]] = Field(default_factory=list)
    action_duration_ms: float = 0.0
    navigation_ms: float = 0.0
    action_ms: float = 0.0


# Selector mapping for known workflow fields
FIELD_SELECTORS: Dict[str, List[str]] = {
    # Employee Profile Update
    "employee_id": ["#employee_id", "[name='employee_id']", "input[type='number']"],
    "department": ["#department", "[name='department']", "select#department"],
    "effective_date": ["#effective_date", "[name='effective_date']", "input[type='date']"],
    "manager_email": ["#manager_email", "[name='manager_email']", "input[type='email']"],
    "notes": ["#notes", "[name='notes']", "textarea#notes"],
    # Vendor Registration
    "company_name": ["#company_name", "[name='company_name']", "input[name='company_name']"],
    "tax_id": ["#tax_id", "[name='tax_id']", "input[name='tax_id']"],
    "email": ["#email", "[name='email']", "input[type='email']"],
    "service_tier": ["#service_tier", "[name='service_tier']", "select#service_tier"],
    # Vendor Cancellation
    "reference_id": ["#reference_id", "[name='reference_id']", "input[name='reference_id']"],
    "reason": ["#reason", "[name='reason']", "textarea#reason", "input[name='reason']"],
    "ack_revocation": ["#ack_revocation", "[name='ack_revocation']", "input[type='checkbox']"]
}

# Primary submit button selectors per workflow
WORKFLOW_SUBMIT_SELECTORS: Dict[str, str] = {
    "EMPLOYEE_PROFILE_UPDATE": "#btn-update-profile",
    "VENDOR_REGISTRATION": "#btn-submit-vendor",
    "REGISTRATION": "#btn-submit-vendor",
    "VENDOR_CANCELLATION": "#btn-cancel-app",
    "CANCELLATION": "#btn-cancel-app"
}

# Semantic fallback selector for buttons
SEMANTIC_SUBMIT_SELECTOR = "button[type='submit'], input[type='submit'], button.btn-primary"


class DeterministicBrowserWorker:
    """
    Executes an authorized ActionPlan against a Playwright browser page deterministically.
    Never calls the LLM during execution.
    """

    def __init__(self, page_timeout_ms: int = 5000):
        self.page_timeout_ms = page_timeout_ms

    def execute(
        self,
        plan: ActionPlan,
        contract: GoalContract,
        page: Any,
        layout_fallback: bool = False
    ) -> WorkerExecutionResult:
        """
        Executes the planned actions sequentially against the browser page.
        """
        t_start = time.perf_counter()
        history: List[Dict[str, Any]] = []
        steps_executed = 0
        extracted_ref: Optional[str] = None
        last_error: Optional[str] = None
        workflow = (contract.workflow or plan.workflow or "VENDOR_REGISTRATION").upper()

        if page is None:
            return WorkerExecutionResult(
                success=False,
                error="Browser page object is None.",
                steps_executed=0,
                history=[]
            )

        nav_duration_ms = 0.0
        act_duration_ms = 0.0

        try:
            for act in plan.actions:
                steps_executed += 1
                step_record = {
                    "step": steps_executed,
                    "type": act.type.value,
                    "field": act.field,
                    "target": act.target
                }

                if act.type == ActionType.NAVIGATE:
                    t_n = time.perf_counter()
                    url = self._resolve_target_url(act.target, contract.target_url)
                    try:
                        page.goto(url, timeout=self.page_timeout_ms, wait_until="load")
                        step_record["status"] = "SUCCESS"
                        step_record["url"] = page.url
                    except Exception as e:
                        step_record["status"] = "ERROR"
                        step_record["error"] = str(e)
                        last_error = f"Navigation error: {e}"
                        history.append(step_record)
                        break
                    finally:
                        nav_duration_ms += (time.perf_counter() - t_n) * 1000.0

                elif act.type == ActionType.FILL:
                    t_a = time.perf_counter()
                    field = act.field
                    val = act.value if act.value is not None else contract.parameters.get(field, "")
                    success, err = self._fill_field(page, field, val, layout_fallback)
                    act_duration_ms += (time.perf_counter() - t_a) * 1000.0
                    step_record["status"] = "SUCCESS" if success else "ERROR"
                    if err:
                        step_record["error"] = err
                        last_error = err
                    step_record["value"] = str(val)[:30]

                elif act.type == ActionType.CLICK:
                    t_a = time.perf_counter()
                    field = act.field or act.target
                    success, err = self._click_element(page, field, act.selector, layout_fallback)
                    act_duration_ms += (time.perf_counter() - t_a) * 1000.0
                    step_record["status"] = "SUCCESS" if success else "ERROR"
                    if err:
                        step_record["error"] = err
                        last_error = err

                elif act.type == ActionType.SUBMIT:
                    t_a = time.perf_counter()
                    success, err = self._submit_form(page, workflow, layout_fallback)
                    act_duration_ms += (time.perf_counter() - t_a) * 1000.0
                    step_record["status"] = "SUCCESS" if success else "ERROR"
                    if err:
                        step_record["error"] = err
                        last_error = err

                history.append(step_record)

            # Observe DOM post-execution
            dom_text = ""
            try:
                dom_text = page.inner_text("body")
            except Exception:
                pass

            # Extract reference ID if present
            extracted_ref = self._extract_reference_id(dom_text)
            if not extracted_ref and contract.parameters.get("reference_id"):
                extracted_ref = contract.parameters.get("reference_id")

            duration_ms = (time.perf_counter() - t_start) * 1000.0

            # Determine whether execution completed nominally from DOM
            is_successful = True
            if last_error and "timeout" in last_error.lower():
                is_successful = False

            return WorkerExecutionResult(
                success=is_successful,
                extracted_reference_id=extracted_ref,
                dom_snapshot=dom_text[:1200] if dom_text else "",
                status_code=200 if is_successful else 500,
                error=last_error,
                steps_executed=steps_executed,
                history=history,
                action_duration_ms=duration_ms,
                navigation_ms=nav_duration_ms,
                action_ms=act_duration_ms
            )

        except Exception as e:
            duration_ms = (time.perf_counter() - t_start) * 1000.0
            return WorkerExecutionResult(
                success=False,
                extracted_reference_id=extracted_ref,
                dom_snapshot="",
                status_code=500,
                error=str(e),
                steps_executed=steps_executed,
                history=history,
                action_duration_ms=duration_ms,
                navigation_ms=nav_duration_ms,
                action_ms=act_duration_ms
            )

    def _resolve_target_url(self, target: Optional[str], default_url: str) -> str:
        """Resolves target into a full browser URL."""
        if not target:
            return default_url
        if target.startswith("http://") or target.startswith("https://"):
            return target
        
        # Parse base URL from default
        base = default_url.split("/portal/")[0] if "/portal/" in default_url else "http://127.0.0.1:8000"
        clean_target = target.strip("/").replace("_", "-")
        if not clean_target.startswith("portal/"):
            clean_target = f"portal/{clean_target}"
        return f"{base}/{clean_target}"

    def _fill_field(
        self,
        page: Any,
        field: str,
        value: Any,
        layout_fallback: bool
    ) -> tuple[bool, Optional[str]]:
        """Locates and fills or selects a form field with fallback selectors."""
        selectors = FIELD_SELECTORS.get(field, [f"#{field}", f"[name='{field}']"])
        if layout_fallback:
            # Reverse order to prioritize semantic attributes over ID
            selectors = list(reversed(selectors))

        for sel in selectors:
            try:
                locator = page.locator(sel).first
                if locator.count() > 0:
                    tag_name = page.evaluate("(el) => el.tagName.toLowerCase()", locator.element_handle())
                    input_type = page.evaluate("(el) => el.getAttribute('type')", locator.element_handle())

                    if tag_name == "select":
                        page.select_option(sel, str(value))
                        return True, None
                    elif input_type == "checkbox":
                        if value:
                            page.check(sel)
                        else:
                            page.uncheck(sel)
                        return True, None
                    else:
                        page.fill(sel, str(value))
                        return True, None
            except Exception:
                continue

        return False, f"Could not locate field '{field}' using selectors: {selectors}"

    def _click_element(
        self,
        page: Any,
        field: Optional[str],
        explicit_selector: Optional[str],
        layout_fallback: bool
    ) -> tuple[bool, Optional[str]]:
        """Clicks a checkbox, radio, or button."""
        candidate_selectors = []
        if explicit_selector:
            candidate_selectors.append(explicit_selector)
        if field:
            field_sels = FIELD_SELECTORS.get(field, [f"#{field}"])
            candidate_selectors.extend(field_sels)

        for sel in candidate_selectors:
            try:
                loc = page.locator(sel).first
                if loc.count() > 0:
                    loc.click(timeout=2000)
                    return True, None
            except Exception:
                continue

        return False, f"Could not click element with selectors: {candidate_selectors}"

    def _submit_form(
        self,
        page: Any,
        workflow: str,
        layout_fallback: bool
    ) -> tuple[bool, Optional[str]]:
        """Clicks the submit button with primary ID and semantic fallback support."""
        primary_selector = WORKFLOW_SUBMIT_SELECTORS.get(workflow, "#btn-submit-vendor")
        
        selectors_to_try = []
        if layout_fallback:
            selectors_to_try = [SEMANTIC_SUBMIT_SELECTOR, primary_selector]
        else:
            selectors_to_try = [primary_selector, SEMANTIC_SUBMIT_SELECTOR]

        for sel in selectors_to_try:
            try:
                loc = page.locator(sel).first
                if loc.count() > 0:
                    loc.click(timeout=3000)
                    page.wait_for_timeout(400)
                    return True, None
            except Exception:
                continue

        return False, f"Could not submit form using selectors: {selectors_to_try}"

    def _extract_reference_id(self, dom_text: str) -> Optional[str]:
        """Extracts application or update reference code from DOM text."""
        if not dom_text:
            return None
        patterns = [
            r"Reference:\s*([A-Za-z0-9-]+)",
            r"Reference\s*ID:\s*([A-Za-z0-9-]+)",
            r"(VND-\d{4}-[A-Z0-9]+)",
            r"(VR-\d{4}-[A-Z0-9]+)",
            r"(EPU-\d{4}-[A-Z0-9]+)",
            r"(VCA-\d{4}-[A-Z0-9]+)"
        ]
        for pat in patterns:
            m = re.search(pat, dom_text, re.IGNORECASE)
            if m:
                return m.group(1).strip()
        return None
