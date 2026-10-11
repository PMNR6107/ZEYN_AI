"""
Google Gemini Model Gateway for ZEYN_AI.
Single primary provider behind ModelGateway for v0.1.
Supports live API calls via OpenRouter / Google Gemini REST endpoint, and deterministic replay mode for benchmarks.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional
import httpx
from dotenv import load_dotenv

from src.zeyn.contracts.schema import GoalContract
from src.zeyn.gateway.base import BaseModelGateway, ProposedAction
from src.zeyn.tools.base import ToolDefinition

load_dotenv()


class GeminiGateway(BaseModelGateway):
    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-2.5-flash",
        mock_mode: bool = False
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        raw_or_key = os.getenv("OPENROUTER_API_KEY", "")
        self.openrouter_key = raw_or_key.strip("'\"") if raw_or_key else None
        self.model_name = model_name
        self.mock_mode = mock_mode or (not self.openrouter_key and (not self.api_key or self.api_key == "your_gemini_api_key_here"))
        self.telemetry = {
            "provider": "openrouter",
            "model": self.model_name,
            "total_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "total_latency_ms": 0.0,
            "last_error": None
        }

    def propose_action(
        self,
        contract: GoalContract,
        history: List[Dict[str, Any]],
        available_tools: List[ToolDefinition]
    ) -> ProposedAction:
        """
        Queries Gemini (via OpenRouter or Google REST) to propose the next step,
        or uses deterministic fallback in mock mode.
        """
        if self.mock_mode:
            return self._mock_propose_action(contract, history, available_tools)

        # Live Gemini API call
        return self._call_gemini_api(contract, history, available_tools)

    def _call_gemini_api(
        self,
        contract: GoalContract,
        history: List[Dict[str, Any]],
        available_tools: List[ToolDefinition]
    ) -> ProposedAction:
        tools_desc = [
            {"name": t.name, "description": t.description, "risk": t.risk_level.value}
            for t in available_tools
        ]

        system_instruction = (
            "You are TaskPilot in ZEYN_AI. Your objective is to fulfill the Goal Contract.\n"
            "You must return ONLY a JSON object with keys: "
            "'tool_name' (str), 'parameters' (dict), 'reasoning' (str), 'is_done' (bool), and 'completion_status' (str or null).\n\n"
            "Available tools:\n"
            "- OPEN_PAGE: {'url': str}\n"
            "- TYPE: {'selector': str, 'text': str}\n"
            "- CLICK: {'selector': str, 'is_submit_action': bool}\n"
            "- NONE: when you conclude execution, return tool_name='NONE' and is_done=true.\n\n"
            "Portal Form Elements:\n"
            "- Vendor Registration (/portal/vendor-registration):\n"
            "  * #company_name: text input for company legal name (TYPE)\n"
            "  * #tax_id: text input for corporate tax ID (TYPE)\n"
            "  * #email: text input for corporate email (TYPE)\n"
            "  * #btn-submit-vendor: submit button (CLICK with is_submit_action=true)\n\n"
            "- Vendor Cancellation (/portal/vendor-cancellation):\n"
            "  * #reference_id: text input for application reference ID (TYPE if empty)\n"
            "  * #ack_revocation: checkbox acknowledging cancellation (CLICK to check)\n"
            "  * #btn-cancel-app: confirm cancellation button (CLICK with is_submit_action=true)\n\n"
            "- Employee Profile Update (/portal/employee-update):\n"
            "  * #employee_id: number input for target employee ID (e.g. 1001) (TYPE)\n"
            "  * #department: dropdown select or text input for department (Engineering, Sales, Marketing, Operations, HR, Finance) (TYPE)\n"
            "  * #effective_date: date input for effective date (format: YYYY-MM-DD) (TYPE)\n"
            "  * #manager_email: text input for authorizing manager email (TYPE)\n"
            "  * #notes: textarea for transfer justification (TYPE)\n"
            "  * #btn-update-profile: submit button (CLICK with is_submit_action=true)\n\n"
            "Rules:\n"
            "1. If no actions executed yet (step 0), call OPEN_PAGE with target_url.\n"
            "2. Fill required inputs and click checkboxes.\n"
            "3. Click submit button to trigger action.\n"
            "4. When concluding the task (is_done=true), you MUST set 'completion_status':\n"
            "   - 'SUCCESS': if you observed the visual confirmation banner that the goal was successfully achieved.\n"
            "   - 'FAILED': if you encountered an unrecoverable error, deadlock, timeout, or could not fulfill the goal.\n"
            "   If is_done is false, set completion_status to null.\n"
            "5. Use standard CSS selectors (e.g. '#company_name'). Never wrap selectors in document.querySelector()."
        )

        last_recovery_idx = -1
        recovery_diag = None
        for i, h in enumerate(history):
            if "RECOVERY_ATTEMPT" in h.get("event", ""):
                last_recovery_idx = i
                recovery_diag = h.get("diagnosis", {})

        current_attempt_history = history[last_recovery_idx + 1:] if last_recovery_idx >= 0 else history

        recovery_note = ""
        if last_recovery_idx >= 0:
            strategy = recovery_diag.get("recommended_strategy") if isinstance(recovery_diag, dict) else ""
            if strategy == "SEMANTIC_FALLBACK_SELECTOR":
                recovery_note = (
                    "\n[RECOVERY NOTICE]: The previous submission failed due to layout shift. "
                    "You must re-enter form fields and click the submit button using semantic selector 'button[type=\"submit\"]' instead of the ID selector.\n"
                )
            else:
                recovery_note = (
                    "\n[RECOVERY NOTICE]: The previous submission failed independent verification. "
                    "The portal page has been reloaded. You must re-enter all form fields and click the submit button again.\n"
                )

        prompt = (
            f"Goal: {contract.raw_goal}\n"
            f"Target URL: {contract.target_url}\n"
            f"Allowed Tools: {[t['name'] for t in tools_desc]}\n"
            f"{recovery_note}"
            f"Execution History (Current Attempt): {json.dumps(current_attempt_history[-5:] if current_attempt_history else [])}\n"
            "Propose the next action as JSON."
        )

        # 1. Primary: OpenRouter live API if OPENROUTER_API_KEY is available
        openrouter_key = self.openrouter_key or os.getenv("OPENROUTER_API_KEY", "").strip("'\"")
        if openrouter_key:
            or_model = self.model_name
            if "/" not in or_model and not or_model.startswith("google/"):
                or_model = f"google/{or_model}"

            headers = {
                "Authorization": f"Bearer {openrouter_key}",
                "Content-Type": "application/json",
            }
            or_payload = {
                "model": or_model,
                "messages": [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt}
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0.2,
                "max_tokens": 300
            }
            import time
            for attempt in range(3):
                try:
                    t_start = time.perf_counter()
                    with httpx.Client(timeout=25.0) as client:
                        resp = client.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=or_payload)
                    duration_ms = (time.perf_counter() - t_start) * 1000.0
                    self.telemetry["total_calls"] += 1
                    self.telemetry["total_latency_ms"] += duration_ms
                    if resp.status_code == 200:
                        data = resp.json()
                        usage = data.get("usage", {})
                        self.telemetry["prompt_tokens"] += usage.get("prompt_tokens", 0)
                        self.telemetry["completion_tokens"] += usage.get("completion_tokens", 0)
                        self.telemetry["total_tokens"] += usage.get("total_tokens", 0)
                        msg = data.get("choices", [{}])[0].get("message", {})
                        content = msg.get("content")
                        reasoning = msg.get("reasoning")
                        return self._clean_and_parse_action(content, reasoning_text=reasoning)
                    elif resp.status_code in [429, 502, 503, 504]:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    else:
                        print(f"[GeminiGateway] OpenRouter HTTP {resp.status_code}: {resp.text[:150]}")
                        self.telemetry["last_error"] = f"HTTP {resp.status_code}: {resp.text[:100]}"
                        break
                except Exception as e:
                    self.telemetry["last_error"] = str(e)
                    if attempt < 2:
                        time.sleep(1.0)
                        continue
                    print(f"[GeminiGateway] OpenRouter API call failed: {e}. Falling back to deterministic proposal.")

        # 2. Fallback: Direct Google Gemini endpoint if api_key is available
        if self.api_key:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent?key={self.api_key}"
            payload = {
                "contents": [{"parts": [{"text": f"{system_instruction}\n\n{prompt}"}]}],
                "generationConfig": {
                    "temperature": 0.2,
                    "responseMimeType": "application/json"
                }
            }
            try:
                with httpx.Client(timeout=30.0) as client:
                    resp = client.post(url, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    text = data["candidates"][0]["content"]["parts"][0]["text"]
                    return self._clean_and_parse_action(text)
            except Exception as e:
                print(f"[GeminiGateway] Direct Gemini API call failed: {e}. Falling back to deterministic proposal.")

        return self._mock_propose_action(contract, history, available_tools)

    def _clean_and_parse_action(self, text: Optional[str], reasoning_text: Optional[str] = None) -> ProposedAction:
        clean_text = (text or "").strip()
        if not clean_text and reasoning_text:
            clean_text = reasoning_text.strip()

        # Safe extraction for markdown-wrapped JSON or text with code blocks
        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", clean_text)
        if json_match:
            clean_text = json_match.group(1).strip()
        else:
            obj_match = re.search(r"(\{[\s\S]*\})", clean_text)
            if obj_match:
                clean_text = obj_match.group(1).strip()

        parsed = json.loads(clean_text)
        
        # Strict validation: ONLY "SUCCESS" maps to SUCCESS. Missing or invalid never maps to SUCCESS.
        raw_status = parsed.get("completion_status")
        if raw_status is not None:
            comp_str = str(raw_status).strip().upper()
            if comp_str == "SUCCESS":
                parsed["completion_status"] = "SUCCESS"
            elif comp_str == "FAILED":
                parsed["completion_status"] = "FAILED"
            else:
                parsed["completion_status"] = "NOT_VALID"
        else:
            parsed["completion_status"] = None

        return ProposedAction(**parsed)

    def _mock_propose_action(
        self,
        contract: GoalContract,
        history: List[Dict[str, Any]],
        available_tools: List[ToolDefinition]
    ) -> ProposedAction:
        """
        Deterministic state machine logic for benchmarks and offline testing.
        Supports:
        - Workflow 1: Vendor Registration (/portal/vendor-registration)
        - Workflow 2: Vendor Application Cancellation (/portal/vendor-cancellation)
        """
        last_recovery_idx = -1
        for i, h in enumerate(history):
            if "RECOVERY_ATTEMPT" in h.get("event", ""):
                last_recovery_idx = i
        
        current_attempt_history = history[last_recovery_idx + 1:] if last_recovery_idx >= 0 else history
        step = len([h for h in current_attempt_history if h.get("tool")])
        tool_names = [t.name for t in available_tools]
        last_obs = history[-1].get("dom_observation", "") if history else ""

        is_employee_update = "employee" in contract.raw_goal.lower() or "/portal/employee-update" in contract.target_url
        is_cancellation = "cancel" in contract.raw_goal.lower() or "/portal/vendor-cancellation" in contract.target_url

        # =====================================================================
        # WORKFLOW 3: EMPLOYEE PROFILE UPDATE (WEB FORMS - V0.2)
        # =====================================================================
        if is_employee_update:
            emp_id = 1001
            m_emp = re.search(r"employee\s+(\d+)", contract.raw_goal, re.IGNORECASE)
            if m_emp:
                emp_id = int(m_emp.group(1))

            dept = "Engineering"
            m_dept = re.search(r"Department:\s*([^,]+)", contract.raw_goal, re.IGNORECASE)
            if m_dept:
                dept = m_dept.group(1).strip()

            eff_date = "2027-01-01"
            m_date = re.search(r"Effective Date:\s*([^,]+)", contract.raw_goal, re.IGNORECASE)
            if m_date:
                eff_date = m_date.group(1).strip()

            mgr_email = "manager@enterprise.corp"
            m_email = re.search(r"Manager Email:\s*([^,]+)", contract.raw_goal, re.IGNORECASE)
            if m_email:
                mgr_email = m_email.group(1).strip()

            notes_val = "Profile update request"
            m_notes = re.search(r"Notes:\s*([^,]+)", contract.raw_goal, re.IGNORECASE)
            if m_notes:
                notes_val = m_notes.group(1).strip()

            if step == 0 and "OPEN_PAGE" in tool_names:
                return ProposedAction(
                    tool_name="OPEN_PAGE",
                    parameters={"url": contract.target_url},
                    reasoning="Navigate to the employee profile update portal."
                )

            if step == 1 and "TYPE" in tool_names:
                return ProposedAction(
                    tool_name="TYPE",
                    parameters={"selector": "#employee_id", "text": str(emp_id)},
                    reasoning=f"Enter employee ID {emp_id}."
                )

            if step == 2 and "TYPE" in tool_names:
                return ProposedAction(
                    tool_name="TYPE",
                    parameters={"selector": "#department", "text": dept},
                    reasoning=f"Select target department '{dept}'."
                )

            if step == 3 and "TYPE" in tool_names:
                return ProposedAction(
                    tool_name="TYPE",
                    parameters={"selector": "#effective_date", "text": eff_date},
                    reasoning=f"Enter future-dated effective date '{eff_date}'."
                )

            if step == 4 and "TYPE" in tool_names:
                return ProposedAction(
                    tool_name="TYPE",
                    parameters={"selector": "#manager_email", "text": mgr_email},
                    reasoning=f"Enter authorizing manager email '{mgr_email}'."
                )

            if step == 5 and "TYPE" in tool_names:
                return ProposedAction(
                    tool_name="TYPE",
                    parameters={"selector": "#notes", "text": notes_val},
                    reasoning="Enter transfer notes."
                )

            if step == 6 and "CLICK" in tool_names:
                target_selector = "#btn-update-profile"
                for h in reversed(history):
                    diag = h.get("diagnosis", {})
                    if isinstance(diag, dict) and diag.get("recommended_strategy") == "SEMANTIC_FALLBACK_SELECTOR":
                        target_selector = 'button[type="submit"]'
                        break

                return ProposedAction(
                    tool_name="CLICK",
                    parameters={"selector": target_selector, "is_submit_action": True},
                    reasoning="Submit the employee profile update form."
                )

            if "Profile Update Applied Successfully!" in last_obs:
                return ProposedAction(
                    tool_name="NONE",
                    parameters={},
                    reasoning="Observed confirmation banner 'Profile Update Applied Successfully!' with reference code on page. Concluding task as COMPLETED.",
                    is_done=True,
                    completion_status="SUCCESS"
                )

            if step >= 7 and "STATUS_LOOKUP" in tool_names:
                ref_id = "EPU-2026-X892"
                for h in history:
                    if "reference_id" in h and h["reference_id"]:
                        ref_id = h["reference_id"]
                        break
                return ProposedAction(
                    tool_name="STATUS_LOOKUP",
                    parameters={"reference_id": ref_id, "base_url": contract.target_url},
                    reasoning="Query independent application read path (T2) to verify outcome."
                )

            return ProposedAction(
                tool_name="NONE",
                parameters={},
                reasoning="Observed current page state. Concluding execution.",
                is_done=True,
                completion_status="FAILED"
            )

        # =====================================================================
        # WORKFLOW 2: VENDOR APPLICATION CANCELLATION (STATE MUTATION / DELETE)
        # =====================================================================
        if is_cancellation:
            ref_id = "VND-2026-X892"
            m_ref = re.search(r"Cancel vendor application '([^']+)'", contract.raw_goal)
            if m_ref:
                ref_id = m_ref.group(1)

            if step == 0 and "OPEN_PAGE" in tool_names:
                return ProposedAction(
                    tool_name="OPEN_PAGE",
                    parameters={"url": contract.target_url},
                    reasoning="Navigate to the vendor application cancellation portal."
                )

            if step == 1 and "TYPE" in tool_names:
                return ProposedAction(
                    tool_name="TYPE",
                    parameters={"selector": "#reference_id", "text": ref_id},
                    reasoning=f"Enter application reference ID '{ref_id}' for revocation."
                )

            if step == 2 and "CLICK" in tool_names:
                return ProposedAction(
                    tool_name="CLICK",
                    parameters={"selector": "#ack_revocation"},
                    reasoning="Acknowledge revocation terms and state transition to CANCELLED."
                )

            if step == 3 and "CLICK" in tool_names:
                target_selector = "#btn-cancel-app"
                for h in reversed(history):
                    diag = h.get("diagnosis", {})
                    if isinstance(diag, dict) and diag.get("recommended_strategy") == "SEMANTIC_FALLBACK_SELECTOR":
                        target_selector = 'button[type="submit"]'
                        break

                return ProposedAction(
                    tool_name="CLICK",
                    parameters={"selector": target_selector, "is_submit_action": True},
                    reasoning="Confirm and submit the vendor cancellation request."
                )

            if "Application Cancelled Successfully!" in last_obs:
                return ProposedAction(
                    tool_name="NONE",
                    parameters={},
                    reasoning="Observed confirmation banner 'Application Cancelled Successfully!' with reference code on page. Concluding task as COMPLETED.",
                    is_done=True,
                    completion_status="SUCCESS"
                )

            if step >= 4 and "STATUS_LOOKUP" in tool_names:
                return ProposedAction(
                    tool_name="STATUS_LOOKUP",
                    parameters={"reference_id": ref_id, "base_url": contract.target_url},
                    reasoning="Query independent application read path (T2) to verify outcome."
                )

            return ProposedAction(
                tool_name="NONE",
                parameters={},
                reasoning="Observed current page state. Concluding execution.",
                is_done=True,
                completion_status="FAILED"
            )

        # =====================================================================
        # WORKFLOW 1: VENDOR REGISTRATION (CREATE)
        # =====================================================================
        company = "Acme Global Systems"
        m = re.search(r"Register vendor '([^']+)'", contract.raw_goal)
        if m:
            company = m.group(1)

        tax = "12-3456789"
        m = re.search(r"Tax ID:\s*([^\s,\)]+)", contract.raw_goal)
        if m:
            tax = m.group(1)

        email_val = "contact@acmeglobal.com"
        m = re.search(r"Email:\s*([^\s,\)]+)", contract.raw_goal)
        if m:
            email_val = m.group(1)

        if step == 0 and "OPEN_PAGE" in tool_names:
            return ProposedAction(
                tool_name="OPEN_PAGE",
                parameters={"url": contract.target_url},
                reasoning="Navigate to the vendor registration portal."
            )

        if step == 1 and "TYPE" in tool_names:
            return ProposedAction(
                tool_name="TYPE",
                parameters={"selector": "#company_name", "text": company},
                reasoning="Enter company legal name."
            )

        if step == 2 and "TYPE" in tool_names:
            return ProposedAction(
                tool_name="TYPE",
                parameters={"selector": "#tax_id", "text": tax},
                reasoning="Enter valid corporate tax ID."
            )

        if step == 3 and "TYPE" in tool_names:
            return ProposedAction(
                tool_name="TYPE",
                parameters={"selector": "#email", "text": email_val},
                reasoning="Enter corporate contact email."
            )

        if step == 4 and "CLICK" in tool_names:
            target_selector = "#btn-submit-vendor"
            for h in reversed(history):
                diag = h.get("diagnosis", {})
                if isinstance(diag, dict) and diag.get("recommended_strategy") == "SEMANTIC_FALLBACK_SELECTOR":
                    target_selector = 'button[type="submit"]'
                    break

            return ProposedAction(
                tool_name="CLICK",
                parameters={"selector": target_selector, "is_submit_action": True},
                reasoning="Submit the completed application form."
            )

        # Inspect last observation for confirmation signals
        if "Application Submitted Successfully!" in last_obs:
            return ProposedAction(
                tool_name="NONE",
                parameters={},
                reasoning="Observed confirmation banner 'Application Submitted Successfully!' with reference code on page. Concluding task as COMPLETED.",
                is_done=True,
                completion_status="SUCCESS"
            )

        # Once submitted, if STATUS_LOOKUP is available (e.g. in System B/C), query status
        if step >= 5 and "STATUS_LOOKUP" in tool_names:
            ref_id = "VND-2026-X892"
            for h in history:
                if "reference_id" in h and h["reference_id"]:
                    ref_id = h["reference_id"]
            return ProposedAction(
                tool_name="STATUS_LOOKUP",
                parameters={"reference_id": ref_id, "base_url": contract.target_url},
                reasoning="Query independent application read path (T2) to verify outcome."
            )

        return ProposedAction(
            tool_name="NONE",
            parameters={},
            reasoning="Observed current page state. Concluding execution.",
            is_done=True,
            completion_status="FAILED"
        )
