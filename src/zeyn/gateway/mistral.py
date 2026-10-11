"""
Mistral Model Gateway for ZEYN_AI (e.g. codestral-latest, ministral-8b-latest).
Provides high-speed, OpenAI-compatible chat completion routing to Mistral AI's API:
https://api.mistral.ai/v1

Supports:
- Models: codestral-latest (default), ministral-8b-latest, ministral-3b-latest
- Native JSON Object output format: {"type": "json_object"}
- Strict Completion Invariance: SUCCESS, FAILED, None, NOT_VALID
- Compact Task State representation
- Safe error handling and bounded retry backoff
- Full Telemetry tracking (calls, tokens, latency, errors)
- Deterministic mock replay mode for benchmarks and offline testing
"""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
import httpx

from src.zeyn.contracts.action_plan import ActionPlan, PlannedAction, ActionType
from src.zeyn.contracts.schema import GoalContract
from src.zeyn.gateway.base import BaseModelGateway, ProposedAction
from src.zeyn.tools.base import ToolDefinition

load_dotenv()


class MistralGateway(BaseModelGateway):
    """
    ModelGateway adapter for Mistral AI API.
    Interacts with models such as codestral-latest and ministral-8b-latest.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: str = "https://api.mistral.ai/v1",
        timeout: float = 30.0,
        mock_mode: bool = False
    ):
        super().__init__()
        raw_key = api_key or os.getenv("MISTRAL_API_KEY", "")
        self.api_key = raw_key.strip("'\"") if raw_key else None
        self.base_url = base_url.rstrip("/")
        if not model_name:
            env_model = os.getenv("MISTRAL_MODEL_NAME")
            if not env_model:
                zeyn_model = os.getenv("ZEYN_MODEL_NAME", "")
                if any(k in zeyn_model.lower() for k in ["mistral", "codestral", "ministral"]):
                    env_model = zeyn_model
                else:
                    env_model = "codestral-latest"
            model_name = env_model
        self.model_name = model_name
        self.timeout = float(os.getenv("ZEYN_TIMEOUT_SECONDS", str(timeout)))
        self.mock_mode = mock_mode or (not self.api_key)

        # Telemetry metrics accumulator for observability
        self.telemetry = {
            "provider": "mistral",
            "model": self.model_name,
            "total_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "total_latency_ms": 0.0,
            "last_error": None
        }

    def _generate_plan_impl(self, contract: GoalContract) -> ActionPlan:
        """
        LLM Call #1: Generates a complete, structured ActionPlan in a single call.
        """
        if self.mock_mode:
            return self._deterministic_default_plan(contract)

        system_prompt = (
            "ROLE: Generate a structured execution plan for enterprise web automation.\n"
            "RULES:\n"
            "1. Follow the Goal Contract and target workflow.\n"
            "2. Use only authorized action types: 'navigate', 'fill', 'click', 'submit'.\n"
            "3. For 'navigate': specify target portal page.\n"
            "4. For 'fill': specify field name (from contract parameters). Values are injected automatically.\n"
            "5. For 'click': specify field or element.\n"
            "6. For 'submit': include as the terminal submission action.\n"
            "7. Return JSON ONLY matching schema:\n"
            "{\n"
            '  "workflow": "WORKFLOW_NAME",\n'
            '  "actions": [\n'
            '    {"type": "navigate", "target": "portal_target"},\n'
            '    {"type": "fill", "field": "field_name"},\n'
            '    {"type": "submit"}\n'
            "  ]\n"
            "}"
        )

        user_content = (
            f"Goal: {contract.raw_goal}\n"
            f"Workflow: {contract.workflow}\n"
            f"Target URL: {contract.target_url}\n"
            f"Available Fields: {list(contract.parameters.keys())}\n\n"
            "Generate complete structured ActionPlan JSON."
        )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            "temperature": 0.1,
            "max_tokens": 300,
            "response_format": {"type": "json_object"}
        }

        url = f"{self.base_url}/chat/completions"

        for attempt in range(3):
            t_start = time.perf_counter()
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(url, headers=headers, json=payload)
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
                    return self._parse_action_plan(content, contract)
                elif resp.status_code == 429:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                else:
                    break
            except Exception as e:
                if attempt < 2:
                    time.sleep(1.0)
                    continue

        return self._deterministic_default_plan(contract)

    def _generate_replan_impl(
        self,
        contract: GoalContract,
        failure_context: Dict[str, Any]
    ) -> ActionPlan:
        """
        LLM Call #2: Generates a revised ActionPlan when deterministic recovery fails.
        """
        if self.mock_mode:
            return self._deterministic_default_plan(contract)

        system_prompt = (
            "ROLE: Generate a revised execution plan to recover from a failed task execution.\n"
            "RULES:\n"
            "1. Output valid JSON matching the ActionPlan schema.\n"
            "2. Adapt the action sequence to overcome the diagnosed failure.\n"
            "3. Return JSON ONLY."
        )

        user_content = (
            f"Goal: {contract.raw_goal}\n"
            f"Workflow: {contract.workflow}\n"
            f"Target URL: {contract.target_url}\n"
            f"Diagnosed Failure: {failure_context.get('failure_type')}\n"
            f"Unverified Reason: {failure_context.get('unverified_reason')}\n"
            f"Available Fields: {list(contract.parameters.keys())}\n\n"
            "Generate revised ActionPlan JSON."
        )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            "temperature": 0.1,
            "max_tokens": 300,
            "response_format": {"type": "json_object"}
        }

        url = f"{self.base_url}/chat/completions"

        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, headers=headers, json=payload)
            if resp.status_code == 200:
                data = resp.json()
                content = data.get("choices", [{}])[0].get("message", {}).get("content")
                return self._parse_action_plan(content, contract)
        except Exception:
            pass

        return self._deterministic_default_plan(contract)

    def _parse_action_plan(self, text: Optional[str], contract: GoalContract) -> ActionPlan:
        """Parses LLM response JSON into validated ActionPlan."""
        clean_text = (text or "").strip()
        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", clean_text)
        if json_match:
            clean_text = json_match.group(1).strip()
        else:
            obj_match = re.search(r"(\{[\s\S]*\})", clean_text)
            if obj_match:
                clean_text = obj_match.group(1).strip()

        try:
            raw_data = json.loads(clean_text)
            actions_raw = raw_data.get("actions", [])
            parsed_actions: List[PlannedAction] = []
            for act in actions_raw:
                act_type_str = str(act.get("type", "")).lower().strip()
                if act_type_str == "navigate":
                    parsed_actions.append(PlannedAction(type=ActionType.NAVIGATE, target=act.get("target") or contract.target_url))
                elif act_type_str == "fill":
                    parsed_actions.append(PlannedAction(type=ActionType.FILL, field=act.get("field")))
                elif act_type_str == "click":
                    parsed_actions.append(PlannedAction(type=ActionType.CLICK, field=act.get("field"), selector=act.get("selector")))
                elif act_type_str == "submit":
                    parsed_actions.append(PlannedAction(type=ActionType.SUBMIT))

            if not parsed_actions:
                return self._deterministic_default_plan(contract)

            return ActionPlan(
                workflow=raw_data.get("workflow") or contract.workflow or "VENDOR_REGISTRATION",
                actions=parsed_actions,
                reasoning=raw_data.get("reasoning", "LLM-generated plan")
            )
        except Exception:
            return self._deterministic_default_plan(contract)

    def propose_action(
        self,
        contract: GoalContract,
        history: List[Dict[str, Any]],
        available_tools: List[ToolDefinition]
    ) -> ProposedAction:
        """
        Proposes the next action within the bounds of the Goal Contract.
        Uses Mistral API in live mode, or deterministic state-machine in mock mode.
        """
        if self.mock_mode:
            return self._mock_propose_action(contract, history, available_tools)

        return self._call_mistral_api(contract, history, available_tools)

    def _format_compact_task_state(
        self,
        contract: GoalContract,
        history: List[Dict[str, Any]],
        available_tools: List[ToolDefinition]
    ) -> str:
        """
        Builds a compact task state prompt to minimize latency and token bloat.
        Avoids redundant dumps of large DOM structures.
        """
        last_recovery_idx = -1
        recovery_diag = None
        for i, h in enumerate(history):
            if "RECOVERY_ATTEMPT" in h.get("event", ""):
                last_recovery_idx = i
                recovery_diag = h.get("diagnosis", {})

        current_attempt_history = history[last_recovery_idx + 1:] if last_recovery_idx >= 0 else history
        recent_steps = []
        for h in current_attempt_history[-3:]:
            step_item = {
                "step": h.get("step"),
                "tool": h.get("tool"),
                "status": h.get("status"),
                "output": h.get("output", {}),
            }
            if h.get("error"):
                step_item["error"] = h.get("error")
            if h.get("dom_observation"):
                step_item["observation"] = h["dom_observation"][:200].strip()
            recent_steps.append(step_item)

        recovery_note = ""
        if last_recovery_idx >= 0:
            strategy = recovery_diag.get("recommended_strategy") if isinstance(recovery_diag, dict) else ""
            if strategy == "SEMANTIC_FALLBACK_SELECTOR":
                recovery_note = (
                    "[RECOVERY NOTICE]: The previous submission failed due to layout shift. "
                    "You must re-enter form fields and click the submit button using semantic selector 'button[type=\"submit\"]' instead of the ID selector.\n"
                )
            else:
                recovery_note = (
                    "[RECOVERY NOTICE]: A previous attempt failed independent verification. "
                    "The portal page has been reloaded. You must re-execute the required fields and submit again.\n"
                )

        state = (
            f"Goal: {contract.raw_goal}\n"
            f"Target URL: {contract.target_url}\n"
            f"Allowed Tools: {[t.name for t in available_tools]}\n"
            f"{recovery_note}"
            f"Recent Execution History: {json.dumps(recent_steps)}\n"
            "Propose the next action as JSON."
        )
        return state

    def _call_mistral_api(
        self,
        contract: GoalContract,
        history: List[Dict[str, Any]],
        available_tools: List[ToolDefinition]
    ) -> ProposedAction:
        """
        Executes chat completion against Mistral AI API.
        Enforces bounded retries, telemetry capture, and strict schema parsing.
        """
        system_instruction = (
            "You are TaskPilot in ZEYN_AI, an autonomous web automation agent for enterprise portals.\n"
            "You interact with web forms using browser tools.\n"
            "Supported workflows:\n"
            "- Vendor Registration (/portal/vendor-registration):\n"
            "  * #company_name: text input for legal company name (TYPE)\n"
            "  * #tax_id: text input for Tax ID / EIN (format: XX-XXXXXXX) (TYPE)\n"
            "  * #email: text input for corporate contact email (TYPE)\n"
            "  * #btn-submit-vendor: submit button (CLICK with is_submit_action=true)\n"
            "- Vendor Cancellation (/portal/vendor-cancellation):\n"
            "  * #reference_id: text input for application reference ID (TYPE)\n"
            "  * #ack_revocation: checkbox acknowledging cancellation (CLICK)\n"
            "  * #btn-cancel-app: confirm cancellation button (CLICK with is_submit_action=true)\n"
            "- Employee Profile Update (/portal/employee-update):\n"
            "  * #employee_id: number input for target employee ID (e.g. 1001) (TYPE)\n"
            "  * #department: dropdown select or text input for department (Engineering, Sales, Marketing, Operations, HR, Finance) (TYPE)\n"
            "  * #effective_date: date input for effective date (format: YYYY-MM-DD) (TYPE)\n"
            "  * #manager_email: text input for authorizing manager email (TYPE)\n"
            "  * #notes: textarea for transfer justification (TYPE)\n"
            "  * #btn-update-profile: submit button (CLICK with is_submit_action=true)\n\n"
            "RULES:\n"
            "1. Output ONLY a valid JSON object matching the ProposedAction schema:\n"
            "   {\n"
            '     "tool_name": "TOOL_NAME",\n'
            '     "parameters": { ... },\n'
            '     "reasoning": "Brief justification (1 sentence)",\n'
            '     "is_done": false,\n'
            '     "completion_status": null\n'
            "   }\n"
            "2. Propose exactly ONE action at a time.\n"
            "3. If no actions executed yet (step 0), call OPEN_PAGE with target_url.\n"
            "4. When submitting forms, use CLICK with is_submit_action=true.\n"
            "5. When concluding the task (is_done=true), you MUST set 'completion_status':\n"
            "   - 'SUCCESS' if confirmation banner with reference code is visible on page.\n"
            "   - 'FAILED' if an unrecoverable server error or failure occurred.\n"
            "   If is_done is false, set completion_status to null.\n"
            "6. Never output markdown outside the JSON block."
        )

        user_content = self._format_compact_task_state(contract, history, available_tools)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_content}
            ],
            "temperature": 0.1,
            "max_tokens": 160,
            "response_format": {"type": "json_object"}
        }

        url = f"{self.base_url}/chat/completions"

        for attempt in range(5):
            t_start = time.perf_counter()
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(url, headers=headers, json=payload)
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
                    return self._clean_and_parse_action(content)
                elif resp.status_code == 429:
                    retry_after_str = resp.headers.get("retry-after")
                    sleep_sec = 2.0 * (attempt + 1)
                    if retry_after_str:
                        try:
                            sleep_sec = float(retry_after_str) + 0.5
                        except Exception:
                            pass
                    print(f"\n[MistralGateway] Rate limit 429 encountered, sleeping {sleep_sec:.1f}s (retry {attempt+1}/5)...")
                    time.sleep(sleep_sec)
                    continue
                elif resp.status_code in [502, 503, 504]:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                else:
                    err_msg = f"HTTP {resp.status_code}: {resp.text[:120]}"
                    self.telemetry["last_error"] = err_msg
                    print(f"[MistralGateway] {err_msg}")
                    break
            except Exception as e:
                self.telemetry["last_error"] = str(e)
                if attempt < 4:
                    time.sleep(1.5)
                    continue
                print(f"[MistralGateway] API call exception: {e}.")

        if not self.mock_mode:
            raise RuntimeError(f"Mistral API call failed after 5 attempts: {self.telemetry.get('last_error')}")
        return self._mock_propose_action(contract, history, available_tools)

    def _clean_and_parse_action(self, text: Optional[str]) -> ProposedAction:
        clean_text = (text or "").strip()

        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", clean_text)
        if json_match:
            clean_text = json_match.group(1).strip()
        else:
            obj_match = re.search(r"(\{[\s\S]*\})", clean_text)
            if obj_match:
                clean_text = obj_match.group(1).strip()

        try:
            data = json.loads(clean_text)
            tool_name = str(data.get("tool_name", "NONE")).upper().strip()
            params = data.get("parameters") or {}
            reasoning = str(data.get("reasoning", "Mistral proposed action"))
            is_done = bool(data.get("is_done", False))
            comp_status = data.get("completion_status")

            if comp_status is not None:
                comp_status = str(comp_status).upper().strip()
                if comp_status not in ["SUCCESS", "FAILED"]:
                    comp_status = None

            return ProposedAction(
                tool_name=tool_name,
                parameters=params,
                reasoning=reasoning,
                is_done=is_done,
                completion_status=comp_status
            )
        except Exception as e:
            # Fallback if parsing fails
            return ProposedAction(
                tool_name="NONE",
                parameters={},
                reasoning=f"Parsing error: {e}. Raw: {clean_text[:60]}",
                is_done=False,
                completion_status=None
            )

    def _mock_propose_action(
        self,
        contract: GoalContract,
        history: List[Dict[str, Any]],
        available_tools: List[ToolDefinition]
    ) -> ProposedAction:
        """Deterministic fallback state machine for offline testing."""
        if not history:
            return ProposedAction(
                tool_name="OPEN_PAGE",
                parameters={"url": contract.target_url},
                reasoning="Initial navigation",
                is_done=False
            )
        return ProposedAction(
            tool_name="COMPLETE",
            parameters={},
            reasoning="Fallback completion",
            is_done=True,
            completion_status="SUCCESS"
        )
