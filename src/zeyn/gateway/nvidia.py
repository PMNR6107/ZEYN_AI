"""
NVIDIA NIM Model Gateway for ZEYN_AI (GLM-5.3).
Provides OpenAI-compatible chat completion routing to NVIDIA's hosted endpoint:
https://integrate.api.nvidia.com/v1

Supports:
- Model: z-ai/glm-5.3 (and z-ai/glm-5.3-flash)
- Reasoning Effort: low | high | max (ZEYN_REASONING_EFFORT)
- Strict Completion Invariance: SUCCESS, FAILED, None, NOT_VALID
- Compact Task State representation
- Safe error handling and bounded retry backoff
- Deterministic mock replay mode for benchmarks and offline testing
"""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
import httpx
from openai import OpenAI

from src.zeyn.contracts.action_plan import ActionPlan, PlannedAction, ActionType
from src.zeyn.contracts.schema import GoalContract
from src.zeyn.gateway.base import BaseModelGateway, ProposedAction
from src.zeyn.tools.base import ToolDefinition

load_dotenv()


class NvidiaGateway(BaseModelGateway):
    """
    ModelGateway adapter for NVIDIA NIM API.
    Interacts with hosted models such as z-ai/glm-5.3 via OpenAI-compatible endpoints.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: str = "https://integrate.api.nvidia.com/v1",
        reasoning_effort: Optional[str] = None,
        timeout: float = 45.0,
        mock_mode: bool = False
    ):
        raw_key = api_key or os.getenv("NVIDIA_API_KEY", "")
        self.api_key = raw_key.strip("'\"") if raw_key else None
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name or os.getenv("NVIDIA_MODEL_NAME") or "z-ai/glm-5.3"
        self.reasoning_effort = reasoning_effort or os.getenv("ZEYN_REASONING_EFFORT", "high")
        if self.reasoning_effort not in ["low", "high", "max"]:
            self.reasoning_effort = "high"
        self.timeout = float(os.getenv("ZEYN_TIMEOUT_SECONDS", "20.0"))
        self.mock_mode = mock_mode or (not self.api_key)

        self._client: Optional[OpenAI] = None
        if self.api_key:
            http_client = httpx.Client(
                timeout=httpx.Timeout(connect=5.0, read=self.timeout, write=5.0, pool=5.0)
            )
            self._client = OpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                http_client=http_client,
                max_retries=0
            )

        # Telemetry metrics accumulator for observability
        self.telemetry = {
            "provider": "nvidia",
            "model": self.model_name,
            "reasoning_effort": self.reasoning_effort,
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
        Proposes the next action within the bounds of the Goal Contract.
        Uses NVIDIA GLM-5.3 in live mode, or deterministic state-machine in mock mode.
        """
        if self.mock_mode:
            return self._mock_propose_action(contract, history, available_tools)

        return self._call_nvidia_api(contract, history, available_tools)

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
        for i, h in enumerate(history):
            if "RECOVERY_ATTEMPT" in h.get("event", ""):
                last_recovery_idx = i

        current_attempt_history = history[last_recovery_idx + 1:] if last_recovery_idx >= 0 else history
        recent_steps = []
        for h in current_attempt_history[-4:]:
            step_item = {
                "step": h.get("step"),
                "tool": h.get("tool"),
                "status": h.get("status"),
                "output": h.get("output", {}),
            }
            if h.get("error"):
                step_item["error"] = h.get("error")
            if h.get("dom_observation"):
                # Compact snippet: limit to 250 characters
                step_item["observation"] = h["dom_observation"][:250].strip()
            recent_steps.append(step_item)

        recovery_note = ""
        if last_recovery_idx >= 0:
            recovery_note = (
                "[RECOVERY NOTICE]: A previous attempt failed independent verification. "
                "The portal has been reloaded. You must re-execute the required fields and submit again.\n"
            )

        state = (
            f"Goal: {contract.raw_goal}\n"
            f"Target URL: {contract.target_url}\n"
            f"Allowed Tools: {[t.name for t in available_tools]}\n"
            f"{recovery_note}"
            f"Execution History (Current Attempt): {json.dumps(recent_steps)}\n"
            "Propose the next action as JSON."
        )
        return state

    def _call_nvidia_api(
        self,
        contract: GoalContract,
        history: List[Dict[str, Any]],
        available_tools: List[ToolDefinition]
    ) -> ProposedAction:
        """
        Executes OpenAI-compatible chat completion against NVIDIA NIM API.
        Enforces bounded retries, telemetry capture, and strict schema parsing.
        """
        system_instruction = (
            "You are an autonomous web automation agent for enterprise portals.\n"
            "You interact with web forms using browser tools.\n"
            "Supported workflows:\n"
            "- Vendor Registration (/portal/vendor-registration):\n"
            "  * #company_name: text input for legal company name\n"
            "  * #tax_id: text input for Tax ID / EIN (format: XX-XXXXXXX)\n"
            "  * #email: text input for corporate contact email\n"
            "  * #service_tier: dropdown selector (STANDARD or STRATEGIC)\n"
            "  * #btn-submit-vendor: submit button (CLICK with is_submit_action=true)\n"
            "- Vendor Cancellation (/portal/vendor-cancellation):\n"
            "  * #reference_id: text input for application reference ID (e.g. VND-2026-X892)\n"
            "  * #ack_revocation: checkbox acknowledging cancellation (CLICK to check)\n"
            "  * #btn-cancel-app: confirm cancellation button (CLICK with is_submit_action=true)\n"
            "- Employee Profile Update (/portal/employee-update):\n"
            "  * #employee_id: number input for target employee ID (e.g. 1001)\n"
            "  * #department: dropdown select for department (Engineering, Sales, Marketing, Operations, HR, Finance)\n"
            "  * #effective_date: date input for effective date (format: YYYY-MM-DD)\n"
            "  * #manager_email: text input for authorizing manager email\n"
            "  * #notes: textarea for transfer justification\n"
            "  * #btn-update-profile: submit button (CLICK with is_submit_action=true)\n\n"
            "RULES:\n"
            "1. Output ONLY a valid JSON object matching the ProposedAction schema:\n"
            "   {\n"
            '     "tool_name": "TOOL_NAME",\n'
            '     "parameters": { ... },\n'
            '     "reasoning": "Brief justification",\n'
            '     "is_done": false,\n'
            '     "completion_status": null\n'
            "   }\n"
            "2. Propose exactly ONE action at a time.\n"
            "3. When submitting forms, use CLICK with is_submit_action=true.\n"
            "4. When concluding the task (is_done=true), you MUST set 'completion_status':\n"
            "   - 'SUCCESS' ONLY if confirmation banner and reference ID are clearly visible.\n"
            "   - 'FAILED' if an unrecoverable server error or failure occurred.\n"
            "   If is_done is false, set completion_status to null.\n"
            "5. Never output markdown outside the JSON block."
        )

        allowed_names = [t.name for t in available_tools]
        system_instruction += f"\nALLOWED TOOL NAMES: {allowed_names}\nYou MUST choose tool_name exclusively from this list."

        user_content = self._format_compact_task_state(contract, history, available_tools)

        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_content}
        ]

        client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=30.0,
            max_retries=0
        )

        extra_body: Dict[str, Any] = {}
        if "nemotron" in self.model_name.lower():
            extra_body["chat_template_kwargs"] = {"enable_thinking": False}
        elif self.reasoning_effort:
            extra_body["reasoning_effort"] = self.reasoning_effort

        max_attempts = 4
        last_exception = None

        for attempt in range(max_attempts):
            t_start = time.perf_counter()
            self.telemetry["total_calls"] += 1
            try:
                stream_resp = client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=0.1,
                    max_tokens=400,
                    extra_body=extra_body if extra_body else None,
                    stream=True
                )
                content = ""
                reasoning = ""
                for chunk in stream_resp:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if getattr(delta, "reasoning_content", None):
                        reasoning += delta.reasoning_content
                    if delta.content:
                        content += delta.content

                duration_ms = (time.perf_counter() - t_start) * 1000.0
                self.telemetry["total_latency_ms"] += duration_ms
                return self._clean_and_parse_action(content, reasoning_text=reasoning)
            except Exception as e:
                last_exception = e
                self.telemetry["last_error"] = str(e)
                if attempt < max_attempts - 1:
                    time.sleep(1.0 * (attempt + 1))
                    continue

        if not self.mock_mode:
            if last_exception:
                raise last_exception
            raise RuntimeError(f"NVIDIA API failed after {max_attempts} attempts: {self.telemetry.get('last_error')}")

        return self._mock_propose_action(contract, history, available_tools)

    def _clean_and_parse_action(self, text: str, reasoning_text: Optional[str] = None) -> ProposedAction:
        """
        Enforces Strict Completion Parsing:
        - SUCCESS -> SUCCESS (candidate completion only)
        - FAILED -> FAILED (safe failure)
        - missing -> None (safe failure, NEVER inferred)
        - invalid/unrecognized -> NOT_VALID (safe failure)
        - Markdown-wrapped JSON safely extracted
        """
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
        Guarantees exact behavioral parity across providers when evaluated against benchmarks.
        """
        from src.zeyn.gateway.gemini import GeminiGateway
        return GeminiGateway(mock_mode=True)._mock_propose_action(contract, history, available_tools)

    def _generate_plan_impl(self, contract: GoalContract) -> ActionPlan:
        """
        LLM Call #1: Generates a complete, structured ActionPlan using NVIDIA NIM API.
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
            '  ]\n'
            "}"
        )

        user_content = (
            f"Goal: {contract.raw_goal}\n"
            f"Workflow: {contract.workflow}\n"
            f"Target URL: {contract.target_url}\n"
            f"Available Fields: {list(contract.parameters.keys())}\n\n"
            "Generate complete structured ActionPlan JSON."
        )

        extra_body: Dict[str, Any] = {}
        if "nemotron" in self.model_name.lower():
            extra_body["chat_template_kwargs"] = {"enable_thinking": False}

        for attempt in range(3):
            t_start = time.perf_counter()
            try:
                client = OpenAI(
                    base_url=self.base_url,
                    api_key=self.api_key,
                    timeout=self.timeout,
                    max_retries=0
                )
                completion = client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content}
                    ],
                    temperature=0.1,
                    max_tokens=500,
                    extra_body=extra_body,
                    stream=False
                )
                duration_ms = (time.perf_counter() - t_start) * 1000.0
                self.telemetry["total_calls"] += 1
                self.telemetry["total_latency_ms"] += duration_ms

                usage = getattr(completion, "usage", None)
                if usage:
                    self.telemetry["prompt_tokens"] += getattr(usage, "prompt_tokens", 0)
                    self.telemetry["completion_tokens"] += getattr(usage, "completion_tokens", 0)
                    self.telemetry["total_tokens"] += getattr(usage, "total_tokens", 0)

                content = completion.choices[0].message.content
                return self._parse_action_plan(content, contract)
            except Exception as e:
                self.telemetry["last_error"] = str(e)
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

        return self._generate_plan_impl(contract)

    def _parse_action_plan(self, text: Optional[str], contract: GoalContract) -> ActionPlan:
        if not text:
            return self._deterministic_default_plan(contract)
        clean = text.strip()
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", clean)
        if match:
            clean = match.group(1).strip()
        else:
            obj_match = re.search(r"(\{[\s\S]*\})", clean)
            if obj_match:
                clean = obj_match.group(1).strip()
        try:
            data = json.loads(clean)
            return ActionPlan(**data)
        except Exception:
            return self._deterministic_default_plan(contract)

    def _deterministic_default_plan(self, contract: GoalContract) -> ActionPlan:
        actions = [PlannedAction(type=ActionType.NAVIGATE, target=contract.target_url)]
        for field_name in contract.parameters.keys():
            actions.append(PlannedAction(type=ActionType.FILL, field=field_name))
        actions.append(PlannedAction(type=ActionType.SUBMIT))
        return ActionPlan(workflow=contract.workflow, actions=actions)

