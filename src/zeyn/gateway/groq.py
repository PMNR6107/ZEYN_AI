"""
Groq Model Gateway for ZEYN_AI (e.g. openai/gpt-oss-120b).
Provides high-speed, OpenAI-compatible chat completion routing to Groq's API:
https://api.groq.com/openai/v1

Supports:
- Model: openai/gpt-oss-120b (and other Groq hosted models)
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

from src.zeyn.contracts.schema import GoalContract
from src.zeyn.gateway.base import BaseModelGateway, ProposedAction
from src.zeyn.tools.base import ToolDefinition

load_dotenv()


class GroqGateway(BaseModelGateway):
    """
    ModelGateway adapter for Groq API.
    Interacts with hosted models such as openai/gpt-oss-120b via OpenAI-compatible endpoints.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: str = "https://api.groq.com/openai/v1",
        timeout: float = 30.0,
        mock_mode: bool = False
    ):
        raw_key = api_key or os.getenv("GROQ_API_KEY", "")
        self.api_key = raw_key.strip("'\"") if raw_key else None
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name or os.getenv("GROQ_MODEL_NAME") or os.getenv("ZEYN_MODEL_NAME") or "openai/gpt-oss-120b"
        self.timeout = float(os.getenv("ZEYN_TIMEOUT_SECONDS", str(timeout)))
        self.mock_mode = mock_mode or (not self.api_key)

        # Telemetry metrics accumulator for observability
        self.telemetry = {
            "provider": "groq",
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
        Proposes the next action within the bounds of the Goal Contract.
        Uses Groq API in live mode, or deterministic state-machine in mock mode.
        """
        if self.mock_mode:
            return self._mock_propose_action(contract, history, available_tools)

        return self._call_groq_api(contract, history, available_tools)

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
                step_item["observation"] = h["dom_observation"][:250].strip()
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
            f"Execution History (Current Attempt): {json.dumps(recent_steps)}\n"
            "Propose the next action as JSON."
        )
        return state

    def _call_groq_api(
        self,
        contract: GoalContract,
        history: List[Dict[str, Any]],
        available_tools: List[ToolDefinition]
    ) -> ProposedAction:
        """
        Executes OpenAI-compatible chat completion against Groq API.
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
            '     "reasoning": "Brief justification",\n'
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
        # Keep completion tokens concise to prevent exceeding TPM limits
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_instruction + "\nKeep 'reasoning' extremely brief (1 short sentence)."},
                {"role": "user", "content": user_content}
            ],
            "temperature": 0.1,
            "max_completion_tokens": 180
        }

        url = f"{self.base_url}/chat/completions"

        for attempt in range(8):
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
                    reasoning = msg.get("reasoning")
                    return self._clean_and_parse_action(content, reasoning_text=reasoning)
                elif resp.status_code == 429:
                    retry_after_str = resp.headers.get("retry-after")
                    sleep_sec = 2.0
                    if retry_after_str:
                        try:
                            sleep_sec = float(retry_after_str) + 0.5
                        except Exception:
                            sleep_sec = 2.0
                    else:
                        try:
                            err_data = resp.json()
                            msg = err_data.get("error", {}).get("message", "")
                            m = re.search(r"try again in ([0-9.]+)s", msg)
                            if m:
                                sleep_sec = float(m.group(1)) + 0.5
                        except Exception:
                            pass
                    print(f"\n[GroqGateway] Rate limit 429 encountered, sleeping {sleep_sec:.1f}s (retry {attempt+1}/8)...")
                    time.sleep(sleep_sec)
                    continue
                elif resp.status_code in [502, 503, 504]:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                else:
                    err_msg = f"HTTP {resp.status_code}: {resp.text[:120]}"
                    self.telemetry["last_error"] = err_msg
                    print(f"[GroqGateway] {err_msg}")
                    break
            except Exception as e:
                self.telemetry["last_error"] = str(e)
                if attempt < 7:
                    time.sleep(1.5)
                    continue
                print(f"[GroqGateway] API call exception: {e}.")

        if not self.mock_mode:
            raise RuntimeError(f"Groq API call failed after 8 attempts: {self.telemetry.get('last_error')}")
        return self._mock_propose_action(contract, history, available_tools)

    def _clean_and_parse_action(self, text: Optional[str], reasoning_text: Optional[str] = None) -> ProposedAction:
        clean_text = (text or "").strip()
        if not clean_text and reasoning_text:
            clean_text = reasoning_text.strip()

        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", clean_text)
        if json_match:
            clean_text = json_match.group(1).strip()
        else:
            obj_match = re.search(r"(\{[\s\S]*\})", clean_text)
            if obj_match:
                clean_text = obj_match.group(1).strip()

        parsed = json.loads(clean_text)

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
        """Deterministic replay fallback."""
        from src.zeyn.gateway.gemini import GeminiGateway
        fallback_gw = GeminiGateway(mock_mode=True)
        return fallback_gw._mock_propose_action(contract, history, available_tools)
