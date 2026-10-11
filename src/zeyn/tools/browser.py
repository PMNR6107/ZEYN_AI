"""
Concrete Browser and Application Tools for ZEYN_AI.
Implements Playwright-based browser operations and the T2 Status Lookup tool.
"""

from typing import Any, Dict, List, Optional
import httpx
from pydantic import BaseModel, Field

from src.zeyn.contracts.schema import RiskTier, VerificationStrategy
from src.zeyn.tools.base import (
    BaseTool,
    RetryPolicy,
    ToolDefinition,
    ToolResult,
    ToolStatus,
)


# --- 1. OPEN_PAGE TOOL ---

class OpenPageInput(BaseModel):
    url: str = Field(description="URL to navigate to")


class OpenPageOutput(BaseModel):
    url: str
    title: str


class OpenPageTool(BaseTool):
    def __init__(self):
        super().__init__(
            ToolDefinition(
                name="OPEN_PAGE",
                description="Navigates the browser to the specified URL.",
                input_schema=OpenPageInput,
                output_schema=OpenPageOutput,
                risk_level=RiskTier.LOW,
                required_permissions=["portal:read"],
                timeout_seconds=15.0,
                retry_policy=RetryPolicy(max_retries=2)
            )
        )

    def _run(self, params: OpenPageInput, context: Dict[str, Any]) -> ToolResult:
        page = context.get("page")
        if not page:
            return ToolResult(tool_name=self.definition.name, status=ToolStatus.FAILED, error="No active browser page in context.")
        
        response = page.goto(params.url, timeout=int(self.definition.timeout_seconds * 1000))
        status_code = response.status if response else None
        title = page.title()
        
        return ToolResult(
            tool_name=self.definition.name,
            status=ToolStatus.SUCCESS,
            output={"url": page.url, "title": title, "status_code": status_code},
            telemetry={"status_code": status_code, "url": page.url}
        )


# --- 2. READ_DOM TOOL ---

class ReadDomInput(BaseModel):
    selector: Optional[str] = Field(default=None, description="Optional CSS selector to scope read")


class ReadDomOutput(BaseModel):
    text: str
    visible_elements: List[str]


class ReadDomTool(BaseTool):
    def __init__(self):
        super().__init__(
            ToolDefinition(
                name="READ_DOM",
                description="Reads the visible text and elements from the active browser page.",
                input_schema=ReadDomInput,
                output_schema=ReadDomOutput,
                risk_level=RiskTier.LOW,
                required_permissions=["portal:read"],
                timeout_seconds=5.0
            )
        )

    def _run(self, params: ReadDomInput, context: Dict[str, Any]) -> ToolResult:
        page = context.get("page")
        if not page:
            return ToolResult(tool_name=self.definition.name, status=ToolStatus.FAILED, error="No active browser page in context.")

        if params.selector:
            locator = page.locator(params.selector)
            text = locator.inner_text() if locator.count() > 0 else ""
        else:
            text = page.inner_text("body")

        return ToolResult(
            tool_name=self.definition.name,
            status=ToolStatus.SUCCESS,
            output={"text": text, "url": page.url},
            telemetry={"length": len(text)}
        )


# --- 3. TYPE TOOL ---

class TypeInput(BaseModel):
    selector: str = Field(description="CSS selector of target input field")
    text: Optional[str] = Field(default=None, description="Text string to type into field")
    value: Optional[Any] = Field(default=None, description="Alternative field name for text")

    @property
    def target_text(self) -> str:
        if self.text is not None:
            return str(self.text)
        if self.value is not None:
            return str(self.value)
        return ""


class TypeOutput(BaseModel):
    selector: str
    typed: bool


def resolve_cascading_selector(page: Any, raw_selector: str, probe_timeout_ms: int = 100) -> str:
    """
    Cascading Selector Resolution:
    1. Primary exact selector
    2. Semantic Attribute fallback (name, id, testid)
    3. Role / Type fallback
    Each probe capped at <= 100ms to eliminate multi-second socket stalls.
    """
    selector = raw_selector.strip()
    if selector.startswith("document.querySelector(") and selector.endswith(")"):
        selector = selector[len("document.querySelector("):-1].strip("'\"")

    candidates = [selector]
    # Derive semantic fallbacks
    clean = selector.lstrip("#.").replace("-", "_")
    if selector.startswith("#"):
        candidates.append(f"[name='{clean}']")
        candidates.append(f"[data-testid='{clean}']")
        candidates.append(f"[id*='{clean[:6]}']")
    elif any(k in selector.lower() for k in ["submit", "btn", "cancel", "update", "save"]):
        candidates.append("button[type='submit']")
        candidates.append("button:has-text('Save')")
        candidates.append("button:has-text('Submit')")
        candidates.append("input[type='submit']")

    for cand in candidates:
        try:
            if hasattr(page, "locator"):
                loc = page.locator(cand)
                if loc.count() > 0:
                    return cand
        except Exception:
            continue

    return selector


class TypeTool(BaseTool):
    def __init__(self):
        super().__init__(
            ToolDefinition(
                name="TYPE",
                description="Enters text into an input, select, or textarea element.",
                input_schema=TypeInput,
                output_schema=TypeOutput,
                risk_level=RiskTier.MEDIUM,
                required_permissions=["portal:write"],
                timeout_seconds=5.0
            )
        )

    def _run(self, params: TypeInput, context: Dict[str, Any]) -> ToolResult:
        page = context.get("page")
        if not page:
            return ToolResult(tool_name=self.definition.name, status=ToolStatus.FAILED, error="No active browser page in context.")

        resolved_selector = resolve_cascading_selector(page, params.selector)
        try:
            try:
                tag = page.eval_on_selector(resolved_selector, "el => el.tagName.toLowerCase()")
            except Exception:
                tag = "input"

            actual_text = params.target_text
            if tag == "select":
                page.select_option(resolved_selector, actual_text, timeout=2000)
            else:
                page.fill(resolved_selector, actual_text, timeout=2000)

            return ToolResult(
                tool_name=self.definition.name,
                status=ToolStatus.SUCCESS,
                output={"selector": resolved_selector, "typed": True}
            )
        except Exception as e:
            return ToolResult(
                tool_name=self.definition.name,
                status=ToolStatus.FAILED,
                error=f"TypeTool failed on selector '{resolved_selector}': {str(e)}"
            )


# --- 4. CLICK TOOL ---

class ClickInput(BaseModel):
    selector: str = Field(description="CSS selector of target clickable element")
    is_submit_action: bool = Field(default=False, description="True if clicking final submission button")


class ClickOutput(BaseModel):
    selector: str
    clicked: bool


class ClickTool(BaseTool):
    def __init__(self):
        super().__init__(
            ToolDefinition(
                name="CLICK",
                description="Clicks an element matching the selector.",
                input_schema=ClickInput,
                output_schema=ClickOutput,
                risk_level=RiskTier.HIGH,  # High risk when executing mutations/submits
                required_permissions=["portal:write"],
                timeout_seconds=8.0
            )
        )

    def _run(self, params: ClickInput, context: Dict[str, Any]) -> ToolResult:
        page = context.get("page")
        if not page:
            return ToolResult(tool_name=self.definition.name, status=ToolStatus.FAILED, error="No active browser page in context.")

        resolved_selector = resolve_cascading_selector(page, params.selector)
        try:
            page.click(resolved_selector, timeout=2000)
            return ToolResult(
                tool_name=self.definition.name,
                status=ToolStatus.SUCCESS,
                output={"selector": resolved_selector, "clicked": True}
            )
        except Exception as e:
            return ToolResult(
                tool_name=self.definition.name,
                status=ToolStatus.FAILED,
                error=f"ClickTool failed on selector '{resolved_selector}': {str(e)}"
            )


# --- 5. STATUS_LOOKUP TOOL (T2 INDEPENDENT READ PATH) ---

class StatusLookupInput(BaseModel):
    reference_id: str = Field(description="Application reference ID to query")
    base_url: str = Field(default="http://127.0.0.1:8000", description="Target base URL")


class StatusLookupOutput(BaseModel):
    reference_id: str
    status: str
    found: bool
    data: Dict[str, Any]


class StatusLookupTool(BaseTool):
    """
    Dedicated T2 Independent Application Read Path Tool.
    Queries the mock application's independent verification API/endpoint.
    Directly reflects persisted database state.
    """
    def __init__(self):
        super().__init__(
            ToolDefinition(
                name="STATUS_LOOKUP",
                description="Queries the independent application read path (T2) to inspect persisted record state.",
                input_schema=StatusLookupInput,
                output_schema=StatusLookupOutput,
                risk_level=RiskTier.LOW,
                required_permissions=["portal:read"],
                timeout_seconds=5.0,
                verification_strategy=VerificationStrategy.INDEPENDENT_READ_BACK
            )
        )

    def _run(self, params: StatusLookupInput, context: Dict[str, Any]) -> ToolResult:
        ref = params.reference_id.strip()
        if ref.startswith("EPU-"):
            url = f"{params.base_url.rstrip('/')}/api/v1/employee-updates/{ref}"
        else:
            url = f"{params.base_url.rstrip('/')}/api/v1/applications/{ref}"
        try:
            with httpx.Client(timeout=self.definition.timeout_seconds) as client:
                resp = client.get(url)
            
            if resp.status_code == 200:
                body = resp.json()
                return ToolResult(
                    tool_name=self.definition.name,
                    status=ToolStatus.SUCCESS,
                    output={"reference_id": params.reference_id, "status": body.get("status"), "found": True, "data": body},
                    telemetry={"status_code": 200, "source": url}
                )
            elif resp.status_code == 404:
                return ToolResult(
                    tool_name=self.definition.name,
                    status=ToolStatus.SUCCESS,
                    output={"reference_id": params.reference_id, "status": "NOT_FOUND", "found": False, "data": {}},
                    telemetry={"status_code": 404, "source": url}
                )
            else:
                return ToolResult(
                    tool_name=self.definition.name,
                    status=ToolStatus.FAILED,
                    error=f"Unexpected status code {resp.status_code}",
                    telemetry={"status_code": resp.status_code, "source": url}
                )
        except Exception as e:
            return ToolResult(
                tool_name=self.definition.name,
                status=ToolStatus.FAILED,
                error=f"Network read error: {e}"
            )
