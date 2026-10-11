"""
Base Tool Abstractions and Tool Registry for ZEYN_AI.
Defines formal tool metadata: input/output schemas, risk levels, permissions,
timeouts, retry policies, and verification strategies.
"""

from abc import ABC, abstractmethod
from enum import Enum
import time
from typing import Any, Dict, List, Optional, Type
from pydantic import BaseModel, ConfigDict, Field

from src.zeyn.contracts.schema import RiskTier, VerificationStrategy


class ToolStatus(str, Enum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"


class RetryPolicy(BaseModel):
    max_retries: int = 2
    backoff_factor: float = 1.5
    retryable_errors: List[str] = Field(default_factory=lambda: ["TimeoutError", "ConnectionError"])


class ToolDefinition(BaseModel):
    name: str
    description: str
    input_schema: Type[BaseModel]
    output_schema: Type[BaseModel]
    risk_level: RiskTier
    required_permissions: List[str]
    timeout_seconds: float = 10.0
    retry_policy: RetryPolicy = Field(default_factory=RetryPolicy)
    verification_strategy: Optional[VerificationStrategy] = None

    model_config = ConfigDict(arbitrary_types_allowed=True)


class ToolResult(BaseModel):
    tool_name: str
    status: ToolStatus
    output: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    execution_time_ms: float = 0.0
    telemetry: Dict[str, Any] = Field(default_factory=dict)


class BaseTool(ABC):
    """Abstract Base Class for all ZEYN_AI executable tools."""

    def __init__(self, definition: ToolDefinition):
        self.definition = definition

    @abstractmethod
    def _run(self, params: BaseModel, context: Dict[str, Any]) -> ToolResult:
        """Subclasses implement concrete execution logic."""
        pass

    def execute(self, params: Dict[str, Any], context: Dict[str, Any] = None) -> ToolResult:
        """Validates input schema, tracks execution time, and executes tool."""
        context = context or {}
        start_time = time.perf_counter()

        try:
            # Validate against input schema
            validated_params = self.definition.input_schema(**params)
        except Exception as val_err:
            duration = (time.perf_counter() - start_time) * 1000
            return ToolResult(
                tool_name=self.definition.name,
                status=ToolStatus.FAILED,
                error=f"Input validation error: {val_err}",
                execution_time_ms=duration
            )

        try:
            result = self._run(validated_params, context)
            result.execution_time_ms = (time.perf_counter() - start_time) * 1000
            return result
        except Exception as exec_err:
            duration = (time.perf_counter() - start_time) * 1000
            return ToolResult(
                tool_name=self.definition.name,
                status=ToolStatus.FAILED,
                error=f"Execution failure: {exec_err}",
                execution_time_ms=duration
            )


class ToolRegistry:
    """Central registry of all permitted tools available to ZEYN_AI."""

    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool):
        self._tools[tool.definition.name] = tool

    def get(self, tool_name: str) -> Optional[BaseTool]:
        return self._tools.get(tool_name)

    def list_definitions(self) -> List[ToolDefinition]:
        return [tool.definition for tool in self._tools.values()]

    def contains(self, tool_name: str) -> bool:
        return tool_name in self._tools
