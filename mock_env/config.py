"""
Fault Injection Configuration for the ZEYN_AI Mock Environment.
Controls deterministic failure modes.
"""

from enum import Enum


class FaultMode(str, Enum):
    NORMAL = "NORMAL"
    TIMEOUT = "TIMEOUT"
    HTTP_500 = "HTTP_500"
    SILENT_FAILURE = "SILENT_FAILURE"  # UI says success, backend drops write
    LAYOUT_SHIFT = "LAYOUT_SHIFT"      # Element locators mutate
    VALIDATION_ERROR = "VALIDATION_ERROR"  # Form rejected on validation
