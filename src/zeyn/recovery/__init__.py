"""
ZEYN_AI Recovery Package
Implements bounded diagnosis and recovery management capped at <= 3 attempts.
"""

from src.zeyn.recovery.manager import RecoveryManager, DiagnosisResult

__all__ = ["RecoveryManager", "DiagnosisResult"]
