"""
ZEYN_AI Gmail Intelligence Blueprint v1.1 — Deterministic Validator
Validates CanonicalEmailContract objects deterministically against structural,
semantic, authorization, and security constraints.
Exports both EmailValidator and DeterministicValidator for specification adherence.
"""

from src.zeyn.workflows.gmail.email_validator import EmailValidator

# Specification Section 1 alias
DeterministicValidator = EmailValidator

__all__ = ["EmailValidator", "DeterministicValidator"]
