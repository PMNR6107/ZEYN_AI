"""
ZEYN_AI V1.0 Contact Directory & User Identity Management
Resolves natural language name references to verified email addresses.
"""

from typing import Dict, Optional
from pydantic import BaseModel


class Contact(BaseModel):
    name: str
    email: str
    organization: Optional[str] = None
    role: Optional[str] = None
    notes: Optional[str] = None


class ContactDirectory:
    """Enterprise and personal address book resolver."""

    DEFAULT_SENDER_EMAIL = "manju.papasani@gmail.com"
    DEFAULT_SENDER_NAME = "Manju Papasani"

    _DIRECTORY: Dict[str, Contact] = {
        "rahul": Contact(
            name="Rahul",
            email="2024cse.r270@svce.edu.in",
            organization="SVCE",
            role="Student / Collaborator",
            notes="Primary test recipient for meeting updates"
        ),
        "rahul sharma": Contact(
            name="Rahul Sharma",
            email="2024cse.r270@svce.edu.in",
            organization="SVCE",
            role="Student / Collaborator"
        ),
        "manju": Contact(
            name="Manju Papasani",
            email="manju.papasani@gmail.com",
            organization="Personal",
            role="Owner / Sender"
        ),
        "lokesh": Contact(
            name="Lokesh Mamidi",
            email="lokeshmamidi2512@gmail.com",
            organization="Company HR",
            role="HR Manager",
            notes="HR Manager for leave and policy requests"
        ),
        "lokesh mamidi": Contact(
            name="Lokesh Mamidi",
            email="lokeshmamidi2512@gmail.com",
            organization="Company HR",
            role="HR Manager"
        ),
        "2024": Contact(
            name="Rahul",
            email="2024cse.r270@svce.edu.in",
            organization="SVCE",
            role="Student / Collaborator",
            notes="Primary test recipient"
        ),
    }

    @classmethod
    def resolve_contact(cls, query: str) -> Optional[Contact]:
        """Resolves a name or email string to a Contact record."""
        clean_q = query.strip().lower()
        if clean_q in cls._DIRECTORY:
            return cls._DIRECTORY[clean_q]
        # Match by email (exact RFC address)
        if "@" in clean_q:
            for c in cls._DIRECTORY.values():
                if c.email.lower() == clean_q:
                    return c
            return None

        # Match by exact name or word-boundary name
        import re
        for key, c in cls._DIRECTORY.items():
            if key == clean_q or re.search(rf"\b{re.escape(key)}\b", clean_q):
                return c
        return None

    @classmethod
    def register_contact(cls, name: str, email: str, organization: Optional[str] = None, role: Optional[str] = None) -> Contact:
        contact = Contact(name=name, email=email, organization=organization, role=role)
        cls._DIRECTORY[name.strip().lower()] = contact
        return contact
