"""
ZEYN_AI Gmail Intelligence Blueprint v1.1 — Recipient Resolver
Resolves natural language recipient references (names, aliases, roles) to exact verified emails.
Core Invariant: For external actions, guessing a recipient is strictly unacceptable.
Ambiguous matches must produce AMBIGUOUS / WAITING_FOR_USER rather than an unverified guess.
"""

import re
from typing import Dict, List, Optional, Tuple
from src.zeyn.workflows.gmail.schema import (
    AuthorizationStatus,
    ResolutionStatus,
    ResolvedRecipient,
)


class RecipientResolver:
    """
    Authoritative contact & alias resolver.
    Supports user contacts, role aliases, and exact RFC-5322 email addresses.
    """

    DEFAULT_SENDER_EMAIL = "manju.papasani@gmail.com"
    DEFAULT_SENDER_NAME = "Manju Papasani"

    # Authorized Contact Registry
    _CONTACTS: List[Dict[str, str]] = [
        {"name": "Rahul", "email": "2024cse.r270@svce.edu.in", "role": "Student / Collaborator", "alias": "rahul"},
        {"name": "Rahul", "email": "2024cse.r270@svce.edu.in", "role": "Student / Collaborator", "alias": "2024"},
        {"name": "Rahul Sharma", "email": "2024cse.r270@svce.edu.in", "role": "Student / Collaborator", "alias": "rahul sharma"},
        {"name": "Lokesh Mamidi", "email": "lokeshmamidi2512@gmail.com", "role": "HR Manager", "alias": "hr"},
        {"name": "Prof. K. Swaminathan", "email": "k.swaminathan@svce.edu.in", "role": "Professor", "alias": "my professor"},
        {"name": "Dr. Ramesh Babu", "email": "ramesh.babu@svce.edu.in", "role": "Project Guide", "alias": "my project guide"},
        {"name": "SVCE Placement Cell", "email": "placements@svce.edu.in", "role": "Placement Team", "alias": "the placement team"},
        {"name": "Dad", "email": "dad.papasani@gmail.com", "role": "Family", "alias": "dad"},
        {"name": "Sam Kumar", "email": "sam.kumar@gmail.com", "role": "Engineer", "alias": "sam"},
        {"name": "Sam Reddy", "email": "sam.reddy@gmail.com", "role": "Product Manager", "alias": "sam"},
        {"name": "Bhanu Prakash", "email": "bhanuprakashc13@gmail.com", "role": "Student / Colleague", "alias": "bhanu"},
    ]


    ALLOWED_DOMAINS = ["svce.edu.in", "gmail.com", "enterprise.corp", "company.com"]

    @classmethod
    def resolve(cls, query: str) -> Tuple[ResolvedRecipient, Optional[str]]:
        """
        Resolves query to a ResolvedRecipient entity.
        Returns: (ResolvedRecipient, clarification_question_if_any)
        """
        raw_q = query.strip()
        clean_q = raw_q.lower()

        # Check empty recipient
        if not clean_q:
            return ResolvedRecipient(
                display_name="",
                email="",
                resolution_status=ResolutionStatus.UNRESOLVED,
                resolution_source="EXPLICIT_INPUT",
                authorization_status=AuthorizationStatus.BLOCKED
            ), "Who should I send it to?"

        # 1. Email Format Handling (Supports any valid RFC-5322 external or gmail address)
        if "@" in raw_q:
            email_match = re.search(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$", raw_q)
            if email_match:
                email_addr = email_match.group(0).lower()
                # Check if name is known in directory
                known = [c for c in cls._CONTACTS if c["email"].lower() == email_addr]
                clean_user = re.sub(r"[\d_.]+", " ", email_addr.split("@")[0]).strip().title() or email_addr.split("@")[0].capitalize()
                name = known[0]["name"] if known else clean_user

                return ResolvedRecipient(
                    display_name=name,
                    email=email_addr,
                    resolution_status=ResolutionStatus.RESOLVED,
                    resolution_source="USER_CONTACTS" if known else "EXPLICIT_INPUT",
                    authorization_status=AuthorizationStatus.AUTHORIZED,
                    mailbox_verification_status="UNVERIFIED"
                ), None
            else:
                # Malformed email syntax (e.g. rahul@gmail without TLD)
                return ResolvedRecipient(
                    display_name=raw_q,
                    email=raw_q,
                    resolution_status=ResolutionStatus.INVALID,
                    resolution_source="EXPLICIT_INPUT",
                    authorization_status=AuthorizationStatus.BLOCKED,
                    mailbox_verification_status="INVALID"
                ), f"Recipient address '{raw_q}' is not a valid RFC-5322 email address."

        # 2. Match against Contact Directory
        # Search for exact alias match
        alias_matches = [c for c in cls._CONTACTS if c.get("alias", "").lower() == clean_q]
        if len(alias_matches) == 1:
            m = alias_matches[0]
            return ResolvedRecipient(
                display_name=m["name"],
                email=m["email"],
                resolution_status=ResolutionStatus.RESOLVED,
                resolution_source="ALIAS_MAP",
                authorization_status=AuthorizationStatus.AUTHORIZED
            ), None
        elif len(alias_matches) > 1:
            # Ambiguous alias (e.g. multiple "Sam"s)
            candidates = [{"name": c["name"], "email": c["email"], "role": c.get("role", "")} for c in alias_matches]
            options_text = " or ".join([f"{c['name']} ({c['email']})" for c in candidates])
            q_text = f"Which {raw_q.title()} do you mean: {options_text}?"
            return ResolvedRecipient(
                display_name=raw_q.title(),
                email="",
                resolution_status=ResolutionStatus.AMBIGUOUS,
                resolution_source="ALIAS_MAP",
                authorization_status=AuthorizationStatus.PENDING_APPROVAL,
                candidate_matches=candidates
            ), q_text

        # Search by name match (exact or substring)
        name_matches = [c for c in cls._CONTACTS if clean_q == c["name"].lower()]
        if not name_matches:
            # Check prefix/word boundary
            name_matches = [c for c in cls._CONTACTS if re.search(rf"\b{re.escape(clean_q)}\b", c["name"].lower())]

        if len(name_matches) == 1:
            m = name_matches[0]
            return ResolvedRecipient(
                display_name=m["name"],
                email=m["email"],
                resolution_status=ResolutionStatus.RESOLVED,
                resolution_source="USER_CONTACTS",
                authorization_status=AuthorizationStatus.AUTHORIZED
            ), None
        elif len(name_matches) > 1:
            # Multiple matches
            candidates = [{"name": c["name"], "email": c["email"], "role": c.get("role", "")} for c in name_matches]
            options_text = " or ".join([f"{c['name']} ({c['email']})" for c in candidates])
            q_text = f"Multiple contacts match '{raw_q}'. Did you mean {options_text}?"
            return ResolvedRecipient(
                display_name=raw_q,
                email="",
                resolution_status=ResolutionStatus.AMBIGUOUS,
                resolution_source="USER_CONTACTS",
                authorization_status=AuthorizationStatus.PENDING_APPROVAL,
                candidate_matches=candidates
            ), q_text

        # Search by exact username match (e.g. 'lokeshmamidi2512', '2024cse.r270')
        email_prefix_matches = [
            c for c in cls._CONTACTS
            if clean_q == c["email"].lower().split("@")[0] or (len(clean_q) >= 6 and c["email"].lower().startswith(clean_q))
        ]
        if len(email_prefix_matches) == 1:
            m = email_prefix_matches[0]
            return ResolvedRecipient(
                display_name=m["name"],
                email=m["email"],
                resolution_status=ResolutionStatus.RESOLVED,
                resolution_source="USER_CONTACTS",
                authorization_status=AuthorizationStatus.AUTHORIZED
            ), None

        # 3. Unresolved Contact
        q_text = f"Could you please provide the email address for '{raw_q}'?"
        return ResolvedRecipient(
            display_name=raw_q,
            email="",
            resolution_status=ResolutionStatus.UNRESOLVED,
            resolution_source="USER_CONTACTS",
            authorization_status=AuthorizationStatus.BLOCKED
        ), q_text
