"""
ZEYN_AI Core Entity Engine — Resolver
Resolves natural language person references (names, aliases, roles) into verified entities.
Never guesses external identities or email addresses.
Ambiguous matches produce AMBIGUOUS + clarification question.
Unknown individuals produce UNRESOLVED + request for email.
"""

import re
from typing import Dict, List, Optional, Tuple

from src.zeyn.core.entities.models import (
    EntityAuthorizationStatus,
    EntityResolutionStatus,
    ResolvedEntity,
)


class EntityResolver:
    """
    Authoritative cross-workflow entity & contact resolver.
    Used by Gmail, Calendar, and all upcoming verticals.
    """

    DEFAULT_USER_EMAIL = "manju.papasani@gmail.com"
    DEFAULT_USER_NAME = "Manju Papasani"

    # Authorized Contact Registry
    _CONTACTS: List[Dict[str, str]] = [
        {"name": "Rahul", "email": "2024cse.r270@svce.edu.in", "role": "Student / Collaborator", "alias": "rahul"},
        {"name": "Rahul", "email": "2024cse.r270@svce.edu.in", "role": "Student / Collaborator", "alias": "2024"},
        {"name": "Rahul Sharma", "email": "2024cse.r270@svce.edu.in", "role": "Student / Collaborator", "alias": "rahul sharma"},
        {"name": "Priya", "email": "priya.sharma@svce.edu.in", "role": "Team Lead / Collaborator", "alias": "priya"},
        {"name": "Priya Sharma", "email": "priya.sharma@svce.edu.in", "role": "Team Lead / Collaborator", "alias": "priya sharma"},
        {"name": "Arjun", "email": "arjun.patel@svce.edu.in", "role": "Software Engineer / Collaborator", "alias": "arjun"},
        {"name": "Arjun Patel", "email": "arjun.patel@svce.edu.in", "role": "Software Engineer / Collaborator", "alias": "arjun patel"},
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
    def resolve_person(cls, query: str) -> Tuple[ResolvedEntity, Optional[str]]:
        """
        Resolves query to a single ResolvedEntity.
        Returns: (ResolvedEntity, clarification_question_if_any)
        """
        raw_q = query.strip()
        clean_q = raw_q.lower()

        # 1. Empty query
        if not clean_q:
            clarification = "Who would you like to include? Please provide a name or email address."
            return ResolvedEntity(
                display_name="",
                email="",
                resolution_status=EntityResolutionStatus.UNRESOLVED,
                resolution_source="EXPLICIT_INPUT",
                authorization_status=EntityAuthorizationStatus.BLOCKED,
                clarification_question=clarification,
            ), clarification

        # 2. Raw Email Address (e.g. alex@example.com or "Rahul <2024cse.r270@svce.edu.in>")
        email_match = re.search(r"[\w\.-]+@[\w\.-]+\.\w+", raw_q)
        if email_match:
            email_addr = email_match.group(0)
            name_part = raw_q.replace(email_addr, "").strip("<>\"' \t")
            display_name = name_part if name_part else email_addr.split("@")[0].capitalize()
            return ResolvedEntity(
                display_name=display_name,
                email=email_addr,
                resolution_status=EntityResolutionStatus.RESOLVED,
                resolution_source="EXPLICIT_INPUT",
                authorization_status=EntityAuthorizationStatus.AUTHORIZED,
            ), None

        # 3. Match against Contact Directory
        matches: List[Dict[str, str]] = []
        for contact in cls._CONTACTS:
            c_name = contact["name"].lower()
            c_alias = contact.get("alias", "").lower()
            c_email = contact["email"].lower()

            if clean_q == c_name or clean_q == c_alias or clean_q == c_email:
                if contact not in matches:
                    matches.append(contact)
            elif (
                (len(clean_q) >= 3 and clean_q in c_name)
                or (len(clean_q) >= 3 and clean_q in c_alias)
                or (clean_q in [p.lower() for p in contact["name"].split()])
            ):
                if contact not in matches:
                    matches.append(contact)

        # Exact match deduplication by email
        unique_matches: List[Dict[str, str]] = []
        seen_emails = set()
        for m in matches:
            if m["email"] not in seen_emails:
                seen_emails.add(m["email"])
                unique_matches.append(m)

        # 4. Ambiguous Match (e.g. multiple Sams: Sam Kumar vs Sam Reddy)
        if len(unique_matches) > 1:
            names_str = ", ".join([f"{m['name']} ({m['email']})" for m in unique_matches])
            clarification = (
                f"Multiple contacts found for '{query}'. "
                f"Did you mean {', or '.join([m['name'] for m in unique_matches])}? "
                f"Please specify the exact email address."
            )
            return ResolvedEntity(
                display_name=query,
                email="",
                resolution_status=EntityResolutionStatus.AMBIGUOUS,
                resolution_source="DIRECTORY_AMBIGUITY",
                authorization_status=EntityAuthorizationStatus.PENDING_REVIEW,
                candidate_matches=unique_matches,
                clarification_question=clarification,
            ), clarification

        # 5. Exactly One Match Found
        if len(unique_matches) == 1:
            m = unique_matches[0]
            return ResolvedEntity(
                display_name=m["name"],
                email=m["email"],
                role=m.get("role"),
                resolution_status=EntityResolutionStatus.RESOLVED,
                resolution_source="VERIFIED_DIRECTORY",
                authorization_status=EntityAuthorizationStatus.AUTHORIZED,
            ), None

        # 6. Unresolved / Unknown Person (e.g. "Vikram", "unknown guy")
        clarification = f"Could not find contact details for '{query}'. Please provide their email address."
        return ResolvedEntity(
            display_name=query,
            email="",
            resolution_status=EntityResolutionStatus.UNRESOLVED,
            resolution_source="UNKNOWN_ENTITY",
            authorization_status=EntityAuthorizationStatus.BLOCKED,
            clarification_question=clarification,
        ), clarification

    @classmethod
    def resolve_attendees(cls, queries: List[str]) -> Tuple[List[ResolvedEntity], List[str]]:
        """
        Resolves a list of person queries to a list of ResolvedEntities.
        Returns: (resolved_entities, list_of_clarifications)
        """
        entities: List[ResolvedEntity] = []
        clarifications: List[str] = []
        unresolved_items: List[Tuple[int, str]] = []

        for idx, q in enumerate(queries):
            if not q.strip():
                continue
            entity, clar = cls.resolve_person(q)
            entities.append(entity)
            if clar:
                clarifications.append(clar)
                unresolved_items.append((len(entities) - 1, q.strip()))

        # If there is exactly one unresolved name and an explicit email was also supplied,
        # bind the supplied email to the named attendee (e.g. "Manjunath" with "2024cse.r270@svce.edu.in")
        explicit_emails = [e for e in entities if e.resolution_source == "EXPLICIT_INPUT" and e.email and "@" in e.email]
        if len(unresolved_items) == 1 and len(explicit_emails) == 1:
            u_idx, u_name = unresolved_items[0]
            bound_email = explicit_emails[0].email
            bound_entity = ResolvedEntity(
                display_name=u_name,
                email=bound_email,
                resolution_status=EntityResolutionStatus.RESOLVED,
                resolution_source="USER_EXPLICIT",
                authorization_status=EntityAuthorizationStatus.AUTHORIZED,
            )
            # Filter out the standalone bare email entity and replace the unresolved entity with the bound entity
            final_entities = [bound_entity if i == u_idx else e for i, e in enumerate(entities) if e != explicit_emails[0] or i == u_idx]
            return final_entities, []

        return entities, clarifications
