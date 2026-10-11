"""
ZEYN_AI Gmail Intelligence Blueprint v1.1 — Attachment Resolver
Resolves referenced attachment files from the local workspace.
Core Invariant: Never guess or attach the wrong file.
Multiple matching files must prompt the user for clarification.
"""

import mimetypes
import os
from pathlib import Path
import re
from typing import List, Optional, Tuple

from src.zeyn.workflows.gmail.schema import ResolutionStatus, ResolvedAttachment


class AttachmentResolver:
    """
    Scans allowable local paths to locate and validate referenced attachments.
    """

    ALLOWED_SEARCH_ROOTS = [
        Path(r"c:\dev\ZEYN_AI"),
        Path(r"c:\dev\ZEYN_AI\scratch"),
        Path(r"c:\Users\manju\OneDrive\Desktop\PERSONAL\ZEYN_AI"),
        Path(r"c:\Users\manju\OneDrive\Desktop\PERSONAL\ZEYN_AI\scratch"),
    ]

    @classmethod
    def resolve_attachment(cls, query: str, search_roots: Optional[List[Path]] = None) -> Tuple[ResolvedAttachment, Optional[str]]:
        """
        Resolves a file query (e.g. 'the PDF', 'project_report.pdf', 'notes.txt').
        Returns: (ResolvedAttachment, clarification_question_if_any)
        """
        clean_q = query.strip()
        lower_q = clean_q.lower()

        # Check if direct absolute path
        direct_p = Path(clean_q)
        if direct_p.is_absolute() and direct_p.exists() and direct_p.is_file():
            mime, _ = mimetypes.guess_type(str(direct_p))
            return ResolvedAttachment(
                original_query=clean_q,
                filename=direct_p.name,
                file_path=str(direct_p),
                resolution_status=ResolutionStatus.RESOLVED,
                mime_type=mime or "application/octet-stream"
            ), None

        # Search candidates in allowed search roots
        candidates: List[Path] = []
        is_generic_ext = lower_q in ["the pdf", "pdf", "the doc", "doc", "the file", "presentation", "report"]
        
        target_ext = None
        if "pdf" in lower_q:
            target_ext = ".pdf"
        elif "doc" in lower_q or "docx" in lower_q:
            target_ext = ".docx"
        elif "txt" in lower_q:
            target_ext = ".txt"

        roots = search_roots if search_roots is not None else cls.ALLOWED_SEARCH_ROOTS
        query_keywords = [w for w in re.findall(r"\w+", lower_q) if w not in {"the", "a", "an", "latest", "file", "document", "copy"}]

        for root in roots:
            if not root.exists():
                continue
            try:
                for item in root.glob("*"):
                    if item.is_file():
                        if any(c.name.lower() == item.name.lower() for c in candidates):
                            continue
                        if is_generic_ext and target_ext:
                            if item.suffix.lower() == target_ext:
                                candidates.append(item)
                        elif any(v in item.name.lower() for v in [clean_q.lower(), clean_q.lower().replace(" ", "_"), clean_q.lower().replace(" ", "-")]):
                            candidates.append(item)
                        elif query_keywords and all(kw in item.name.lower() for kw in query_keywords):
                            candidates.append(item)
            except Exception:
                pass

        # If user explicitly requested the "latest" report/file, sort candidates by modification time
        if "latest" in lower_q and len(candidates) > 1:
            try:
                candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
                candidates = [candidates[0]]
            except Exception:
                pass

        if len(candidates) > 1:
            clean_norm = clean_q.lower().replace(" ", "_")
            if "." in clean_q:
                exact_filename_matches = [
                    c for c in candidates
                    if c.name.lower() == clean_q.lower() or c.name.lower() == clean_norm
                ]
                if len(exact_filename_matches) == 1:
                    candidates = exact_filename_matches

        if len(candidates) == 1:
            chosen = candidates[0]

            mime, _ = mimetypes.guess_type(str(chosen))
            return ResolvedAttachment(
                original_query=clean_q,
                filename=chosen.name,
                file_path=str(chosen),
                resolution_status=ResolutionStatus.RESOLVED,
                mime_type=mime or "application/octet-stream"
            ), None

        elif len(candidates) > 1:
            cand_names = [c.name for c in candidates[:4]]
            q_text = f"Multiple files match '{clean_q}'. Did you mean: {', '.join(cand_names)}?"
            return ResolvedAttachment(
                original_query=clean_q,
                filename=clean_q,
                file_path=None,
                resolution_status=ResolutionStatus.AMBIGUOUS,
                candidate_files=[str(c) for c in candidates[:4]]
            ), q_text

        # 0 candidates
        q_text = f"Could not find attachment '{clean_q}' in workspace. Please provide the exact file path."
        return ResolvedAttachment(
            original_query=clean_q,
            filename=clean_q,
            file_path=None,
            resolution_status=ResolutionStatus.UNRESOLVED
        ), q_text
