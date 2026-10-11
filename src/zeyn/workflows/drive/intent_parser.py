"""
ZEYN_AI — Google Drive Intent Parser (Priority #6.1)
Translates informal natural-language user requests into canonical DriveIntent structures.

Supported intent classes:
  - UPLOAD_FILE        : "upload report.pdf to Drive", "put the file in my Drive"
  - CREATE_FOLDER      : "create a folder called Q4 Reports"
  - LIST_FILES         : "list files in /reports", "show what's in my Drive"
  - DOWNLOAD_FILE      : "download the budget file from Drive"
  - MOVE_FILE          : "move report.pdf to /archive"
  - RENAME_FILE        : "rename budget.xlsx to budget_final.xlsx"
  - SHARE_FILE         : "share report.pdf with alice@corp.com as viewer"
  - DELETE_FILE        : "delete the old draft from Drive"
  - SEARCH_FILES       : "find all PDF files about Q3 in my Drive"
  - GET_FILE_METADATA  : "get info about report.pdf"

All inputs are first passed through TextNormalizer to handle typos, slang,
and informal phrasing before intent extraction.
"""

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from src.zeyn.intelligence.text_normalizer import TextNormalizer


class DriveIntentType(str, Enum):
    UPLOAD_FILE = "UPLOAD_FILE"
    CREATE_FOLDER = "CREATE_FOLDER"
    CHECK_FOLDER_EXISTS = "CHECK_FOLDER_EXISTS"
    LIST_FILES = "LIST_FILES"
    DOWNLOAD_FILE = "DOWNLOAD_FILE"
    MOVE_FILE = "MOVE_FILE"
    RENAME_FILE = "RENAME_FILE"
    COPY_FILE = "COPY_FILE"
    SHARE_FILE = "SHARE_FILE"
    DELETE_FILE = "DELETE_FILE"
    SEARCH_FILES = "SEARCH_FILES"
    GET_FILE_METADATA = "GET_FILE_METADATA"
    UNKNOWN = "UNKNOWN"


class DriveSharePermission(str, Enum):
    VIEWER = "reader"
    COMMENTER = "commenter"
    EDITOR = "writer"


@dataclass
class DriveIntent:
    """Canonical representation of a parsed Drive operation intent."""
    intent_type: DriveIntentType = DriveIntentType.UNKNOWN
    file_name: Optional[str] = None
    file_path: Optional[str] = None           # local path to upload
    target_folder: Optional[str] = None       # Drive folder name / path
    file_id: Optional[str] = None             # Drive file / folder ID
    new_name: Optional[str] = None            # rename target
    destination_folder: Optional[str] = None  # move destination
    share_email: Optional[str] = None
    share_permission: DriveSharePermission = DriveSharePermission.VIEWER
    search_query: Optional[str] = None
    exact_filename: Optional[str] = None
    is_semantic_search: bool = False
    is_contextual_reference: bool = False
    mime_type_filter: Optional[str] = None
    raw_utterance: str = ""
    normalized_utterance: str = ""
    confidence: float = 0.0
    ambiguous: bool = False
    notes: List[str] = field(default_factory=list)


class DriveIntentParser:
    """
    Parses natural-language user requests into DriveIntent structures.
    Employs regex heuristics after TextNormalizer pre-processing.
    Handles typos, shorthand, and conversational phrasing transparently.
    """

    # ------------------------------------------------------------------ helpers
    _EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
    _DRIVE_ID_RE = re.compile(r"\b([A-Za-z0-9_\-]{25,})\b")

    _CHECK_WORDS = re.compile(
        r"\b(?:is\s+(?:there\s+)?(?:a\s+|an\s+|the\s+)?(?:folder|directory|dir|file)|is\s+(?:it|the\s+folder|the\s+file)\s*available|does\s+(?:it|the\s+folder|the\s+file)\s+exist|check\s+(?:if|whether))\b",
        re.IGNORECASE,
    )


    # -- intent trigger keywords --
    _UPLOAD_WORDS = re.compile(
        r"\b(upload|attach|send|put|push|save|store|add)\b.*\b(drive|cloud|folder)\b"
        r"|\b(drive|cloud|folder)\b.*\b(upload|save|store)\b"
        r"|\bupload\b.+\bto\b",  # bare 'upload X to /path' without explicit 'drive' word
        re.IGNORECASE,
    )
    _CREATE_FOLDER_WORDS = re.compile(
        r"\b(create|make|new|add)\b.*\b(folder|directory|dir)\b"
        r"|\b(create|make)\s+([A-Za-z0-9_\-]+)\s+in\s+(?:my\s+)?drive\b",
        re.IGNORECASE,
    )
    _LIST_WORDS = re.compile(
        r"\b(list|show|display|view|get|fetch|what.{0,10}in|files?\s+in|ls)\b.*\b(drive|folder|files?|documents?)\b"
        r"|\b(drive|folder|files?|documents?)\b.*\b(list|show|view)\b",
        re.IGNORECASE,
    )
    _DOWNLOAD_WORDS = re.compile(
        r"\b(download|fetch|pull|get|export|retrieve)\b.*\b(file|document|report|from drive|from cloud)\b"
        r"|\bdownload\b",
        re.IGNORECASE,
    )
    _MOVE_WORDS = re.compile(
        r"\b(move|relocate|transfer|put)\b.+\bto\b",
        re.IGNORECASE,
    )
    _RENAME_WORDS = re.compile(
        r"\b(rename|call it|change name|re-name)\b",
        re.IGNORECASE,
    )
    _COPY_WORDS = re.compile(
        r"\b(copy|duplicate|make a copy of|clone)\b",
        re.IGNORECASE,
    )
    _SHARE_WORDS = re.compile(
        r"\b(share|give access|grant|allow|permit)\b",
        re.IGNORECASE,
    )
    _DELETE_WORDS = re.compile(
        r"\b(delete|remove|trash|destroy|erase|eliminate)\b.*\b(file|document|folder|from drive|from cloud)\b"
        r"|\bdelete\b",
        re.IGNORECASE,
    )
    _SEARCH_WORDS = re.compile(
        r"\b(search|find|look for|locate|query|where is|show me|can you find)\b",
        re.IGNORECASE,
    )
    _META_WORDS = re.compile(
        r"\b(info|information|metadata|details|properties|inspect|stat)\b"
        r"|\bget\s+(?:info|information|metadata|details|properties)\b",
        re.IGNORECASE,
    )

    # -- file name extraction (quoted or bare)
    _FILENAME_QUOTED = re.compile(r'["\'`]([^"\'`]+(?:\.[A-Za-z0-9]{1,10})?)["\'`]')
    _FILENAME_BARE = re.compile(r'\b([A-Za-z0-9_\-–—\.]+\.[A-Za-z0-9]{1,10})\b')

    # -- folder name extraction
    _FOLDER_NAMED = re.compile(
        r'(?:folder|directory|dir)\s+(?:called|named|as)?\s*["\']?([A-Za-z0-9 _\-/]+)["\']?',
        re.IGNORECASE,
    )
    _IN_FOLDER = re.compile(
        r'(?:in|to|into|from|under)\s+(?:folder\s+)?["\']?(/[A-Za-z0-9 _\-/]+|[A-Za-z0-9 _\-]+(?:/[A-Za-z0-9 _\-]+)+)["\']?',
        re.IGNORECASE,
    )

    # -- rename: "rename X to Y" or "rename X as Y"
    _RENAME_PATTERN = re.compile(
        r'rename\s+["\']?([A-Za-z0-9_\-. ]+?)["\']?\s+(?:to|as)\s+["\']?([A-Za-z0-9_\-. ]+)["\']?',
        re.IGNORECASE,
    )

    # -- copy: "copy X to Y", "make a copy of X as Y", "duplicate X"
    _COPY_WITH_TARGET = re.compile(
        r'(?:copy|make\s+a\s+copy\s+of|duplicate|clone)\s+["\']?([A-Za-z0-9_\-. ]+?)["\']?\s+(?:to|as)\s+["\']?([A-Za-z0-9_\-. ]+)["\']?',
        re.IGNORECASE,
    )
    _COPY_BARE = re.compile(
        r'(?:copy|make\s+a\s+copy\s+of|duplicate|clone)\s+["\']?([A-Za-z0-9_\-. ]+)["\']?(?:\s+(?:in|to|on)\s+(?:my\s+)?drive)?$',
        re.IGNORECASE,
    )

    # -- contextual deictic references
    _CONTEXTUAL_REF = re.compile(
        r'\b(?:this\s+(?:file|report|document|sheet)|that\s+(?:file|report|document|sheet)|the\s+file\s+you\s+just\s+found|that\s+one|this\s+one|it)\b',
        re.IGNORECASE,
    )

    # -- move: "move X to Y"
    _MOVE_PATTERN = re.compile(
        r'move\s+["\']?([A-Za-z0-9_\-. ]+?)["\']?\s+to\s+["\']?([A-Za-z0-9_\-/. ]+)["\']?',
        re.IGNORECASE,
    )

    # -- share permissions
    _PERM_MAP = {
        "view": DriveSharePermission.VIEWER,
        "viewer": DriveSharePermission.VIEWER,
        "read": DriveSharePermission.VIEWER,
        "read only": DriveSharePermission.VIEWER,
        "comment": DriveSharePermission.COMMENTER,
        "commenter": DriveSharePermission.COMMENTER,
        "edit": DriveSharePermission.EDITOR,
        "editor": DriveSharePermission.EDITOR,
        "write": DriveSharePermission.EDITOR,
        "writer": DriveSharePermission.EDITOR,
        "full": DriveSharePermission.EDITOR,
    }

    @classmethod
    def parse(cls, raw_utterance: str) -> DriveIntent:
        """
        Entry point: normalize → classify intent → extract parameters.
        Returns a DriveIntent with confidence score.
        """
        normalized = TextNormalizer.normalize(raw_utterance)

        intent = DriveIntent(
            raw_utterance=raw_utterance,
            normalized_utterance=normalized,
        )

        # ---- 0. Inquiry / Search / Check words (Must precede creation mutations!) ----
        if cls._CHECK_WORDS.search(normalized) or re.search(r"\bis\s+(?:the\s+)?(?:folder|file)\b", normalized, re.IGNORECASE):
            if "folder" in normalized or "dir" in normalized:
                intent.intent_type = DriveIntentType.CHECK_FOLDER_EXISTS
                cls._extract_folder_name(normalized, intent)
                intent.confidence = cls._score_confidence(intent)
                return intent
            else:
                intent.intent_type = DriveIntentType.SEARCH_FILES
                cls._extract_search_query(normalized, intent)
                intent.confidence = cls._score_confidence(intent)
                return intent

        # ---- intent classification (ordered by specificity) ----
        if cls._RENAME_WORDS.search(normalized):
            intent.intent_type = DriveIntentType.RENAME_FILE
            cls._extract_rename(normalized, intent)

        elif cls._COPY_WORDS.search(normalized):
            intent.intent_type = DriveIntentType.COPY_FILE
            cls._extract_copy(normalized, intent)

        elif cls._CREATE_FOLDER_WORDS.search(normalized):
            intent.intent_type = DriveIntentType.CREATE_FOLDER
            cls._extract_folder_name(normalized, intent)

        elif cls._SHARE_WORDS.search(normalized):
            intent.intent_type = DriveIntentType.SHARE_FILE
            cls._extract_share(normalized, intent)

        elif cls._DELETE_WORDS.search(normalized):
            intent.intent_type = DriveIntentType.DELETE_FILE
            cls._extract_delete(normalized, intent)

        elif cls._MOVE_WORDS.search(normalized):
            intent.intent_type = DriveIntentType.MOVE_FILE
            cls._extract_move(normalized, intent)

        elif cls._UPLOAD_WORDS.search(normalized):
            intent.intent_type = DriveIntentType.UPLOAD_FILE
            cls._extract_file_name(normalized, intent)
            cls._extract_target_folder(normalized, intent)

        elif cls._SEARCH_WORDS.search(normalized):
            # Check SEARCH before DOWNLOAD/META so 'find ... in my Drive' routes correctly
            intent.intent_type = DriveIntentType.SEARCH_FILES
            cls._extract_search_query(normalized, intent)

        elif cls._META_WORDS.search(normalized):
            # Check META before bare DOWNLOAD so 'get info about X' routes correctly
            intent.intent_type = DriveIntentType.GET_FILE_METADATA
            cls._extract_file_name(normalized, intent)

        elif cls._DOWNLOAD_WORDS.search(normalized):
            intent.intent_type = DriveIntentType.DOWNLOAD_FILE
            cls._extract_file_name(normalized, intent)

        elif cls._LIST_WORDS.search(normalized):
            intent.intent_type = DriveIntentType.LIST_FILES
            cls._extract_target_folder(normalized, intent)

        else:
            intent.intent_type = DriveIntentType.UNKNOWN
            intent.ambiguous = True
            intent.confidence = 0.0
            return intent

        # ---- detect contextual / deictic reference ----
        if intent.file_name and cls._CONTEXTUAL_REF.search(intent.file_name):
            intent.is_contextual_reference = True
        elif cls._CONTEXTUAL_REF.search(normalized):
            intent.is_contextual_reference = True

        # ---- score confidence ----
        intent.confidence = cls._score_confidence(intent)
        return intent

    # ---------------------------------------------------------------- extractors

    @classmethod
    def _extract_file_name(cls, text: str, intent: DriveIntent) -> None:
        m = cls._FILENAME_QUOTED.search(text)
        if m:
            intent.file_name = m.group(1).strip()
            intent.exact_filename = m.group(1).strip()
            return
        m = cls._FILENAME_BARE.search(text)
        if m:
            intent.file_name = m.group(1).strip()
            intent.exact_filename = m.group(1).strip()

    @classmethod
    def _extract_target_folder(cls, text: str, intent: DriveIntent) -> None:
        m = cls._IN_FOLDER.search(text)
        if m:
            intent.target_folder = m.group(1).strip().rstrip("/")
            return
        m = cls._FOLDER_NAMED.search(text)
        if m:
            intent.target_folder = m.group(1).strip()

    @classmethod
    def _extract_folder_name(cls, text: str, intent: DriveIntent) -> None:
        stopwords = {
            "in", "to", "from", "on", "my", "the", "a", "an", "drive", "cloud",
            "name", "named", "called", "folder", "directory", "dir", "is", "it",
            "available", "exists", "create", "make", "new", "add", "delete", "remove",
            "trash", "erase", "destroy", "eliminate"
        }

        clean_text = text.rstrip(".!? \t\n")

        # 1. "named X" or "called X" or "as X"
        m = re.search(r'(?:called|named|as)\s+["\']?([A-Za-z0-9 _\-\u2013\u2014—–]+?)["\']?(?:\s+(?:in|on|to|from)\s+(?:my\s+)?drive|\s+(?:is\s+it|is\s+available|available|exists?|and\s+upload.*)|$)', clean_text, re.IGNORECASE)
        if m:
            clean = m.group(1).strip()
            clean = re.sub(r"\s+(?:in|from|on|to)\s+(?:my\s+)?drive$", "", clean, flags=re.IGNORECASE).strip()
            if clean.lower() not in stopwords:
                intent.target_folder = clean
                return

        # 2. "folder name X" (e.g. "folder name pmnr is it available")
        m_name = re.search(r'folder\s+name\s+["\']?([A-Za-z0-9 _\-\u2013\u2014—–]+?)["\']?(?:\s+is\s+it|\s+is\s+available|\s+in\s+drive|\s+exists?|\s*$)', clean_text, re.IGNORECASE)
        if m_name:
            clean = m_name.group(1).strip()
            if clean.lower() not in stopwords:
                intent.target_folder = clean
                return

        # 3. "folder in Drive named X"
        m_in_named = re.search(r'folder\s+in\s+(?:my\s+)?drive\s+(?:named|called)\s+["\']?([A-Za-z0-9 _\-\u2013\u2014—–]+?)["\']?(?:\s*$)', clean_text, re.IGNORECASE)
        if m_in_named:
            clean = m_in_named.group(1).strip()
            if clean.lower() not in stopwords:
                intent.target_folder = clean
                return

        # 4. "folder <name> in Drive" (e.g. "folder pmnr3 in Drive")
        m_fold_in = re.search(r'folder\s+["\']?([A-Za-z0-9 _\-\u2013\u2014—–]+?)["\']?\s+in\s+(?:my\s+)?drive', clean_text, re.IGNORECASE)
        if m_fold_in:
            clean = m_fold_in.group(1).strip()
            if clean.lower() not in stopwords:
                intent.target_folder = clean
                return

        # 4b. "create/make X in (my) Drive"
        m_create_in = re.search(r'\b(?:create|make)\s+["\']?([A-Za-z0-9 _\-\u2013\u2014—–]+?)["\']?\s+in\s+(?:my\s+)?drive', clean_text, re.IGNORECASE)
        if m_create_in:
            clean = m_create_in.group(1).strip()
            if clean.lower() not in stopwords:
                intent.target_folder = clean
                return

        # 5. Direct token search excluding stopwords
        tokens = text.split()
        cand_tokens = []
        for t in tokens:
            t_clean = re.sub(r"[^\w\-]", "", t)
            if t_clean.lower() not in stopwords:
                cand_tokens.append(t_clean)
        if cand_tokens:
            intent.target_folder = cand_tokens[-1]
            return

        # fallback: check after "folder" excluding stopwords
        m_fb = re.search(r'folder\s+["\']?([A-Za-z0-9 _\-]+)["\']?', text, re.IGNORECASE)
        if m_fb:
            cand = m_fb.group(1).strip()
            cand = re.sub(r"\s+(?:in|on|to|from)\s+(?:my\s+)?drive\b.*$", "", cand, flags=re.IGNORECASE).strip()
            cand = re.sub(r"^(?:in|on|to|from)\s+(?:my\s+)?drive\b.*$", "", cand, flags=re.IGNORECASE).strip()
            sub_tokens = [re.sub(r"[^\w\-]", "", w).lower() for w in cand.split()]
            meaningful = [w for w in sub_tokens if w and w not in stopwords]
            if meaningful:
                intent.target_folder = " ".join(meaningful)

    @classmethod
    def _extract_delete(cls, text: str, intent: DriveIntent) -> None:
        clean_text = text.rstrip(".!? \t\n")
        is_folder = bool(re.search(r"\b(?:folder|directory|dir)\b", clean_text, re.IGNORECASE))
        if is_folder:
            cls._extract_folder_name(clean_text, intent)
            if intent.target_folder:
                intent.file_name = intent.target_folder
                return

        cls._extract_file_name(clean_text, intent)
        if intent.file_name:
            return

        m_del = re.search(
            r'\b(?:delete|remove|trash|destroy|erase)\s+(?:the\s+)?(?:file|document|folder|directory|dir)?\s*["\']?([A-Za-z0-9_\-–—\.\s]+?)["\']?(?:\s+(?:from|in|on)\s+(?:my\s+)?drive|$)',
            clean_text,
            re.IGNORECASE,
        )
        if m_del:
            cand = m_del.group(1).strip()
            cand = re.sub(r"\s+(?:in|on|to|from)\s+(?:my\s+)?drive\b.*$", "", cand, flags=re.IGNORECASE).strip()
            cand = re.sub(r"^(?:in|on|to|from)\s+(?:my\s+)?drive\b.*$", "", cand, flags=re.IGNORECASE).strip()
            stopwords = {"file", "document", "folder", "directory", "dir", "in", "from", "on", "my", "drive", "the", "a", "an", "delete", "remove", "trash", "erase"}
            sub_tokens = [re.sub(r"[^\w\-]", "", w).lower() for w in cand.split()]
            meaningful = [w for w in sub_tokens if w and w not in stopwords]
            if meaningful:
                name = " ".join(meaningful)
                intent.file_name = name
                if is_folder:
                    intent.target_folder = name
                return

        intent.ambiguous = True
        intent.notes.append("No specific file or folder specified to delete.")

    @classmethod
    def _extract_rename(cls, text: str, intent: DriveIntent) -> None:
        clean_text = text.rstrip(".!? \t\n")
        m = cls._RENAME_PATTERN.search(clean_text)
        if m:
            raw_src = m.group(1).strip()
            # Clean "the Drive folder", "the folder", "the file" prefixes
            clean_src = re.sub(r"^(?:the\s+)?(?:drive\s+)?(?:folder|directory|file)\s+", "", raw_src, flags=re.IGNORECASE).strip()
            intent.file_name = clean_src
            intent.target_folder = clean_src
            intent.new_name = m.group(2).strip()
        else:
            cls._extract_file_name(text, intent)

    @classmethod
    def _extract_copy(cls, text: str, intent: DriveIntent) -> None:
        clean_text = text.rstrip(".!? \t\n")
        m = cls._COPY_WITH_TARGET.search(clean_text)
        if m:
            raw_src = m.group(1).strip()
            clean_src = re.sub(r"^(?:the\s+)?(?:drive\s+)?(?:folder|directory|file)\s+", "", raw_src, flags=re.IGNORECASE).strip()
            intent.file_name = clean_src
            if m.group(2):
                intent.new_name = m.group(2).strip()
            return
        m_bare = cls._COPY_BARE.search(clean_text)
        if m_bare:
            raw_src = m_bare.group(1).strip()
            clean_src = re.sub(r"^(?:the\s+)?(?:drive\s+)?(?:folder|directory|file)\s+", "", raw_src, flags=re.IGNORECASE).strip()
            intent.file_name = clean_src
            return
        cls._extract_file_name(clean_text, intent)

    @classmethod
    def _extract_move(cls, text: str, intent: DriveIntent) -> None:
        m = cls._MOVE_PATTERN.search(text)
        if m:
            intent.file_name = m.group(1).strip()
            intent.destination_folder = m.group(2).strip()
        else:
            cls._extract_file_name(text, intent)
            cls._extract_target_folder(text, intent)
            intent.destination_folder = intent.target_folder

    @classmethod
    def _extract_share(cls, text: str, intent: DriveIntent) -> None:
        cls._extract_file_name(text, intent)
        em = cls._EMAIL_RE.search(text)
        if em:
            intent.share_email = em.group(0)
        # detect permission level
        for kw, perm in cls._PERM_MAP.items():
            if re.search(r'\b' + re.escape(kw) + r'\b', text, re.IGNORECASE):
                intent.share_permission = perm
                break

    @classmethod
    def _extract_search_query(cls, text: str, intent: DriveIntent) -> None:
        clean_text = text.rstrip(".!? \t\n")

        # 0. Check for generic placeholder phrasing like "a named file" or "named file" without an actual name
        if re.search(r'\b(?:a\s+named\s+file|named\s+file)\b', clean_text, re.IGNORECASE) and not cls._FILENAME_BARE.search(clean_text) and not cls._FILENAME_QUOTED.search(clean_text):
            intent.search_query = None
            intent.exact_filename = None
            intent.file_name = None
            intent.ambiguous = True
            intent.is_semantic_search = False
            intent.notes.append("No specific filename specified (prompt references 'a named file').")
            return

        # 1. Exact Filename Match via Quotes (e.g. "GATE2027-IB.pdf", 'report.pdf', `architecture-final-v2.pdf`, "Project Architecture")
        m_quoted = cls._FILENAME_QUOTED.search(clean_text)
        if m_quoted:
            fn = m_quoted.group(1).strip()
            intent.exact_filename = fn
            intent.file_name = fn
            intent.search_query = fn
            intent.is_semantic_search = False

            ext = fn.split(".")[-1].lower() if "." in fn else ""
            if ext == "pdf":
                intent.mime_type_filter = "application/pdf"
            elif ext in ("xlsx", "xls"):
                intent.mime_type_filter = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            elif ext in ("docx", "doc"):
                intent.mime_type_filter = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            return

        # 2. Explicit Naming Directive (e.g. 'find the file named architecture-final-v2.pdf', 'file called Project Roadmap')
        m_named = re.search(
            r'(?:file|document|report|sheet)\s+(?:named|called)\s+["\'`]?([A-Za-z0-9_\-–—\.\s]+?)["\'`]?(?:\s+(?:in|on|from)\s+(?:my\s+)?drive|\s+when|\s+and|\s*$)',
            clean_text,
            re.IGNORECASE,
        )
        if m_named:
            cand = m_named.group(1).strip()
            if cand.lower() not in ("a", "the", "an", "file", "named file") and not cand.lower().startswith("and email"):
                intent.exact_filename = cand
                intent.file_name = cand
                intent.search_query = cand
                intent.is_semantic_search = False

                ext = cand.split(".")[-1].lower() if "." in cand else ""
                if ext == "pdf":
                    intent.mime_type_filter = "application/pdf"
                elif ext in ("xlsx", "xls"):
                    intent.mime_type_filter = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                elif ext in ("docx", "doc"):
                    intent.mime_type_filter = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                return

        # 3. Bare Filename with Extension (e.g. 'GATE2027-IB.pdf', 'report.pdf', 'budget.xlsx')
        m_bare = cls._FILENAME_BARE.search(clean_text)
        if m_bare:
            fn = m_bare.group(1).strip()
            intent.exact_filename = fn
            intent.file_name = fn
            intent.search_query = fn
            intent.is_semantic_search = False

            ext = fn.split(".")[-1].lower() if "." in fn else ""
            if ext == "pdf":
                intent.mime_type_filter = "application/pdf"
            elif ext in ("xlsx", "xls"):
                intent.mime_type_filter = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            elif ext in ("docx", "doc"):
                intent.mime_type_filter = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            return

        # 4. Semantic Search (no explicit filename pattern)
        # Strip search verbs and wrappers
        query_body = clean_text
        m_verb = re.search(
            r'^(?:can\s+you\s+find|where\s+is|show\s+me|search|find|look\s+for|locate|query|display)\s+(?:(?:in|on|from)\s+)?(?:(?:my\s+)?drive\s+)?(?:for\s+)?(.+)$',
            clean_text,
            re.IGNORECASE,
        )
        if m_verb:
            query_body = m_verb.group(1).strip()

        # Strip trailing location phrases (e.g. 'in Drive', 'in my Drive')
        query_body = re.sub(r'\s+(?:in|on|from)\s+(?:my\s+)?drive\b.*$', '', query_body, flags=re.IGNORECASE).strip()

        # Strip leading articles
        query_body = re.sub(r'^(?:my|the|a|an)\s+', '', query_body, flags=re.IGNORECASE).strip()

        # Strip leading 'for ' if leftover
        query_body = re.sub(r'^for\s+', '', query_body, flags=re.IGNORECASE).strip()

        intent.search_query = query_body
        intent.file_name = None
        intent.exact_filename = None
        intent.is_semantic_search = True

        # detect mime type filter
        if re.search(r'\bpdf\b', text, re.IGNORECASE):
            intent.mime_type_filter = "application/pdf"
        elif re.search(r'\bspreadsheet|xlsx|excel\b', text, re.IGNORECASE):
            intent.mime_type_filter = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        elif re.search(r'\bdoc[x]?\b|word\b', text, re.IGNORECASE):
            intent.mime_type_filter = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

    @classmethod
    def _score_confidence(cls, intent: DriveIntent) -> float:
        score = 0.5
        if intent.file_name:
            score += 0.2
        if intent.target_folder or intent.destination_folder or intent.search_query:
            score += 0.1
        if intent.share_email:
            score += 0.15
        if intent.new_name:
            score += 0.1
        return min(score, 1.0)
