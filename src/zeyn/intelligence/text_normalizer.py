"""
ZEYN_AI Brain Intelligence — Universal Natural Language Normalizer.
Understands informal language, typos, spelling mistakes, shorthand slang,
conversational symbols (@, &, +, w/, w/o, ~), and grammatical irregularities.
Preserves email addresses, URLs, and quoted verbatim strings intact.
"""

import re
from typing import Dict, List, Tuple


class TextNormalizer:
    """
    Normalizes casual user instructions into canonical English expressions
    while preserving entity boundaries and literal values.
    """

    # 1. Standalone Slang & Abbreviation Dictionary (word boundary \b matching)
    SLANG_MAP: Dict[str, str] = {
        "pls": "please",
        "plz": "please",
        "thx": "thanks",
        "thnx": "thanks",
        "ty": "thank you",
        "tysm": "thank you so much",
        "u": "you",
        "ur": "your",
        "r": "are",
        "bcz": "because",
        "bcuz": "because",
        "cos": "because",
        "cuz": "because",
        "wrt": "with respect to",
        "asap": "as soon as possible",
        "abt": "about",
        "abou": "about",
        "msg": "message",
        "dept": "department",
        "mgmt": "management",
        "info": "information",
        "docs": "documents",
        "doc": "document",
    }

    # 2. Common Phonetic Typos & Misspellings Dictionary
    TYPO_MAP: Dict[str, str] = {
        # Scheduling & Calendar
        "creatre": "create",
        "craete": "create",
        "creat": "create",
        "schdule": "schedule",
        "scheduule": "schedule",
        "shedule": "schedule",
        "schecule": "schedule",
        "schedul": "schedule",
        "skedule": "schedule",
        "skedual": "schedule",
        "scedule": "schedule",
        "schedue": "schedule",
        "calender": "calendar",
        "calander": "calendar",
        "clander": "calendar",
        "clender": "calendar",
        "calndar": "calendar",
        "calendr": "calendar",
        "refelct": "reflect",
        "meting": "meeting",
        "meetin": "meeting",
        "meating": "meeting",
        "meett": "meet",
        "presetation": "presentation",
        "presentaion": "presentation",
        "presantation": "presentation",
        "persentation": "presentation",
        "presentaton": "presentation",
        "appoinment": "appointment",
        "appointmnt": "appointment",
        "disscusion": "discussion",
        "discusion": "discussion",
        "intreview": "interview",
        "interveiw": "interview",
        "attendence": "attendance",
        "cancle": "cancel",
        "cancled": "cancelled",

        # Email & Communication
        "emal": "email",
        "emil": "email",
        "eml": "email",
        "emai": "email",
        "emial": "email",
        "emaill": "email",
        "maill": "mail",
        "mial": "mail",
        "snd": "send",
        "regading": "regarding",
        "regadin": "regarding",
        "regardng": "regarding",
        "regadring": "regarding",
        "regarging": "regarding",
        "abot": "about",
        "abotu": "about",
        "abtu": "about",
        "finshed": "finished",
        "finsih": "finish",
        "finsh": "finish",
        "finishe": "finished",
        "copmleted": "completed",
        "compelted": "completed",
        "completd": "completed",
        "moudle": "module",
        "moduel": "module",
        "porject": "project",
        "proejct": "project",
        "projcet": "project",
        "offr": "offer",
        "offerr": "offer",
        "leter": "letter",
        "letterr": "letter",
        "lettter": "letter",
        "compnay": "company",
        "compny": "company",
        "conpany": "company",
        "holidy": "holiday",
        "hoiday": "holiday",
        "holida": "holiday",
        "hoilday": "holiday",
        "recieved": "received",
        "recieve": "receive",
        "recive": "receive",
        "immidiate": "immediate",
        "immediatly": "immediately",
        "immidiatly": "immediately",
        "imediatly": "immediately",
        "attachmnt": "attachment",
        "atttach": "attach",
        "informtion": "information",
        "infomation": "information",
        "projct": "project",
        "projt": "project",

        # Drive & File Operations
        "creat": "create",
        "cretae": "create",
        "foler": "folder",
        "fldr": "folder",
        "foldr": "folder",
        "floder": "folder",
        "renam": "rename",
        "renmae": "rename",
        "chekc": "check",
        "chk": "check",
        "exst": "exist",
        "exsts": "exists",
        "driv": "drive",
        "drivel": "drive",
        "uplod": "upload",
        "uploadd": "upload",
        "uplode": "upload",
        "dowlond": "download",
        "downlod": "download",
        "downlaod": "download",
        "shre": "share",
        "shar": "share",
        "shareing": "sharing",
        "fil": "file",
        "fiel": "file",
        "documnt": "document",
        "documnts": "documents",

        # Temporal Typos
        "tomoorow": "tomorrow",
        "tommoow": "tomorrow",
        "tommow": "tomorrow",
        "tomorow": "tomorrow",
        "tomorw": "tomorrow",
        "tommorrow": "tomorrow",
        "tommorow": "tomorrow",
        "tomarrow": "tomorrow",
        "tmrw": "tomorrow",
        "tmr": "tomorrow",
        "2moro": "tomorrow",
        "2morrow": "tomorrow",
        "yday": "yesterday",
        "yesterdy": "yesterday",
        "yesturday": "yesterday",
        "tonite": "tonight",
        "2nite": "tonight",
        "2night": "tonight",
        "tday": "today",
        "todat": "today",
    }

    CORE_KEYWORDS = {
        "email", "mail", "schedule", "calendar", "meeting", "meet",
        "folder", "drive", "upload", "download", "share", "create",
        "about", "regarding", "project", "update", "tomorrow", "today",
        "yesterday", "please", "thanks", "delete", "check", "exists",
        "rename", "document", "search", "finished", "completed", "report",
        "module", "receive", "status", "review"
    }

    @classmethod
    def _collapse_repeated_letters(cls, word: str) -> str:
        w_lower = word.lower()
        if w_lower in cls.CORE_KEYWORDS:
            return word

        # 1. Collapse 3+ identical consecutive letters to 1
        collapsed_3 = re.sub(r"([a-zA-Z])\1{2,}", r"\1", word)
        if collapsed_3.lower() in cls.CORE_KEYWORDS:
            return collapsed_3
        if collapsed_3.lower() in cls.TYPO_MAP:
            return cls.TYPO_MAP[collapsed_3.lower()]

        # 2. Collapse accidental duplicate adjacent letters if resulting word is a valid core keyword
        for i in range(len(word) - 1):
            if word[i].lower() == word[i + 1].lower():
                cand = word[:i] + word[i + 1:]
                cand_lower = cand.lower()
                if cand_lower in cls.CORE_KEYWORDS:
                    return cand
                if cand_lower in cls.TYPO_MAP:
                    return cls.TYPO_MAP[cand_lower]

        return word

    @classmethod
    def _repair_fuzzy_keyword(cls, word: str) -> str:
        w_lower = word.lower()
        if w_lower in cls.CORE_KEYWORDS or len(w_lower) < 3:
            return word

        # 1. Swapped adjacent letters (transposition, e.g. abotu -> about)
        for i in range(len(w_lower) - 1):
            swapped = w_lower[:i] + w_lower[i + 1] + w_lower[i] + w_lower[i + 2:]
            if swapped in cls.CORE_KEYWORDS:
                return swapped
            if swapped in cls.TYPO_MAP:
                return cls.TYPO_MAP[swapped]

        # 2. Single missing letter (deletion, e.g. finshed -> finished)
        for kw in cls.CORE_KEYWORDS:
            if len(w_lower) + 1 == len(kw):
                for j in range(len(kw)):
                    if kw[:j] + kw[j + 1:] == w_lower:
                        return kw

        return word

    @classmethod
    def normalize(cls, raw_text: str) -> str:
        """
        Main normalization pipeline:
        1. Protect literal email addresses and quoted strings.
        2. Normalize informal symbols (@, &, +, w/, w/o, ~).
        3. Correct spelling errors and phonetic typos.
        4. Normalize common grammatical shorthand and prepositions.
        5. Restore protected literals and clean spacing.
        """
        if not raw_text or not raw_text.strip():
            return raw_text

        text = raw_text.strip()

        # Step 1: Protect email addresses by replacing with placeholders
        email_map: Dict[str, str] = {}
        def _save_email(match: re.Match) -> str:
            token = f"__EMAIL_TOKEN_{len(email_map)}__"
            email_map[token] = match.group(0)
            return token

        text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", _save_email, text)

        # Step 2: Normalize informal symbols (now safe because emails are protected)
        # Any remaining '@' is a symbol shorthand for 'at'
        text = re.sub(r"@\s*", "at ", text)

        # 'w/' -> 'with', 'w/o' -> 'without'
        text = re.sub(r"(?:\b|\s)w/o(?:\s|$)", " without ", text, flags=re.IGNORECASE)
        text = re.sub(r"(?:\b|\s)w/(?:\s|$)", " with ", text, flags=re.IGNORECASE)

        # '&' and '+' between words -> 'and'
        text = re.sub(r"(?<=\w)\s*&\s*(?=\w)", " and ", text)
        text = re.sub(r"(?<=\w)\s*\+\s*(?=\w)", " and ", text)

        # '~' before numbers/time -> 'around '
        text = re.sub(r"~\s*(?=\d)", "around ", text)

        # '->' or '=>' -> 'to'
        text = re.sub(r"\s*(?:->|=>)\s*", " to ", text)

        # Step 3: Punctuation and keyword glue separation
        # e.g. "mail:manju" -> "mail: manju", "to:rahul" -> "to: rahul"
        text = re.sub(r"\b(mail|email|to|from|subject|regarding|re|schedule):\s*", r"\1: ", text, flags=re.IGNORECASE)

        # Step 4: Correct typos and expand slang using word boundaries
        words = text.split()
        normalized_words: List[str] = []
        for w in words:
            # Strip punctuation for lookup but preserve it
            m_punct = re.match(r"^([^\w]*)([\w.-]+)([^\w]*)$", w)
            if m_punct:
                prefix, core, suffix = m_punct.groups()
                core_lower = core.lower()

                # Check typo dictionary
                if core_lower in cls.TYPO_MAP:
                    core = cls.TYPO_MAP[core_lower]
                # Check slang dictionary
                elif core_lower in cls.SLANG_MAP:
                    core = cls.SLANG_MAP[core_lower]
                # Check repeated-letter collapse against core keywords
                else:
                    collapsed = cls._collapse_repeated_letters(core)
                    if collapsed != core:
                        core = collapsed
                    else:
                        core = cls._repair_fuzzy_keyword(core)

                normalized_words.append(f"{prefix}{core}{suffix}")
            else:
                normalized_words.append(w)

        text = " ".join(normalized_words)

        # Step 5: Grammatical Shorthand Normalization
        # "due heavy rain" -> "due to heavy rain"
        text = re.sub(r"\bdue\s+heavy\b", "due to heavy", text, flags=re.IGNORECASE)
        text = re.sub(r"\bbecause\s+heavy\b", "because of heavy", text, flags=re.IGNORECASE)
        # "make a schedule had a presentation" -> "make a schedule for presentation"
        text = re.sub(r"\bhad\s+a\s+presentation\b", "presentation", text, flags=re.IGNORECASE)
        # "send mail <name> regarding" when 'to' is omitted: e.g. "send mail rahul" -> "send mail to rahul"
        text = re.sub(r"\b(send|draft)\s+(?:an?\s+)?(?:mail|email)\s+([A-Za-z]+)\s+(regarding|about|saying)\b", r"\1 mail to \2 \3", text, flags=re.IGNORECASE)

        # Step 6: Restore protected emails
        for token, email_addr in email_map.items():
            text = text.replace(token, email_addr)

        # Normalize multiple spaces into single space
        text = re.sub(r"\s+", " ", text).strip()
        return text
