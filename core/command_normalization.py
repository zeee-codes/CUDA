from __future__ import annotations

import re


_FILLER_PATTERNS = (
    r"\bplease\b",
    r"\bcan you\b",
    r"\bcould you\b",
    r"\bwould you\b",
    r"\bfor me\b",
    r"\bcuda\b",
)

_COMMON_REPLACEMENTS = (
    (r"\bnode pad\b", "notepad"),
    (r"\bnote pad\b", "notepad"),
    (r"\bnot pad\b", "notepad"),
    (r"\bnote bad\b", "notepad"),
    (r"\bchromee\b", "chrome"),
    (r"\bcrome\b", "chrome"),
    (r"\bchome\b", "chrome"),
    (r"\bgoggle chrome\b", "google chrome"),
    (r"\bfile exporer\b", "file explorer"),
    (r"\bfile exploder\b", "file explorer"),
)

_ACTION_PREFIXES = ("launch ", "start ", "run ")
_ACTION_WORDS = ("open", "launch", "start", "run")
_LEADING_CHATTER_WORDS = {
    "a",
    "an",
    "and",
    "boss",
    "can",
    "could",
    "do",
    "hey",
    "hmm",
    "just",
    "let",
    "lets",
    "like",
    "ok",
    "okay",
    "please",
    "so",
    "soo",
    "then",
    "to",
    "uh",
    "um",
    "we",
    "well",
    "would",
    "you",
}


def normalize_command(text: str) -> str:
    normalized = text.lower().strip()
    if not normalized:
        return ""
    normalized = normalized.replace("let's", "lets")

    for pattern in _FILLER_PATTERNS:
        normalized = re.sub(pattern, " ", normalized)

    for pattern, replacement in _COMMON_REPLACEMENTS:
        normalized = re.sub(pattern, replacement, normalized)

    # Keep path and URL-safe characters while removing speech punctuation noise.
    normalized = re.sub(r"[^a-z0-9\s:\\/._-]", " ", normalized)
    normalized = " ".join(normalized.split())
    normalized = _strip_leading_chatter(normalized)

    for prefix in _ACTION_PREFIXES:
        if normalized.startswith(prefix):
            normalized = f"open {normalized[len(prefix):].strip()}"
            break

    if not normalized.startswith("open "):
        embedded_match = re.search(r"\b(?:open|launch|start|run)\b\s+(.+)$", normalized)
        if embedded_match:
            leading = normalized[: embedded_match.start()].strip()
            if not leading or all(token in _LEADING_CHATTER_WORDS for token in leading.split()):
                target = embedded_match.group(1).strip()
                if target:
                    normalized = f"open {target}"

    normalized = re.sub(r"\bopen\s+open\b", "open", normalized)
    return normalized.strip()


def _strip_leading_chatter(text: str) -> str:
    tokens = text.split()
    index = 0
    while index < len(tokens) and tokens[index] in _LEADING_CHATTER_WORDS:
        index += 1
    return " ".join(tokens[index:])


