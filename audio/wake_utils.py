from __future__ import annotations

import re
from typing import Iterable


def normalize_speech_text(text: str) -> str:
    lowered = text.lower()
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", lowered)
    tokens = cleaned.split()
    mapped = ["ok" if token == "okay" else token for token in tokens]
    return " ".join(mapped)


def normalize_aliases(aliases: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for alias in aliases:
        normalized = normalize_speech_text(alias)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        ordered.append(normalized)
    return tuple(ordered)


def detect_wake_and_command(
    transcript: str,
    aliases: Iterable[str],
) -> tuple[bool, str | None]:
    normalized_text = normalize_speech_text(transcript)
    if not normalized_text:
        return False, None

    normalized_aliases = normalize_aliases(aliases)
    for alias in normalized_aliases:
        if normalized_text == alias:
            return True, None
        if normalized_text.startswith(alias + " "):
            remainder = normalized_text[len(alias) :].strip()
            return True, remainder if remainder else None

        pattern = rf"\b{re.escape(alias)}\b"
        match = re.search(pattern, normalized_text)
        if match is None:
            continue
        remainder = normalized_text[match.end() :].strip(" ,:-")
        return True, remainder if remainder else None

    return False, None

