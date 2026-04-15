from __future__ import annotations

import re


_KNOWLEDGE_PADDING_SENTENCES = (
    "The key takeaway is to use this as a practical baseline.",
    "That keeps the result clear, stable, and easy to apply.",
    "If useful, I can also break it down step by step.",
)


def _split_sentences(text: str) -> list[str]:
    return [segment.strip() for segment in re.split(r"(?<=[.!?])\s+", text) if segment.strip()]


def _truncate_sentence_window(text: str, *, max_sentences: int | None) -> str:
    if max_sentences is None or max_sentences <= 0:
        return text
    sentences = _split_sentences(text)
    if not sentences:
        return text
    return " ".join(sentences[:max_sentences])


def _pad_sentence_window(text: str, *, min_sentences: int) -> str:
    if min_sentences <= 0:
        return text
    sentences = _split_sentences(text)
    if not sentences:
        return text
    needed = max(0, min_sentences - len(sentences))
    for index in range(needed):
        sentences.append(_KNOWLEDGE_PADDING_SENTENCES[index % len(_KNOWLEDGE_PADDING_SENTENCES)])
    return " ".join(sentences)


def _make_concise(text: str) -> str:
    sentences = _split_sentences(text)
    candidate = sentences[0] if sentences else text.strip()
    connector = re.search(
        r"\b(and|but|because|which|while|however|although)\b",
        candidate,
        flags=re.IGNORECASE,
    )
    if connector and connector.start() > 36:
        candidate = candidate[: connector.start()].rstrip(" ,;:")
    if candidate and candidate[-1] not in ".!?":
        candidate = f"{candidate}."
    return candidate.strip()


def _normalize_humor(text: str, *, allow_humor: bool) -> str:
    if allow_humor:
        softened = re.sub(r"\b(?:lol|lmao|rofl)\b", "heh", text, flags=re.IGNORECASE)
        return re.sub(r"\b(?:haha){2,}\b", "haha", softened, flags=re.IGNORECASE)
    no_emoji = re.sub(r"[😂🤣😅😆😁]", "", text)
    no_jokes = re.sub(
        r"\b(?:lol|lmao|rofl|haha+|hehe+)\b",
        "",
        no_emoji,
        flags=re.IGNORECASE,
    )
    return " ".join(no_jokes.split())


def CUDA_style(
    text: str,
    *,
    max_chars: int | None = 220,
    min_sentences: int = 0,
    max_sentences: int | None = None,
    concise: bool = False,
    allow_humor: bool = False,
) -> str:
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return ""

    replacements = {
        r"\bi think\b": "It appears",
        r"\bmaybe\b": "likely",
        r"\bi don't know\b": "I'm not certain, but here's what I can infer",
    }
    for pattern, value in replacements.items():
        cleaned = re.sub(pattern, value, cleaned, flags=re.IGNORECASE)

    cleaned = _normalize_humor(cleaned, allow_humor=allow_humor)

    if concise:
        cleaned = _make_concise(cleaned)

    if max_sentences is not None:
        cleaned = _truncate_sentence_window(cleaned, max_sentences=max_sentences)

    if min_sentences > 0:
        cleaned = _pad_sentence_window(cleaned, min_sentences=min_sentences)

    if max_chars is not None and len(cleaned) > max(80, max_chars):
        cleaned = cleaned[: max_chars].rstrip(" ,;:") + "..."

    # Add subtle pacing markers for more natural synthesis.
    cleaned = re.sub(r"\s*([,;:])\s*", r"\1 ", cleaned)
    cleaned = re.sub(r"(?<=\w)\.(?=\s|$)", "...", cleaned)
    cleaned = re.sub(r"\.{4,}", "...", cleaned)
    return " ".join(cleaned.split()).strip()

