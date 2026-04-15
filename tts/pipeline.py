from __future__ import annotations

from dataclasses import dataclass
import re


VOICE_MODES = {
    "normal",
    "calm",
    "alert",
    "assistant",
    "question",
    "neutral",
    "confident",
    "friendly",
    "focused",
}

_MODE_ALIASES = {
    "neutral": "assistant",
    "friendly": "assistant",
    "confident": "calm",
    "focused": "alert",
}

_ALERT_HINTS = (
    "failed",
    "error",
    "warning",
    "critical",
    "cannot",
    "can't",
    "unable",
)
_CALM_HINTS = (
    "done",
    "completed",
    "ready",
    "all set",
    "finished",
    "success",
    "launched",
    "opened",
)
_ASSISTANT_HINTS = ("sure", "alright", "got it", "okay", "understood")

_VARIATION_PREFIXES: dict[str, tuple[str, ...]] = {
    "assistant": ("Alright... ", "Got it... ", "Sure... "),
    "alert": ("Heads up... ", "Important... "),
    "question": ("Let me check... ", "Good question... "),
}


@dataclass(slots=True, frozen=True)
class ProsodyChunk:
    text: str
    rate: int
    pause_after: float


@dataclass(slots=True, frozen=True)
class VoicePlan:
    prepared_text: str
    mode: str
    chunks: tuple[ProsodyChunk, ...]


def prepare_text(text: str, chunk_max_chars: int = 140) -> str:
    cleaned = " ".join(text.replace("\n", " ").split()).strip()
    if not cleaned:
        return ""

    cleaned = re.sub(r"\s*([,;:!?])\s*", r"\1 ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # Expand sentence periods into natural ellipsis while leaving decimals intact.
    cleaned = re.sub(r"(?<=\w)\.(?=\s|$)", "...", cleaned)
    cleaned = re.sub(r"(?<=\d)\.(?=\s|$)", "...", cleaned)
    cleaned = re.sub(r"\.{4,}", "...", cleaned)

    if len(cleaned) > max(80, chunk_max_chars):
        cleaned = re.sub(r"\s+(and|but|because|so|then)\s+", r", \1 ", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def detect_emotion(text: str, context: dict[str, str] | None = None) -> str:
    context = context or {}
    requested_raw = context.get("mode", "").strip().lower()
    if requested_raw:
        requested_mode = _normalize_mode(requested_raw)
        if requested_mode in VOICE_MODES and requested_mode != "normal":
            return requested_mode

    normalized = text.strip().lower()
    if not normalized:
        return "assistant"
    if normalized.endswith("?"):
        return "question"
    if any(hint in normalized for hint in _ALERT_HINTS):
        return "alert"
    if any(hint in normalized for hint in _CALM_HINTS):
        return "calm"
    if any(hint in normalized for hint in _ASSISTANT_HINTS):
        return "assistant"
    return "assistant"


def inject_variation(
    text: str,
    mode: str,
    *,
    enabled: bool = True,
    signature_seed: int = 0,
) -> str:
    if not enabled:
        return text

    normalized_mode = _normalize_mode(mode)
    variants = _VARIATION_PREFIXES.get(normalized_mode, ())
    if not variants:
        return text
    if text.endswith("?"):
        return text
    if len(re.findall(r"\b\w+\b", text)) > 8:
        return text

    signature = sum(ord(char) for char in text) + signature_seed
    if signature % 100 >= 32:
        return text

    prefix = variants[signature % len(variants)]
    lowered = text[0].lower() + text[1:] if len(text) > 1 else text.lower()
    return f"{prefix}{lowered}"


def apply_prosody(
    text: str,
    mode: str,
    *,
    base_rate: int,
    rate_jitter: int,
    sentence_pause_seconds: float,
    comma_pause_seconds: float,
) -> tuple[ProsodyChunk, ...]:
    normalized_mode = _normalize_mode(mode)
    sentences = [segment.strip() for segment in re.split(r"(?<=[.!?…])\s+", text) if segment.strip()]
    chunks: list[ProsodyChunk] = []

    for sentence_index, sentence in enumerate(sentences):
        phrases = [piece.strip() for piece in re.split(r"(?<=[,;:])\s+", sentence) if piece.strip()]
        for phrase_index, phrase in enumerate(phrases):
            ending = phrase[-1] if phrase else "."
            is_last_in_sentence = phrase_index == len(phrases) - 1
            pause = sentence_pause_seconds if is_last_in_sentence else comma_pause_seconds
            if ending == "?":
                pause += 0.03
            elif ending == "!":
                pause += 0.02

            rate = _resolve_chunk_rate(
                phrase,
                normalized_mode,
                base_rate=base_rate,
                rate_jitter=rate_jitter,
                signature_seed=(sentence_index * 31) + phrase_index,
            )
            chunks.append(
                ProsodyChunk(
                    text=phrase,
                    rate=rate,
                    pause_after=max(0.02, min(0.8, pause)),
                )
            )

    return tuple(chunks)


def build_voice_plan(
    text: str,
    *,
    requested_mode: str,
    chunk_max_chars: int,
    variation_enabled: bool,
    variation_seed: int,
    base_rate: int,
    rate_jitter: int,
    sentence_pause_seconds: float,
    comma_pause_seconds: float,
) -> VoicePlan:
    prepared = prepare_text(text, chunk_max_chars=chunk_max_chars)
    mode = detect_emotion(prepared, {"mode": requested_mode})
    varied = inject_variation(
        prepared,
        mode,
        enabled=variation_enabled,
        signature_seed=variation_seed,
    )
    chunks = apply_prosody(
        varied,
        mode,
        base_rate=base_rate,
        rate_jitter=rate_jitter,
        sentence_pause_seconds=sentence_pause_seconds,
        comma_pause_seconds=comma_pause_seconds,
    )
    return VoicePlan(prepared_text=varied, mode=mode, chunks=chunks)


def _resolve_chunk_rate(
    chunk: str,
    mode: str,
    *,
    base_rate: int,
    rate_jitter: int,
    signature_seed: int,
) -> int:
    mode_offsets = {
        "normal": 0,
        "calm": -7,
        "alert": 8,
        "assistant": 2,
        "question": 5,
        "neutral": 1,
        "confident": 4,
        "friendly": 2,
        "focused": 8,
    }
    rate = max(175, min(200, base_rate)) + mode_offsets.get(mode, 0)

    ending = chunk[-1] if chunk else "."
    if ending == "?":
        rate += 2
    elif ending == "!":
        rate += 4

    words = len(re.findall(r"\b\w+\b", chunk))
    if words >= 16:
        rate -= 4
    elif words <= 5:
        rate += 2

    jitter_window = max(0, min(10, rate_jitter))
    if jitter_window:
        signature = sum(ord(char) for char in chunk) + signature_seed
        jitter = (signature % (2 * jitter_window + 1)) - jitter_window
        rate += jitter

    return max(165, min(220, rate))


def _normalize_mode(mode: str) -> str:
    if mode in _MODE_ALIASES:
        return _MODE_ALIASES[mode]
    if mode in VOICE_MODES:
        return mode
    return "assistant"
