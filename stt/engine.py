from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import re
from typing import Any

import numpy as np

from config import STTConfig

LOGGER = logging.getLogger(__name__)

_STT_FILLER_WORDS = {
    "ah",
    "boss",
    "hmm",
    "CUDA",
    "ok",
    "okay",
    "uh",
    "um",
}

_STT_COMMON_REPLACEMENTS = (
    (r"\bnode pad\b", "notepad"),
    (r"\bnote pad\b", "notepad"),
    (r"\bnote bad\b", "notepad"),
    (r"\bnot pad\b", "notepad"),
    (r"\bchromee\b", "chrome"),
    (r"\bcrome\b", "chrome"),
    (r"\bchome\b", "chrome"),
    (r"\bfile exporer\b", "file explorer"),
    (r"\bfile exploder\b", "file explorer"),
)


@dataclass(slots=True, frozen=True)
class STTResult:
    text: str
    confidence: float
    no_speech_prob: float
    is_partial: bool = False


@dataclass(slots=True, frozen=True)
class _TranscriptionCandidate:
    text: str
    confidence: float
    no_speech_prob: float


class FasterWhisperSTT:
    def __init__(self, config: STTConfig) -> None:
        self.config = config
        self._models: dict[str, Any] = {}
        self._unavailable_optional_models: set[str] = set()

    def _normalize_model_size(self, model_size: str | None) -> str:
        selected = model_size if model_size is not None else self.config.model_size
        normalized = selected.strip() if isinstance(selected, str) else ""
        if normalized:
            return normalized
        return self.config.model_size

    def _create_model_instance(self, model_size: str) -> Any:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is required for STT. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc

        return WhisperModel(
            model_size,
            device=self.config.device,
            compute_type=self.config.compute_type,
        )

    def _ensure_model(
        self, model_size: str | None = None, *, optional: bool = False
    ) -> Any | None:
        resolved_model_size = self._normalize_model_size(model_size)
        cached_model = self._models.get(resolved_model_size)
        if cached_model is not None:
            return cached_model

        if optional and resolved_model_size in self._unavailable_optional_models:
            return None

        try:
            model = self._create_model_instance(resolved_model_size)
        except Exception as exc:
            if optional:
                LOGGER.warning(
                    "Optional STT model '%s' unavailable; using primary model. %s",
                    resolved_model_size,
                    exc,
                )
                self._unavailable_optional_models.add(resolved_model_size)
                return None
            raise RuntimeError(
                f"Failed to load STT model '{resolved_model_size}': {exc}"
            ) from exc

        self._models[resolved_model_size] = model
        LOGGER.info("Loaded faster-whisper model: %s", resolved_model_size)
        return model

    def preload(self) -> None:
        self._ensure_model()

    def transcribe_pcm16(self, pcm_bytes: bytes) -> str:
        result = self.transcribe_with_meta(pcm_bytes, partial=False)
        return result.text

    def transcribe_partial_pcm16(self, pcm_bytes: bytes) -> str:
        result = self.transcribe_with_meta(pcm_bytes, partial=True)
        return result.text

    def transcribe_with_meta(self, pcm_bytes: bytes, *, partial: bool) -> STTResult:
        if not pcm_bytes:
            return STTResult(text="", confidence=0.0, no_speech_prob=1.0, is_partial=partial)

        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if audio.size == 0:
            return STTResult(text="", confidence=0.0, no_speech_prob=1.0, is_partial=partial)

        primary_model_size = self._normalize_model_size(self.config.model_size)
        try:
            primary_result = self._transcribe_with_model(
                audio,
                partial=partial,
                model_size=primary_model_size,
                optional_model=False,
            )
            assert primary_result is not None
        except RuntimeError:
            if partial or not self.config.adaptive_enabled or not self.config.adaptive_retry_on_error:
                raise
            fallback_result = self._run_accuracy_pass(audio)
            if fallback_result is not None:
                return fallback_result
            raise

        if partial or not self._should_run_accuracy_pass(primary_result):
            return primary_result

        accuracy_result = self._run_accuracy_pass(audio)
        if accuracy_result is None:
            return primary_result
        return self._pick_best_result(primary_result, accuracy_result)

    def _run_accuracy_pass(self, audio: np.ndarray) -> STTResult | None:
        accuracy_model_size = self._normalize_model_size(self.config.adaptive_model_size)
        if accuracy_model_size == self._normalize_model_size(self.config.model_size):
            return None
        return self._transcribe_with_model(
            audio,
            partial=False,
            model_size=accuracy_model_size,
            optional_model=True,
        )

    def _transcribe_with_model(
        self,
        audio: np.ndarray,
        *,
        partial: bool,
        model_size: str,
        optional_model: bool,
    ) -> STTResult | None:
        model = self._ensure_model(model_size, optional=optional_model)
        if model is None:
            return None

        beam_size = 1 if partial else self.config.beam_size
        best_of = 1 if partial else self.config.best_of
        vad_filter = False if partial else self.config.vad_filter
        try:
            segments, _info = model.transcribe(
                audio,
                beam_size=beam_size,
                best_of=best_of,
                language=self.config.language,
                vad_filter=vad_filter,
                condition_on_previous_text=False,
                temperature=0.0,
                word_timestamps=False,
            )
        except Exception as exc:
            if optional_model:
                LOGGER.warning("Adaptive STT pass failed for model '%s': %s", model_size, exc)
                return None
            raise RuntimeError(f"STT transcription failed: {exc}") from exc

        collected = [segment for segment in segments]
        raw_text = " ".join(segment.text.strip() for segment in collected if segment.text.strip())
        text = self._post_process(raw_text)
        if not text:
            return STTResult(text="", confidence=0.0, no_speech_prob=1.0, is_partial=partial)

        candidate = self._build_candidate(text, collected)

        if candidate.no_speech_prob >= self.config.max_no_speech_prob and candidate.confidence < min(
            0.9, self.config.min_confidence + 0.12
        ):
            return STTResult(
                text="",
                confidence=candidate.confidence,
                no_speech_prob=candidate.no_speech_prob,
                is_partial=partial,
            )

        if not partial and candidate.confidence < self.config.min_confidence:
            return STTResult(
                text="",
                confidence=candidate.confidence,
                no_speech_prob=candidate.no_speech_prob,
                is_partial=False,
            )

        return STTResult(
            text=candidate.text,
            confidence=candidate.confidence,
            no_speech_prob=candidate.no_speech_prob,
            is_partial=partial,
        )

    def _build_candidate(self, text: str, collected: list[Any]) -> _TranscriptionCandidate:
        avg_logprob = sum(
            float(getattr(segment, "avg_logprob", -2.0) or -2.0) for segment in collected
        ) / max(1, len(collected))
        max_no_speech_prob = (
            max(float(getattr(segment, "no_speech_prob", 0.0) or 0.0) for segment in collected)
            if collected
            else 0.0
        )
        confidence = self._confidence_from_avg_logprob(avg_logprob)

        if self._looks_like_noise(text):
            return _TranscriptionCandidate(
                text="",
                confidence=confidence,
                no_speech_prob=max_no_speech_prob,
            )
        return _TranscriptionCandidate(
            text=text,
            confidence=confidence,
            no_speech_prob=max_no_speech_prob,
        )

    def _should_run_accuracy_pass(self, primary_result: STTResult) -> bool:
        if not self.config.adaptive_enabled:
            return False
        if self._normalize_model_size(self.config.adaptive_model_size) == self._normalize_model_size(
            self.config.model_size
        ):
            return False
        return (
            not primary_result.text
            or primary_result.confidence < self.config.min_confidence
            or primary_result.no_speech_prob >= self.config.max_no_speech_prob
        )

    @staticmethod
    def _pick_best_result(primary_result: STTResult, accuracy_result: STTResult) -> STTResult:
        primary_rank = (
            1 if primary_result.text else 0,
            primary_result.confidence,
            -primary_result.no_speech_prob,
        )
        accuracy_rank = (
            1 if accuracy_result.text else 0,
            accuracy_result.confidence,
            -accuracy_result.no_speech_prob,
        )
        return accuracy_result if accuracy_rank > primary_rank else primary_result

    @staticmethod
    def _post_process(text: str) -> str:
        normalized = text.lower().strip()
        # Keep filesystem/path characters while removing noisy punctuation from STT.
        normalized = re.sub(r"[^a-z0-9\s:\\/._-]", " ", normalized)
        normalized = " ".join(normalized.split())
        if not normalized:
            return ""

        for pattern, replacement in _STT_COMMON_REPLACEMENTS:
            normalized = re.sub(pattern, replacement, normalized)

        tokens = normalized.split()
        while tokens and tokens[0] in _STT_FILLER_WORDS:
            tokens.pop(0)
        while tokens and tokens[-1] in _STT_FILLER_WORDS:
            tokens.pop()

        normalized = " ".join(tokens)
        normalized = re.sub(r"\b(ok|okay)\b\s+(?=(open|launch|start|run)\b)", "", normalized)
        normalized = " ".join(normalized.split())
        return normalized

    @staticmethod
    def _confidence_from_avg_logprob(avg_logprob: float) -> float:
        # avg_logprob closer to 0 means better confidence.
        score = 1.0 / (1.0 + math.exp(-((avg_logprob + 1.0) * 3.0)))
        return max(0.0, min(1.0, score))

    @staticmethod
    def _looks_like_noise(text: str) -> bool:
        if not text.strip():
            return True
        token_count = len(text.split())
        if token_count == 1 and len(text) <= 2:
            return True
        if re.fullmatch(r"[0-9._-]+", text):
            return True
        if re.fullmatch(r"(ha|uh|um|hmm)+", text):
            return True
        return False

