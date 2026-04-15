from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np

from config import AudioConfig, WakeWordConfig

LOGGER = logging.getLogger(__name__)


class WakeWordDetector:
    def __init__(self, audio_config: AudioConfig, wake_config: WakeWordConfig) -> None:
        if audio_config.sample_rate != 16000:
            raise ValueError(
                "Wake-word detection requires a 16 kHz audio stream. "
                f"Got {audio_config.sample_rate} Hz."
            )
        self.audio_config = audio_config
        self.wake_config = wake_config
        self._chunk_samples = max(1280, int(16000 * wake_config.chunk_ms / 1000))
        self._chunk_bytes = self._chunk_samples * 2
        self._byte_buffer = bytearray()
        self._hits = 0
        self._model: Any | None = None
        self._label: str | None = None

        self._ensure_model()

    def _ensure_model(self) -> None:
        try:
            from openwakeword.model import Model
        except ImportError as exc:
            raise RuntimeError(
                "Wake-word detection requires openwakeword. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc

        model_args: dict[str, Any] = {
            "inference_framework": self.wake_config.inference_framework,
        }
        if self.wake_config.model_name.strip():
            model_args["wakeword_models"] = [self.wake_config.model_name]

        self._model = Model(**model_args)
        available_labels = list(self._model.models.keys())
        self._label = self._select_label(
            labels=available_labels,
            phrase=self.wake_config.phrase,
            configured=self.wake_config.model_name,
        )
        LOGGER.info(
            "Wake-word detector loaded. phrase='%s' label='%s' threshold=%.2f patience=%s",
            self.wake_config.phrase,
            self._label,
            self.wake_config.threshold,
            self.wake_config.patience,
        )

    def reset(self) -> None:
        self._byte_buffer.clear()
        self._hits = 0
        if self._model is not None:
            self._model.reset()

    def consume(self, frame: bytes) -> bool:
        if self._model is None or self._label is None or len(frame) == 0:
            return False
        self._byte_buffer.extend(frame)
        triggered = False

        while len(self._byte_buffer) >= self._chunk_bytes:
            chunk = bytes(self._byte_buffer[: self._chunk_bytes])
            del self._byte_buffer[: self._chunk_bytes]
            pcm = np.frombuffer(chunk, dtype=np.int16)
            try:
                predictions = self._model.predict(pcm)
            except Exception as exc:
                LOGGER.error("Wake-word inference failed: %s", exc)
                self._hits = 0
                continue
            score = float(predictions.get(self._label, 0.0))

            if score >= self.wake_config.threshold:
                self._hits += 1
            else:
                self._hits = 0

            if self._hits >= self.wake_config.patience:
                triggered = True
                self.reset()
                break
        return triggered

    @staticmethod
    def _normalize_label(label: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", label.lower()).strip()

    def _select_label(self, labels: list[str], phrase: str, configured: str) -> str:
        if not labels:
            raise RuntimeError("No wake-word labels available in the loaded model.")

        normalized_labels = {label: self._normalize_label(label) for label in labels}
        normalized_configured = self._normalize_label(configured)
        normalized_phrase = self._normalize_label(phrase)

        for label, norm in normalized_labels.items():
            if normalized_configured and (
                normalized_configured == norm or normalized_configured in norm
            ):
                return label

        phrase_tokens = [token for token in normalized_phrase.split(" ") if token]
        for label, norm in normalized_labels.items():
            if phrase_tokens and all(token in norm for token in phrase_tokens):
                return label
        for label, norm in normalized_labels.items():
            if "CUDA" in normalized_phrase and "CUDA" in norm:
                return label
        return labels[0]


