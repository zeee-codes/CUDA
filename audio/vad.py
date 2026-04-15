from __future__ import annotations

from collections import deque
import logging

import numpy as np

from config import AudioConfig

LOGGER = logging.getLogger(__name__)


class VoiceActivitySegmenter:
    def __init__(self, config: AudioConfig) -> None:
        try:
            import webrtcvad
        except ImportError as exc:
            raise RuntimeError(
                "webrtcvad-wheels is required for VAD. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc

        self.config = config
        self._vad = webrtcvad.Vad(config.vad_mode)
        self._pre_buffer: deque[bytes] = deque(
            maxlen=max(1, config.pre_speech_ms // config.frame_ms)
        )
        self._silence_frames = max(1, config.silence_ms // config.frame_ms)
        self._min_segment_frames = max(1, config.min_segment_ms // config.frame_ms)
        self._max_frames = max(1, config.max_segment_ms // config.frame_ms)
        self._speech_frames: list[bytes] = []
        self._in_speech = False
        self._silent_run = 0
        self._speech_run = 0
        self._voiced_frames = 0
        self._adaptive_noise_rms = float(config.min_rms)
        self._noise_gate_multiplier = max(1.0, float(config.noise_gate_multiplier))
        self._noise_floor_decay = max(0.80, min(0.999, float(config.noise_floor_decay)))
        self.last_segment_duration_ms = 0
        self.last_segment_voiced_ms = 0

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @property
    def active_duration_ms(self) -> int:
        return len(self._speech_frames) * self.config.frame_ms

    @property
    def active_voiced_ms(self) -> int:
        return self._voiced_frames * self.config.frame_ms

    def consume(self, frame: bytes) -> bytes | None:
        if len(frame) != self.config.frame_bytes:
            return None

        pcm = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(np.square(pcm)))) if pcm.size else 0.0
        if not self._in_speech:
            self._adaptive_noise_rms = (
                (self._noise_floor_decay * self._adaptive_noise_rms)
                + ((1.0 - self._noise_floor_decay) * rms)
            )
        energy_threshold = max(
            float(self.config.min_rms) * 0.85,
            self._adaptive_noise_rms * self._noise_gate_multiplier,
        )
        is_speech = bool(
            self._vad.is_speech(frame, self.config.sample_rate)
            and rms >= energy_threshold
        )

        if not self._in_speech:
            self._pre_buffer.append(frame)
            if is_speech:
                self._speech_run += 1
                if self._speech_run >= max(1, self.config.min_speech_frames):
                    self._in_speech = True
                    self._speech_frames = list(self._pre_buffer)
                    self._silent_run = 0
                    self._voiced_frames = max(1, self._speech_run)
                    self._speech_run = 0
            else:
                self._speech_run = 0
            return None

        self._speech_frames.append(frame)
        if is_speech:
            self._silent_run = 0
            self._voiced_frames += 1
        else:
            self._silent_run += 1

        if self._silent_run >= self._silence_frames:
            if (
                len(self._speech_frames) < self._min_segment_frames
                and self._silent_run < (self._silence_frames * 2)
            ):
                return None
            segment = b"".join(self._speech_frames)
            self._capture_segment_stats(
                frame_count=len(self._speech_frames),
                voiced_frames=self._voiced_frames,
            )
            self._reset_state()
            return segment

        if len(self._speech_frames) >= self._max_frames:
            LOGGER.debug("Segment reached max length; forcing flush.")
            segment = b"".join(self._speech_frames)
            self._capture_segment_stats(
                frame_count=len(self._speech_frames),
                voiced_frames=self._voiced_frames,
            )
            self._reset_state()
            return segment

        return None

    def flush(self) -> bytes | None:
        if not self._speech_frames:
            self._reset_state()
            return None
        segment = b"".join(self._speech_frames)
        self._capture_segment_stats(
            frame_count=len(self._speech_frames),
            voiced_frames=self._voiced_frames,
        )
        self._reset_state()
        return segment

    def peek_active_segment(self, min_audio_ms: int = 800) -> bytes | None:
        if not self._in_speech or not self._speech_frames:
            return None
        min_frames = max(1, int(min_audio_ms // max(1, self.config.frame_ms)))
        if len(self._speech_frames) < min_frames:
            return None
        return b"".join(self._speech_frames)

    def reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self._speech_frames = []
        self._in_speech = False
        self._silent_run = 0
        self._speech_run = 0
        self._voiced_frames = 0
        self._pre_buffer.clear()

    def _capture_segment_stats(self, *, frame_count: int, voiced_frames: int) -> None:
        self.last_segment_duration_ms = max(0, frame_count * self.config.frame_ms)
        self.last_segment_voiced_ms = max(0, voiced_frames * self.config.frame_ms)

