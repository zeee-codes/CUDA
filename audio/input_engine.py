from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from config import AudioConfig
from audio.stream import MicrophoneStream


@dataclass(slots=True)
class AudioPacket:
    frame: bytes
    amplitude: float
    is_silent: bool
    timestamp: float


class AudioInputEngine:
    """
    Modular microphone input engine.
    Produces realtime audio frames plus normalized amplitude (0..1) and silence flags.
    """

    def __init__(self, config: AudioConfig) -> None:
        self.config = config
        self._stream = MicrophoneStream(config)
        self._noise_floor = max(0.0, min(0.95, config.min_rms / 32768.0))
        self._noise_floor_decay = max(0.80, min(0.999, config.noise_floor_decay))
        self._smoothing = max(0.0, min(0.98, config.amplitude_smoothing))
        self._silence_threshold = max(0.0, min(1.0, config.silence_threshold))
        self._amplitude_ema = 0.0

    def start(self) -> None:
        self._stream.start()

    def stop(self) -> None:
        self._stream.stop()

    def set_muted(self, muted: bool) -> None:
        self._stream.set_muted(muted)

    def read_packet(self, timeout: float = 0.25) -> AudioPacket | None:
        frame = self._stream.read_frame(timeout=timeout)
        if frame is None:
            return None

        amplitude = self._compute_amplitude(frame)
        self._amplitude_ema = (
            (self._smoothing * self._amplitude_ema)
            + ((1.0 - self._smoothing) * amplitude)
        )
        smoothed = max(0.0, min(1.0, self._amplitude_ema))

        return AudioPacket(
            frame=frame,
            amplitude=smoothed,
            is_silent=smoothed < self._silence_threshold,
            timestamp=time.monotonic(),
        )

    def _compute_amplitude(self, frame: bytes) -> float:
        pcm = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
        if pcm.size == 0:
            return 0.0

        # Remove DC offset and low static baseline for more stable waveform amplitude.
        pcm -= float(np.mean(pcm))
        rms = float(np.sqrt(np.mean(np.square(pcm)))) / 32768.0
        if rms <= self._noise_floor * 1.4:
            self._noise_floor = (
                (self._noise_floor_decay * self._noise_floor)
                + ((1.0 - self._noise_floor_decay) * rms)
            )
        adjusted = max(0.0, rms - self._noise_floor)
        denominator = max(1e-6, 1.0 - self._noise_floor)
        return min(1.0, adjusted / denominator)

