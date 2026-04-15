from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import wave

import numpy as np

from config import AudioConfig


@dataclass(slots=True, frozen=True)
class RecorderConfig:
    sample_rate: int = 16000
    channels: int = 1
    block_ms: int = 40
    silence_seconds: float = 1.5
    max_duration_seconds: float = 7.0
    min_record_seconds: float = 2.0
    min_speech_seconds: float = 1.0
    base_energy_threshold: float = 0.012
    noise_gate_multiplier: float = 1.8


class CommandRecorder:
    def __init__(
        self,
        audio_config: AudioConfig,
        *,
        debug_wav_path: Path,
    ) -> None:
        self.audio_config = audio_config
        self.config = RecorderConfig(
            sample_rate=16000,
            channels=1,
            block_ms=max(20, audio_config.frame_ms),
            silence_seconds=max(1.5, audio_config.silence_ms / 1000.0),
            max_duration_seconds=7.0,
            min_record_seconds=2.0,
            min_speech_seconds=1.0,
            base_energy_threshold=max(0.008, audio_config.min_rms / 32768.0),
            noise_gate_multiplier=max(1.4, audio_config.noise_gate_multiplier),
        )
        self.debug_wav_path = debug_wav_path
        self._noise_floor = max(0.004, self.config.base_energy_threshold * 0.55)

    def record_command(self) -> np.ndarray | None:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError(
                "sounddevice is required for recording. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc

        block_size = int(self.config.sample_rate * self.config.block_ms / 1000)
        silence_frames_required = max(
            1, int((self.config.silence_seconds * self.config.sample_rate) / block_size)
        )
        max_frames = max(
            1, int((self.config.max_duration_seconds * self.config.sample_rate) / block_size)
        )
        min_voiced_frames = max(
            1, int((self.config.min_speech_seconds * self.config.sample_rate) / block_size)
        )
        min_record_frames = max(
            1, int((self.config.min_record_seconds * self.config.sample_rate) / block_size)
        )

        chunks: list[np.ndarray] = []
        voiced_frames = 0
        silence_run = 0
        speech_detected = False

        with sd.InputStream(
            samplerate=self.config.sample_rate,
            channels=self.config.channels,
            dtype="float32",
            blocksize=block_size,
        ) as stream:
            for frame_index in range(max_frames):
                data, _overflowed = stream.read(block_size)
                mono = np.squeeze(np.asarray(data, dtype=np.float32))
                if mono.ndim != 1:
                    mono = mono.reshape(-1)
                if mono.size == 0:
                    continue

                rms = float(np.sqrt(np.mean(np.square(mono))))
                if not speech_detected:
                    self._noise_floor = (self._noise_floor * 0.985) + (rms * 0.015)

                energy_threshold = max(
                    self.config.base_energy_threshold,
                    self._noise_floor * self.config.noise_gate_multiplier,
                )
                is_voiced = rms >= energy_threshold
                if not is_voiced:
                    self._noise_floor = (self._noise_floor * 0.99) + (rms * 0.01)

                chunks.append(mono.copy())
                frames_recorded = frame_index + 1
                if is_voiced:
                    speech_detected = True
                    voiced_frames += 1
                    silence_run = 0
                elif speech_detected:
                    silence_run += 1
                    if (
                        frames_recorded >= min_record_frames
                        and voiced_frames >= min_voiced_frames
                        and silence_run >= silence_frames_required
                    ):
                        break

        if not chunks or not speech_detected or voiced_frames < min_voiced_frames:
            return None

        audio = np.concatenate(chunks, axis=0).astype(np.float32)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1e-6:
            audio = (audio / peak) * 0.95

        self._save_debug_wav(audio)
        return audio

    def _save_debug_wav(self, audio: np.ndarray) -> None:
        target = self.debug_wav_path
        target.parent.mkdir(parents=True, exist_ok=True)
        pcm = np.clip(audio, -1.0, 1.0)
        pcm16 = (pcm * 32767.0).astype(np.int16)
        with wave.open(str(target), "wb") as wav_file:
            wav_file.setnchannels(self.config.channels)
            wav_file.setsampwidth(2)
            wav_file.setframerate(self.config.sample_rate)
            wav_file.writeframes(pcm16.tobytes())
