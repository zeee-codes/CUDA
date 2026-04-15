from __future__ import annotations

import logging
import queue
import threading

from config import AudioConfig

LOGGER = logging.getLogger(__name__)


class MicrophoneStream:
    def __init__(self, config: AudioConfig) -> None:
        self.config = config
        self._queue: queue.Queue[bytes] = queue.Queue(maxsize=config.queue_size)
        self._stream = None
        self._lock = threading.Lock()
        self._muted = False

    def start(self) -> None:
        with self._lock:
            if self._stream is not None:
                return
            try:
                import sounddevice as sd
            except ImportError as exc:
                raise RuntimeError(
                    "sounddevice is required for microphone streaming. "
                    "Install dependencies with: pip install -r requirements.txt"
                ) from exc

            self._stream = sd.RawInputStream(
                samplerate=self.config.sample_rate,
                channels=self.config.channels,
                blocksize=self.config.frame_size,
                dtype="int16",
                callback=self._callback,
            )
            self._stream.start()
            LOGGER.info(
                "Microphone stream started (%s Hz, %s ms frames).",
                self.config.sample_rate,
                self.config.frame_ms,
            )

    def _callback(self, indata, _frames, _time_info, status) -> None:
        if status:
            LOGGER.debug("Audio callback status: %s", status)

        if self._muted:
            return

        frame = bytes(indata)
        if len(frame) != self.config.frame_bytes:
            return

        if self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass

        try:
            self._queue.put_nowait(frame)
        except queue.Full:
            LOGGER.debug("Audio queue full; dropped one frame.")

    def read_frame(self, timeout: float = 0.25) -> bytes | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = muted
        if muted:
            self._drain_queue()

    def stop(self) -> None:
        with self._lock:
            if self._stream is None:
                return
            self._stream.stop()
            self._stream.close()
            self._stream = None
            LOGGER.info("Microphone stream stopped.")
        self._drain_queue()

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def __enter__(self) -> "MicrophoneStream":
        self.start()
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.stop()

