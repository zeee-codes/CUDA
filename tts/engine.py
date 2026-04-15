from __future__ import annotations

import logging
import time

from config import TTSConfig
from tts.async_speak import last_error as async_last_error
from tts.async_speak import interrupt_speech, speak_async, speaking_now, wait_until_idle
from tts.piper_engine import check_piper_ready

LOGGER = logging.getLogger(__name__)


class AsyncTTSEngine:
    """
    Compatibility wrapper over Piper async speaker.
    Kept to avoid breaking existing imports while removing legacy backends.
    """

    def __init__(self, config: TTSConfig) -> None:
        self.config = config
        self._started = False
        self._healthy = False
        self._last_error = ""

    def start(self) -> None:
        if self._started:
            return
        if not self.config.enabled:
            self._started = True
            self._healthy = False
            self._last_error = "TTS disabled by configuration."
            return

        ready, message = check_piper_ready(
            piper_path=self.config.piper_binary,
            model_path=self.config.piper_model_path,
        )
        self._started = True
        self._healthy = ready
        self._last_error = "" if ready else message
        if ready:
            LOGGER.info("[TTS] Piper ready")
        else:
            LOGGER.error(message)

    def stop(self) -> None:
        wait_until_idle(timeout=2.0)
        self._started = False

    def speak(
        self,
        text: str,
        mode: str = "normal",
        *,
        context: dict[str, str] | None = None,
        wait: bool = False,
    ) -> bool:
        _ = mode
        _ = context
        if not self._started:
            self.start()
        if not self._healthy:
            return False
        started = speak_async(text)
        if not started:
            self._last_error = async_last_error() or "Speech is already in progress."
            return False
        if wait:
            wait_until_idle(timeout=90)
        return True

    def speak_natural(
        self,
        text: str,
        mode: str = "normal",
        *,
        context: dict[str, str] | None = None,
        wait: bool = False,
    ) -> bool:
        return self.speak(text=text, mode=mode, context=context, wait=wait)

    def speak_blocking(self, text: str, mode: str = "normal") -> None:
        self.speak(text=text, mode=mode, wait=True)

    def interrupt(self) -> None:
        interrupt_speech()

    def is_busy(self) -> bool:
        return speaking_now()

    def wait_until_idle(self, timeout: float | None = None) -> bool:
        return wait_until_idle(timeout=timeout)

    def is_healthy(self) -> bool:
        return self._healthy

    def last_error(self) -> str:
        return self._last_error or async_last_error()
