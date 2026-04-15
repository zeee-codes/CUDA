from __future__ import annotations

import logging
from threading import Event, Lock, Thread
import time

from tts.piper_engine import PiperError, PiperInterrupted, speak_piper, stop_active_playback

LOGGER = logging.getLogger(__name__)

_state_lock = Lock()
_worker: Thread | None = None
_stop_event: Event | None = None
is_speaking = False
_last_error = ""


def last_error() -> str:
    with _state_lock:
        return _last_error


def speaking_now() -> bool:
    with _state_lock:
        return is_speaking


def speak_async(text: str) -> bool:
    global _worker, _stop_event, is_speaking, _last_error
    message = " ".join(text.strip().split())
    if not message:
        return False

    with _state_lock:
        if is_speaking:
            LOGGER.warning("[TTS] Speech skipped because another utterance is active.")
            return False
        stop_event = Event()
        _stop_event = stop_event
        is_speaking = True
        _last_error = ""

    def _run(active_stop_event: Event) -> None:
        global is_speaking, _last_error, _stop_event, _worker
        try:
            speak_piper(message, stop_event=active_stop_event)
        except PiperInterrupted:
            with _state_lock:
                _last_error = ""
        except PiperError as exc:
            LOGGER.error("[TTS] Async Piper speak failed: %s", exc)
            with _state_lock:
                _last_error = str(exc)
        finally:
            with _state_lock:
                is_speaking = False
                _stop_event = None
                _worker = None

    worker = Thread(
        target=_run,
        args=(stop_event,),
        name="CUDA-piper-speaker",
        daemon=True,
    )
    with _state_lock:
        _worker = worker
    worker.start()
    return True


def interrupt_speech() -> bool:
    with _state_lock:
        stop_event = _stop_event
    if stop_event is None:
        return False
    stop_event.set()
    stop_active_playback()
    return True


def wait_until_idle(timeout: float | None = None) -> bool:
    deadline = None if timeout is None else (time.monotonic() + max(0.0, timeout))
    while speaking_now():
        if deadline is not None and time.monotonic() >= deadline:
            return False
        time.sleep(0.02)
    return True

