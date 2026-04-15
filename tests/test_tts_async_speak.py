from __future__ import annotations

from threading import Event
import unittest
from unittest.mock import patch

from tts import async_speak


class _DeferredThread:
    def __init__(
        self,
        target,
        args: tuple[object, ...] = (),
        name: str | None = None,
        daemon: bool | None = None,
    ) -> None:
        self._target = target
        self._args = args
        self.name = name
        self.daemon = daemon

    def start(self) -> None:
        return


class AsyncSpeakTests(unittest.TestCase):
    def setUp(self) -> None:
        async_speak.interrupt_speech()
        async_speak.wait_until_idle(timeout=0.2)
        with async_speak._state_lock:
            async_speak._worker = None
            async_speak._stop_event = None
            async_speak.is_speaking = False
            async_speak._last_error = ""

    def tearDown(self) -> None:
        async_speak.interrupt_speech()
        async_speak.wait_until_idle(timeout=0.5)
        with async_speak._state_lock:
            async_speak._worker = None
            async_speak._stop_event = None
            async_speak.is_speaking = False
            async_speak._last_error = ""

    def test_interrupt_speech_is_deterministic_before_worker_runs(self) -> None:
        with patch("tts.async_speak.Thread", _DeferredThread):
            with patch("tts.async_speak.stop_active_playback") as stop_mock:
                self.assertTrue(async_speak.speak_async("Testing deterministic stop"))
                self.assertTrue(async_speak.interrupt_speech())
        with async_speak._state_lock:
            stop_event = async_speak._stop_event
            speaking = async_speak.is_speaking
        self.assertIsNotNone(stop_event)
        assert stop_event is not None
        self.assertTrue(stop_event.is_set())
        self.assertTrue(speaking)
        stop_mock.assert_called_once()

    def test_interrupt_speech_returns_false_when_idle(self) -> None:
        self.assertFalse(async_speak.interrupt_speech())

    def test_interrupt_stops_active_speech_and_returns_idle(self) -> None:
        def _fake_speak(_text: str, *, stop_event: Event | None = None) -> None:
            assert stop_event is not None
            if not stop_event.wait(timeout=0.6):
                raise AssertionError("stop_event was never set")
            raise async_speak.PiperInterrupted("Speech interrupted by user.")

        with patch("tts.async_speak.speak_piper", side_effect=_fake_speak):
            self.assertTrue(async_speak.speak_async("Hello world"))
            self.assertTrue(async_speak.interrupt_speech())
            self.assertTrue(async_speak.wait_until_idle(timeout=1.0))
        self.assertFalse(async_speak.speaking_now())


if __name__ == "__main__":
    unittest.main()
