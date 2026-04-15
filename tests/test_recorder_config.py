from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from audio.recorder import CommandRecorder
from config import AudioConfig


class RecorderConfigTests(unittest.TestCase):
    def test_recorder_uses_extended_listening_window(self) -> None:
        with TemporaryDirectory() as tmp:
            recorder = CommandRecorder(
                AudioConfig(),
                debug_wav_path=Path(tmp) / "last_command.wav",
            )
        self.assertGreaterEqual(recorder.config.silence_seconds, 1.5)
        self.assertEqual(recorder.config.min_record_seconds, 2.0)
        self.assertEqual(recorder.config.max_duration_seconds, 7.0)


if __name__ == "__main__":
    unittest.main()

