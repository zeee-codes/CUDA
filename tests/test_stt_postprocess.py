from __future__ import annotations

import unittest

from stt.engine import FasterWhisperSTT


class STTPostprocessTests(unittest.TestCase):
    def test_postprocess_normalizes_text(self) -> None:
        text = "Open, Note-Pad!!!   PLEASE."
        cleaned = FasterWhisperSTT._post_process(text)
        self.assertEqual(cleaned, "open note-pad please.")

    def test_noise_heuristic_flags_filler(self) -> None:
        self.assertTrue(FasterWhisperSTT._looks_like_noise("um"))

    def test_postprocess_strips_leading_fillers(self) -> None:
        cleaned = FasterWhisperSTT._post_process("okay um open crome")
        self.assertEqual(cleaned, "open chrome")

    def test_postprocess_corrects_common_mishear(self) -> None:
        cleaned = FasterWhisperSTT._post_process("please open note bad")
        self.assertEqual(cleaned, "please open notepad")

    def test_confidence_mapping_is_bounded(self) -> None:
        value = FasterWhisperSTT._confidence_from_avg_logprob(-0.5)
        self.assertGreaterEqual(value, 0.0)
        self.assertLessEqual(value, 1.0)


if __name__ == "__main__":
    unittest.main()
