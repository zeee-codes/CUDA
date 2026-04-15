from __future__ import annotations

import unittest

from audio.wake_utils import detect_wake_and_command, normalize_aliases


class WakeUtilsTests(unittest.TestCase):
    def test_detect_wake_phrase_only(self) -> None:
        activated, command = detect_wake_and_command(
            transcript="Okay, CUDA",
            aliases=("ok CUDA", "hey CUDA"),
        )
        self.assertTrue(activated)
        self.assertIsNone(command)

    def test_detect_inline_command(self) -> None:
        activated, command = detect_wake_and_command(
            transcript="ok CUDA open notepad",
            aliases=("ok CUDA",),
        )
        self.assertTrue(activated)
        self.assertEqual(command, "open notepad")

    def test_no_wake_match(self) -> None:
        activated, command = detect_wake_and_command(
            transcript="what time is it",
            aliases=("ok CUDA",),
        )
        self.assertFalse(activated)
        self.assertIsNone(command)

    def test_alias_normalization(self) -> None:
        normalized = normalize_aliases([" Ok CUDA ", "ok CUDA", "HEY CUDA"])
        self.assertEqual(normalized, ("ok cuda", "hey cuda"))


if __name__ == "__main__":
    unittest.main()


