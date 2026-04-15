from __future__ import annotations

import unittest

from core.command_normalization import normalize_command


class CommandNormalizationTests(unittest.TestCase):
    def test_notepad_aliases(self) -> None:
        self.assertEqual(normalize_command("open node pad"), "open notepad")
        self.assertEqual(normalize_command("open note pad"), "open notepad")
        self.assertEqual(normalize_command("open note bad"), "open notepad")

    def test_chrome_correction(self) -> None:
        self.assertEqual(normalize_command("open chromee"), "open chrome")
        self.assertEqual(normalize_command("open crome"), "open chrome")

    def test_filler_cleanup_and_standardization(self) -> None:
        self.assertEqual(
            normalize_command("CUDA, could you please launch notepad for me"),
            "open notepad",
        )
        self.assertEqual(
            normalize_command("and soo lets do open note pad"),
            "open notepad",
        )
        self.assertEqual(
            normalize_command("ok can we launch crome"),
            "open chrome",
        )


if __name__ == "__main__":
    unittest.main()

