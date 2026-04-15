from __future__ import annotations

import re
import unittest

from core.speech_style import CUDA_style


def _sentence_count(text: str) -> int:
    normalized = text.replace("...", ". ")
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", normalized) if part.strip()]
    return len(sentences)


class SpeechStyleTests(unittest.TestCase):
    def test_style_adds_pacing(self) -> None:
        styled = CUDA_style("Notepad is open.")
        self.assertIn("...", styled)

    def test_style_replaces_uncertainty_phrase(self) -> None:
        styled = CUDA_style("I don't know.")
        self.assertNotIn("I don't know", styled)

    def test_style_enforces_concise_acknowledgement(self) -> None:
        styled = CUDA_style(
            "Notepad is open. I have also prepared extra background details.",
            concise=True,
        )
        self.assertLessEqual(_sentence_count(styled), 1)

    def test_style_enforces_knowledge_sentence_window(self) -> None:
        styled = CUDA_style(
            "Artificial intelligence is used across many products.",
            min_sentences=3,
            max_sentences=6,
        )
        self.assertGreaterEqual(_sentence_count(styled), 3)
        self.assertLessEqual(_sentence_count(styled), 6)

    def test_style_strips_humor_when_not_allowed(self) -> None:
        styled = CUDA_style("Sure lol, done 😂.", allow_humor=False)
        self.assertNotIn("lol", styled.lower())
        self.assertNotIn("😂", styled)


if __name__ == "__main__":
    unittest.main()

