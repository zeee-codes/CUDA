from __future__ import annotations

import re
import unittest

from core.response_engine import ResponseEngine


def _sentence_count(text: str) -> int:
    normalized = text.replace("...", ". ")
    return len([part for part in re.split(r"(?<=[.!?])\s+", normalized) if part.strip()])


class ResponseEngineTests(unittest.TestCase):
    def test_respond_updates_ui_and_speaker(self) -> None:
        seen_ui: list[str] = []
        seen_voice: list[tuple[str, str]] = []

        engine = ResponseEngine(
            update_ui=seen_ui.append,
            speak_async=lambda text, mode: seen_voice.append((text, mode)),
        )
        output = engine.respond("Notepad is open.", mode="confident", speak=True)
        self.assertTrue(seen_ui)
        self.assertTrue(seen_voice)
        self.assertEqual(output, seen_ui[-1])

    def test_command_route_enforces_concise_acknowledgement(self) -> None:
        engine = ResponseEngine(update_ui=lambda _text: None)
        styled = engine.style(
            "Done. I can also explain every low-level implementation detail if needed.",
            mode="focused",
            route_label="COMMAND",
        )
        self.assertLessEqual(_sentence_count(styled), 1)

    def test_knowledge_route_enforces_informative_length(self) -> None:
        engine = ResponseEngine(update_ui=lambda _text: None)
        styled = engine.style(
            "Vector databases speed up semantic retrieval.",
            mode="friendly",
            route_label="SMALL_LLM",
        )
        self.assertGreaterEqual(_sentence_count(styled), 3)
        self.assertLessEqual(_sentence_count(styled), 6)

    def test_streaming_preview_skips_sentence_padding(self) -> None:
        engine = ResponseEngine(update_ui=lambda _text: None)
        styled = engine.style(
            "Caching reduces repeated computation.",
            mode="friendly",
            route_label="BIG_LLM",
            finalize=False,
        )
        self.assertLessEqual(_sentence_count(styled), 1)


if __name__ == "__main__":
    unittest.main()
