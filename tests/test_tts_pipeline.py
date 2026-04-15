from __future__ import annotations

import unittest

from tts.pipeline import (
    apply_prosody,
    build_voice_plan,
    detect_emotion,
    inject_variation,
    prepare_text,
)


class TTSPipelineTests(unittest.TestCase):
    def test_prepare_text_expands_sentence_periods(self) -> None:
        text = "Opening Notepad. It is ready."
        self.assertEqual(prepare_text(text), "Opening Notepad... It is ready...")

    def test_detect_emotion_marks_question(self) -> None:
        self.assertEqual(detect_emotion("What time is it?", {}), "question")

    def test_detect_emotion_marks_confirmation_as_calm(self) -> None:
        self.assertEqual(detect_emotion("Notepad is ready and completed.", {}), "calm")

    def test_detect_emotion_respects_requested_mode(self) -> None:
        self.assertEqual(
            detect_emotion("All systems normal.", {"mode": "alert"}),
            "alert",
        )

    def test_inject_variation_can_add_subtle_prefix(self) -> None:
        text = "Opening Notepad now"
        varied = text
        for seed in range(0, 512):
            candidate = inject_variation(
                text,
                "assistant",
                enabled=True,
                signature_seed=seed,
            )
            if candidate != text:
                varied = candidate
                break
        self.assertNotEqual(varied, text)
        self.assertIn("opening", varied.lower())

    def test_apply_prosody_produces_timed_chunks(self) -> None:
        chunks = apply_prosody(
            "Sure... opening Notepad, launching now...",
            "assistant",
            base_rate=185,
            rate_jitter=8,
            sentence_pause_seconds=0.2,
            comma_pause_seconds=0.1,
        )
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all(chunk.pause_after > 0 for chunk in chunks))
        self.assertTrue(all(165 <= chunk.rate <= 220 for chunk in chunks))

    def test_build_voice_plan_includes_mode_and_chunks(self) -> None:
        plan = build_voice_plan(
            "System check complete.",
            requested_mode="calm",
            chunk_max_chars=120,
            variation_enabled=True,
            variation_seed=33,
            base_rate=185,
            rate_jitter=6,
            sentence_pause_seconds=0.2,
            comma_pause_seconds=0.1,
        )
        self.assertIn(plan.mode, {"calm", "assistant"})
        self.assertGreaterEqual(len(plan.chunks), 1)


if __name__ == "__main__":
    unittest.main()
