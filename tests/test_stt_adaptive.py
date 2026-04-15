from __future__ import annotations

import unittest

import numpy as np

from config import STTConfig
from stt.engine import FasterWhisperSTT


class _FakeSegment:
    def __init__(
        self,
        *,
        text: str,
        avg_logprob: float = -0.2,
        no_speech_prob: float = 0.1,
    ) -> None:
        self.text = text
        self.avg_logprob = avg_logprob
        self.no_speech_prob = no_speech_prob


class _FakeModel:
    def __init__(self, responses: list[dict[str, float | str] | Exception]) -> None:
        self._responses = responses
        self._calls = 0

    def transcribe(self, *_args, **_kwargs):
        if not self._responses:
            return [], None
        index = min(self._calls, len(self._responses) - 1)
        response = self._responses[index]
        self._calls += 1
        if isinstance(response, Exception):
            raise response
        segment = _FakeSegment(
            text=str(response.get("text", "")),
            avg_logprob=float(response.get("avg_logprob", -0.2)),
            no_speech_prob=float(response.get("no_speech_prob", 0.1)),
        )
        return [segment], None


class _TestableFasterWhisperSTT(FasterWhisperSTT):
    def __init__(self, config: STTConfig, models: dict[str, _FakeModel | Exception]) -> None:
        super().__init__(config)
        self._models_for_test = models
        self.created_models: list[str] = []

    def _create_model_instance(self, model_size: str):
        self.created_models.append(model_size)
        model = self._models_for_test[model_size]
        if isinstance(model, Exception):
            raise model
        return model


class AdaptiveSTTTests(unittest.TestCase):
    @staticmethod
    def _sample_pcm() -> bytes:
        pcm16 = (np.ones(320, dtype=np.float32) * 0.2 * 32767.0).astype(np.int16)
        return pcm16.tobytes()

    def test_escalates_to_accuracy_model_on_low_confidence(self) -> None:
        stt = _TestableFasterWhisperSTT(
            STTConfig(),
            models={
                "small.en": _FakeModel(
                    [
                        {
                            "text": "open crome",
                            "avg_logprob": -2.0,
                            "no_speech_prob": 0.1,
                        }
                    ]
                ),
                "medium.en": _FakeModel(
                    [
                        {
                            "text": "open chrome",
                            "avg_logprob": -0.2,
                            "no_speech_prob": 0.05,
                        }
                    ]
                ),
            },
        )

        result = stt.transcribe_with_meta(self._sample_pcm(), partial=False)

        self.assertEqual(result.text, "open chrome")
        self.assertEqual(stt.created_models, ["small.en", "medium.en"])

    def test_falls_back_when_accuracy_model_unavailable(self) -> None:
        stt = _TestableFasterWhisperSTT(
            STTConfig(),
            models={
                "small.en": _FakeModel(
                    [
                        {
                            "text": "open chrome",
                            "avg_logprob": -0.1,
                            "no_speech_prob": 0.95,
                        }
                    ]
                ),
                "medium.en": RuntimeError("missing medium.en"),
            },
        )

        first = stt.transcribe_with_meta(self._sample_pcm(), partial=False)
        second = stt.transcribe_with_meta(self._sample_pcm(), partial=False)

        self.assertEqual(first.text, "open chrome")
        self.assertEqual(second.text, "open chrome")
        self.assertEqual(stt.created_models.count("small.en"), 1)
        self.assertEqual(stt.created_models.count("medium.en"), 1)

    def test_uses_accuracy_model_when_primary_pass_errors(self) -> None:
        stt = _TestableFasterWhisperSTT(
            STTConfig(),
            models={
                "small.en": _FakeModel([RuntimeError("primary decode failed")]),
                "medium.en": _FakeModel(
                    [
                        {
                            "text": "open notepad",
                            "avg_logprob": -0.2,
                            "no_speech_prob": 0.05,
                        }
                    ]
                ),
            },
        )

        result = stt.transcribe_with_meta(self._sample_pcm(), partial=False)

        self.assertEqual(result.text, "open notepad")
        self.assertEqual(stt.created_models, ["small.en", "medium.en"])

    def test_partial_transcription_skips_accuracy_pass(self) -> None:
        stt = _TestableFasterWhisperSTT(
            STTConfig(),
            models={
                "small.en": _FakeModel(
                    [
                        {
                            "text": "open chrome",
                            "avg_logprob": -2.0,
                            "no_speech_prob": 0.1,
                        }
                    ]
                ),
                "medium.en": _FakeModel(
                    [
                        {
                            "text": "should not be used",
                            "avg_logprob": -0.1,
                            "no_speech_prob": 0.1,
                        }
                    ]
                ),
            },
        )

        result = stt.transcribe_with_meta(self._sample_pcm(), partial=True)

        self.assertEqual(result.text, "open chrome")
        self.assertTrue(result.is_partial)
        self.assertEqual(stt.created_models, ["small.en"])


if __name__ == "__main__":
    unittest.main()
