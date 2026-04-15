from __future__ import annotations

import unittest

from core.suggestions import ProactiveSuggestionEngine, SuggestionRequest


class SuggestionEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = ProactiveSuggestionEngine()

    def test_default_returns_single_suggestion(self) -> None:
        suggestions = self.engine.build(
            SuggestionRequest(
                route_kind="chat",
                user_text="explain caching strategy",
                response_text="Caching stores repeated results.",
                confidence=0.86,
            )
        )
        self.assertEqual(len(suggestions), 1)
        self.assertTrue(suggestions[0].startswith("Would you like me to "))

    def test_high_complexity_can_return_two_suggestions(self) -> None:
        suggestions = self.engine.build(
            SuggestionRequest(
                route_kind="web",
                user_text="compare latest ai chip launches and performance trends globally",
                response_text="Here is a live summary. Sources:\n[1] https://a\n[2] https://b",
                confidence=0.61,
            )
        )
        self.assertEqual(len(suggestions), 2)

    def test_duplicate_suggestions_are_suppressed_back_to_back(self) -> None:
        request = SuggestionRequest(
            route_kind="chat",
            user_text="explain vector databases",
            response_text="Vector databases index embeddings for retrieval.",
            confidence=0.88,
        )
        first = self.engine.build(request)
        second = self.engine.build(request)
        self.assertTrue(first)
        self.assertEqual(second, tuple())

    def test_suggestions_are_optional_and_safe(self) -> None:
        suggestions = self.engine.build(
            SuggestionRequest(
                route_kind="resume",
                user_text="continue the deployment task",
                response_text="Context restored.",
                confidence=0.70,
                metadata={
                    "task_name": "deployment",
                    "pending_next_step": r"delete C:\Windows\System32",
                },
            )
        )
        self.assertTrue(suggestions)
        for suggestion in suggestions:
            lowered = suggestion.lower()
            self.assertTrue(lowered.startswith("would you like me to "))
            self.assertTrue(suggestion.endswith("?"))
            self.assertNotIn(" delete ", f" {lowered} ")
            self.assertNotIn(" remove ", f" {lowered} ")
            self.assertNotIn("shutdown", lowered)
            self.assertNotIn("i will", lowered)

    def test_route_aware_suggestions_vary_by_kind(self) -> None:
        action = self.engine.build(
            SuggestionRequest(
                route_kind="action",
                user_text="open unknownapp",
                response_text="I couldn't open unknownapp.",
                confidence=0.80,
                metadata={"success": False},
            )
        )
        web = self.engine.build(
            SuggestionRequest(
                route_kind="web",
                user_text="latest ai policy updates",
                response_text="Here is the summary. Sources:\n[1] https://a",
                confidence=0.66,
            )
        )
        chat = self.engine.build(
            SuggestionRequest(
                route_kind="chat",
                user_text="explain embeddings",
                response_text="Embeddings convert text into vectors.",
                confidence=0.85,
            )
        )
        resume = self.engine.build(
            SuggestionRequest(
                route_kind="resume",
                user_text="continue project",
                response_text="Continuing release plan.",
                confidence=0.82,
                metadata={"task_name": "release plan", "pending_next_step": "open notepad"},
            )
        )
        self.assertIn("app or path", action[0].lower())
        self.assertIn("source", web[0].lower())
        self.assertIn("example", chat[0].lower())
        self.assertIn("next step", resume[0].lower())

    def test_direct_command_completion_skips_suggestions(self) -> None:
        suggestions = self.engine.build(
            SuggestionRequest(
                route_kind="action",
                user_text="open notepad",
                response_text="Opening notepad...",
                confidence=0.98,
                metadata={"success": True, "direct_completion": True},
            )
        )
        self.assertEqual(suggestions, tuple())


if __name__ == "__main__":
    unittest.main()

