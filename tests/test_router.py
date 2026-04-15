from __future__ import annotations

import unittest

from core.router import classify_query, route


class RouterTests(unittest.TestCase):
    def test_command_route(self) -> None:
        self.assertEqual(route("open chrome"), "COMMAND")

    def test_command_route_with_filler_words(self) -> None:
        self.assertEqual(route("CUDA, could you please launch notepad for me"), "COMMAND")

    def test_command_route_for_date_variant(self) -> None:
        self.assertEqual(route("start edge"), "COMMAND")

    def test_small_llm_route(self) -> None:
        self.assertEqual(route("tell me a short joke"), "SMALL_LLM")

    def test_non_command_run_through_routes_big_llm(self) -> None:
        self.assertEqual(route("walk me through quantum mechanics"), "BIG_LLM")

    def test_big_llm_route(self) -> None:
        self.assertEqual(route("explain quantum physics"), "BIG_LLM")

    def test_classify_query_web(self) -> None:
        decision = classify_query("what is happening in the world today")
        self.assertEqual(decision.kind, "web")
        self.assertEqual(decision.route_label, "BIG_LLM")

    def test_classify_query_multi_step(self) -> None:
        decision = classify_query("open chrome and then search web for ai news")
        self.assertEqual(decision.kind, "execution")

    def test_classify_query_execution(self) -> None:
        decision = classify_query("open vscode")
        self.assertEqual(decision.kind, "execution")
        self.assertEqual(decision.route_label, "COMMAND")

    def test_classify_query_memory(self) -> None:
        decision = classify_query("what were we discussing")
        self.assertEqual(decision.kind, "memory")
        self.assertEqual(decision.route_label, "SMALL_LLM")

    def test_classify_query_web_knowledge_prompt(self) -> None:
        decision = classify_query("who is satya nadella")
        self.assertEqual(decision.kind, "web")
        self.assertEqual(decision.route_label, "BIG_LLM")


if __name__ == "__main__":
    unittest.main()

