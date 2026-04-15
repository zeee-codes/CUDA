from __future__ import annotations

import unittest

from core.intent_parser import IntentParser


class IntentParserTests(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = IntentParser()

    def test_open_app_alias(self) -> None:
        parsed = self.parser.parse("launch note pad")
        self.assertEqual(parsed.action, "open_app")
        self.assertEqual(parsed.target, "notepad")

    def test_open_path_detection(self) -> None:
        parsed = self.parser.parse(r"open C:\Users")
        self.assertEqual(parsed.action, "open_path")
        self.assertEqual(parsed.target, r"c:\users")

    def test_open_file_prefix_forces_path(self) -> None:
        parsed = self.parser.parse("open file report.txt")
        self.assertEqual(parsed.action, "open_path")
        self.assertEqual(parsed.target, "report.txt")

    def test_open_bare_domain_is_url(self) -> None:
        parsed = self.parser.parse("open github.com")
        self.assertEqual(parsed.action, "open_url")
        self.assertEqual(parsed.target, "https://github.com")

    def test_system_query_detection(self) -> None:
        parsed = self.parser.parse("what time is it")
        self.assertEqual(parsed.action, "system_query")
        self.assertEqual(parsed.target, "time")

    def test_conversational_run_through_is_chat(self) -> None:
        parsed = self.parser.parse("run through quantum mechanics")
        self.assertEqual(parsed.action, "chat")

    def test_chat_fallback(self) -> None:
        parsed = self.parser.parse("explain quantum computing")
        self.assertEqual(parsed.action, "chat")


if __name__ == "__main__":
    unittest.main()
