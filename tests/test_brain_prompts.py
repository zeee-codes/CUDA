from __future__ import annotations

import unittest

from llm.brain import CHAT_PROMPT, TOOL_RESPONSE_PROMPT


class BrainPromptContractTests(unittest.TestCase):
    def test_chat_prompt_requires_informative_knowledge_answers(self) -> None:
        self.assertIn("3 to 6", CHAT_PROMPT)

    def test_chat_prompt_sets_default_tone(self) -> None:
        self.assertIn("calm, confident", CHAT_PROMPT.lower())

    def test_chat_prompt_limits_humor(self) -> None:
        self.assertIn("light humor", CHAT_PROMPT.lower())
        self.assertIn("serious", CHAT_PROMPT.lower())

    def test_tool_prompt_keeps_acknowledgements_brief(self) -> None:
        lowered = TOOL_RESPONSE_PROMPT.lower()
        self.assertIn("brief", lowered)
        self.assertIn("calm, confident", lowered)


if __name__ == "__main__":
    unittest.main()
