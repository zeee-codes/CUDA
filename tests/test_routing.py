from __future__ import annotations

import unittest

from core.routing import route_task


class RoutingTests(unittest.TestCase):
    def test_routes_commands_to_execution_engine(self) -> None:
        decision = route_task("open notepad", command_detected=True)
        self.assertEqual(decision.target, "execution_engine")

    def test_routes_short_prompt_to_small_model(self) -> None:
        decision = route_task("what time is it", command_detected=False)
        self.assertEqual(decision.target, "small_model")

    def test_routes_complex_prompt_to_large_model(self) -> None:
        decision = route_task(
            "Compare architectural tradeoffs and design a scalable system for 1 million users",
            command_detected=False,
        )
        self.assertEqual(decision.target, "large_model")


if __name__ == "__main__":
    unittest.main()
