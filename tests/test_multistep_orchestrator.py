from __future__ import annotations

import unittest

from core.multistep import MultiStepOrchestrator, WorkflowStep


class MultiStepOrchestratorTests(unittest.TestCase):
    @staticmethod
    def _classify_step(step_text: str) -> tuple[str, str]:
        if step_text.startswith("open "):
            return "action", "COMMAND"
        if step_text.startswith("search ") or "web" in step_text:
            return "web", "BIG_LLM"
        return "chat", "SMALL_LLM"

    def setUp(self) -> None:
        self.orchestrator = MultiStepOrchestrator(classify_step=self._classify_step)

    def test_split_chain_multiple_connectors(self) -> None:
        parts = self.orchestrator.split_chain(
            "open chrome and then search web for ai news then open notepad"
        )
        self.assertEqual(parts, ["open chrome", "search web for ai news", "open notepad"])

    def test_split_chain_trailing_connector_is_ignored(self) -> None:
        parts = self.orchestrator.split_chain("open chrome and then ")
        self.assertEqual(parts, ["open chrome"])

    def test_execute_stops_after_first_failed_step(self) -> None:
        executed: list[str] = []

        def execute_step(step: WorkflowStep) -> tuple[bool, str]:
            executed.append(step.text)
            if step.text == "open notepad":
                return False, "I couldn't open notepad."
            return True, f"Completed: {step.text}"

        result = self.orchestrator.execute(
            "open chrome and then open notepad and then open calculator",
            execute_step=execute_step,
        )

        self.assertTrue(result.plan.is_multistep)
        self.assertEqual(len(result.plan.steps), 3)
        self.assertEqual(executed, ["open chrome", "open notepad"])
        self.assertEqual(result.summary.successful_steps, 1)
        self.assertEqual(result.summary.total_steps, 3)
        self.assertEqual(result.summary.failed_step_index, 2)
        self.assertIn("Completed 1/3 steps.", result.response)
        self.assertIn("Stopped at step 2.", result.response)


if __name__ == "__main__":
    unittest.main()

