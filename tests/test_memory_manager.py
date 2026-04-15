from __future__ import annotations

from pathlib import Path
import shutil
import unittest

from config import MemoryConfig
from memory.manager import MemoryManager


class MemoryManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._persist_dir = Path(__file__).resolve().parent / "_memory_state_runtime"
        if self._persist_dir.exists():
            shutil.rmtree(self._persist_dir)
        self._persist_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self._persist_dir.exists():
            shutil.rmtree(self._persist_dir)

    def _memory_config(self, **overrides: object) -> MemoryConfig:
        config = MemoryConfig(
            enabled=True,
            persist_dir=self._persist_dir,
            short_term_turns=5,
            workflow_state_limit=3,
            metadata_filename="memory_manager_state.json",
        )
        for key, value in overrides.items():
            setattr(config, key, value)
        return config

    def test_context_block_contract_is_preserved(self) -> None:
        manager = MemoryManager(self._memory_config())
        self.assertEqual(manager.build_context_block("ignored"), "Recent conversation:\nNone")

        manager.remember_turn(
            user_text="Can you explain short-term memory?",
            assistant_text="It stores the most recent conversation turns.",
        )
        block = manager.build_context_block("memory")
        self.assertIn("Recent conversation:", block)
        self.assertIn("User: Can you explain short-term memory?", block)

    def test_relevance_filter_skips_obvious_noise(self) -> None:
        manager = MemoryManager(self._memory_config())
        manager.remember_turn(user_text="ok", assistant_text="okay")
        manager.remember_turn(user_text="thanks", assistant_text="you are welcome")
        manager.remember_turn(
            user_text="Summarize layered memory behavior for continuation.",
            assistant_text="Layered memory tracks short-term turns and workflow metadata.",
        )
        turns = manager.recent_turns()
        self.assertEqual(len(turns), 1)
        self.assertEqual(
            turns[0].user_text,
            "Summarize layered memory behavior for continuation.",
        )

    def test_relevance_filter_can_be_disabled(self) -> None:
        manager = MemoryManager(self._memory_config(relevance_filter_enabled=False))
        manager.remember_turn(user_text="ok", assistant_text="okay")
        self.assertEqual(len(manager.recent_turns()), 1)

    def test_retrieve_returns_similarity_matches(self) -> None:
        manager = MemoryManager(self._memory_config())
        manager.remember_turn(
            user_text="search latest AI chip updates",
            assistant_text="Here are current AI chip headlines.",
        )
        manager.remember_turn(
            user_text="open vscode",
            assistant_text="Opening code.",
        )
        matches = manager.retrieve("latest ai news", top_k=2)
        self.assertTrue(matches)
        self.assertIn("ai", matches[0].user_text.lower())

    def test_retrieve_returns_empty_without_match(self) -> None:
        manager = MemoryManager(self._memory_config())
        manager.remember_turn(
            user_text="open notepad",
            assistant_text="Opening notepad.",
        )
        matches = manager.retrieve("weather in paris", top_k=2)
        self.assertEqual(matches, [])

    def test_session_and_task_context_persist_for_continuation(self) -> None:
        manager = MemoryManager(self._memory_config(workflow_state_limit=2))
        manager.set_active_session_context(
            session_id="session-7",
            active_task="v5-memory-layers",
            active_topic="memory",
            metadata={"route": "continue-task"},
        )
        manager.set_last_active_task_context(
            task="v5-memory-layers",
            topic="memory",
            session_id="session-7",
            metadata={"status": "in_progress"},
        )
        manager.add_workflow_state(
            "analysis",
            status="done",
            details={"file": "memory/manager.py"},
        )
        manager.add_workflow_state(
            "tests",
            status="running",
            details={"suite": "memory"},
        )
        manager.add_workflow_state(
            "tests",
            status="done",
            details={"suite": "full"},
        )

        restarted = MemoryManager(self._memory_config(workflow_state_limit=2))
        active_context = restarted.get_active_session_context()
        self.assertEqual(active_context.get("active_task"), "v5-memory-layers")

        persisted_task = restarted.get_last_active_task_context()
        self.assertIsNotNone(persisted_task)
        assert persisted_task is not None
        self.assertEqual(persisted_task.get("task"), "v5-memory-layers")

        workflow = restarted.get_recent_workflow_state()
        self.assertEqual(len(workflow), 2)
        self.assertEqual(workflow[0].get("status"), "running")
        self.assertEqual(workflow[1].get("status"), "done")
        self.assertEqual(len(restarted.get_recent_workflow_state(limit=1)), 1)


if __name__ == "__main__":
    unittest.main()
