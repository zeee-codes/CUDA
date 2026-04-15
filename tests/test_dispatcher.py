from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from config import ToolConfig
from core.models import ToolCall
from tools.dispatcher import ToolDispatcher
from tools.filesystem import FileSystemTools
from tools.network import NetworkTools
from tools.safety import SafetyGuard
from tools.system import SystemTools


class ToolDispatcherTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        cfg = ToolConfig(
            workspace_root=Path(self._tmp.name),
            shell_timeout_seconds=10,
            read_max_chars=4000,
        )
        self.dispatcher = ToolDispatcher(
            fs_tools=FileSystemTools(cfg),
            system_tools=SystemTools(cfg),
            network_tools=NetworkTools(cfg),
            safety=SafetyGuard(),
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_create_and_read_file(self) -> None:
        created = self.dispatcher.execute(
            ToolCall(
                name="create_file",
                arguments={"path": "notes.txt", "content": "CUDA online"},
            )
        )
        self.assertTrue(created.success)

        read = self.dispatcher.execute(
            ToolCall(name="read_file", arguments={"path": "notes.txt"})
        )
        self.assertTrue(read.success)
        self.assertIn("CUDA online", read.output)

    def test_delete_file_requires_confirmation(self) -> None:
        self.dispatcher.execute(
            ToolCall(name="create_file", arguments={"path": "tmp.txt", "content": "x"})
        )
        cancelled = self.dispatcher.execute(
            ToolCall(name="delete_file", arguments={"path": "tmp.txt"})
        )
        self.assertFalse(cancelled.success)

        deleted = self.dispatcher.execute(
            ToolCall(name="delete_file", arguments={"path": "tmp.txt"}),
            confirmation_callback=lambda _prompt: True,
        )
        self.assertTrue(deleted.success)

    def test_intent_classification(self) -> None:
        self.assertEqual(self.dispatcher.classify_intent("Create a file named todo"), "action")
        self.assertEqual(self.dispatcher.classify_intent("Search web for latest Python release"), "action")
        self.assertEqual(self.dispatcher.classify_intent("Explain what retrieval augmented generation is"), "chat")


if __name__ == "__main__":
    unittest.main()


