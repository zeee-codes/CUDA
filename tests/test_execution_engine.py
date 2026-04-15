from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from core.execution import CommandExecutionEngine
from core.intent_parser import ParsedIntent


class ExecutionEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = TemporaryDirectory()
        self.engine = CommandExecutionEngine(Path(self.tmp.name))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    @patch("core.execution.subprocess.Popen")
    @patch.object(CommandExecutionEngine, "_resolve_executable", return_value="notepad.exe")
    def test_open_app_success(self, _resolve_mock, popen_mock) -> None:
        popen_mock.return_value.pid = 1234
        result = self.engine.execute(ParsedIntent(action="open_app", target="notepad"))
        self.assertTrue(result.success)
        self.assertIn("Opening notepad", result.response)

    @patch("core.execution.subprocess.Popen")
    @patch.object(CommandExecutionEngine, "_resolve_executable", return_value="Code.exe")
    def test_open_app_vscode_alias(self, _resolve_mock, popen_mock) -> None:
        popen_mock.return_value.pid = 222
        result = self.engine.execute(ParsedIntent(action="open_app", target="vscode"))
        self.assertTrue(result.success)
        self.assertIn("opening code", result.response.lower())

    @patch("core.execution.subprocess.Popen")
    @patch.object(CommandExecutionEngine, "_resolve_executable", return_value="msedge.exe")
    def test_open_app_edge_alias(self, _resolve_mock, popen_mock) -> None:
        popen_mock.return_value.pid = 333
        result = self.engine.execute(ParsedIntent(action="open_app", target="edge"))
        self.assertTrue(result.success)
        self.assertIn("opening edge", result.response.lower())

    @patch.object(CommandExecutionEngine, "_resolve_named_path", return_value=None)
    @patch.object(CommandExecutionEngine, "_launch_windows_start", return_value=False)
    @patch.object(CommandExecutionEngine, "_resolve_executable", return_value=None)
    def test_open_app_failure_if_missing(self, _resolve_mock, _launch_mock, _named_path_mock) -> None:
        result = self.engine.execute(ParsedIntent(action="open_app", target="unknownapp"))
        self.assertFalse(result.success)
        self.assertIn("trying system search", result.response.lower())

    @patch("core.execution.subprocess.Popen")
    def test_open_path_success(self, popen_mock) -> None:
        path = Path(self.tmp.name) / "notes"
        path.mkdir(parents=True, exist_ok=True)
        popen_mock.return_value.pid = 100
        result = self.engine.execute(ParsedIntent(action="open_path", target=str(path)))
        self.assertTrue(result.success)

    @patch("core.execution.subprocess.Popen")
    def test_open_relative_path_from_workspace(self, popen_mock) -> None:
        note = Path(self.tmp.name) / "notes.txt"
        note.write_text("hello", encoding="utf-8")
        popen_mock.return_value.pid = 101
        result = self.engine.execute(ParsedIntent(action="open_path", target="notes.txt"))
        self.assertTrue(result.success)
        self.assertIn(str(note), result.response)

    @patch("core.execution.subprocess.Popen")
    def test_open_known_folder_alias(self, popen_mock) -> None:
        downloads = Path(self.tmp.name) / "Downloads"
        downloads.mkdir(parents=True, exist_ok=True)
        self.engine._folder_aliases["downloads"] = downloads
        popen_mock.return_value.pid = 11
        result = self.engine.execute(ParsedIntent(action="open_app", target="downloads"))
        self.assertTrue(result.success)

    @patch.object(CommandExecutionEngine, "_resolve_named_path", return_value=None)
    @patch.object(CommandExecutionEngine, "_launch_windows_start", return_value=True)
    @patch.object(CommandExecutionEngine, "_resolve_executable", return_value=None)
    def test_open_app_start_process_fallback(
        self,
        _resolve_mock,
        _launch_mock,
        _named_path_mock,
    ) -> None:
        result = self.engine.execute(ParsedIntent(action="open_app", target="spotify"))
        self.assertTrue(result.success)

    @patch.object(CommandExecutionEngine, "_resolve_named_path", return_value=None)
    @patch.object(CommandExecutionEngine, "_launch_windows_start", return_value=True)
    @patch.object(CommandExecutionEngine, "_resolve_executable", return_value=None)
    def test_open_terminal_alias_uses_fallback(
        self,
        _resolve_mock,
        _launch_mock,
        _named_path_mock,
    ) -> None:
        result = self.engine.execute(ParsedIntent(action="open_app", target="windows terminal"))
        self.assertTrue(result.success)
        self.assertIn("opening terminal", result.response.lower())

    def test_system_query_time(self) -> None:
        result = self.engine.execute(ParsedIntent(action="system_query", target="time"))
        self.assertTrue(result.success)
        self.assertIn("It is", result.response)

    def test_open_url_rejects_non_http_scheme(self) -> None:
        result = self.engine.execute(ParsedIntent(action="open_url", target="ftp://example.com"))
        self.assertFalse(result.success)
        self.assertIn("invalid", result.response.lower())

    @patch("core.execution.subprocess.run")
    def test_close_app_success(self, run_mock) -> None:
        run_mock.return_value.returncode = 0
        run_mock.return_value.stdout = ""
        run_mock.return_value.stderr = ""
        result = self.engine.execute(ParsedIntent(action="close_app", target="edge"))
        self.assertTrue(result.success)
        self.assertIn("closed edge", result.response.lower())

    def test_close_app_unknown_target(self) -> None:
        result = self.engine.execute(ParsedIntent(action="close_app", target="unknownapp"))
        self.assertFalse(result.success)
        self.assertIn("don't know how to close", result.response.lower())


if __name__ == "__main__":
    unittest.main()
