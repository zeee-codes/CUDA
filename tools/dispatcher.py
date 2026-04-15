from __future__ import annotations

import json
import re
import shlex
import subprocess
from typing import Callable

from core.models import ToolCall, ToolResult
from tools.filesystem import FileSystemTools
from tools.network import NetworkTools
from tools.safety import SafetyGuard
from tools.system import SystemTools

ConfirmationCallback = Callable[[str], bool]


class ToolDispatcher:
    def __init__(
        self,
        fs_tools: FileSystemTools,
        system_tools: SystemTools,
        network_tools: NetworkTools,
        safety: SafetyGuard,
    ) -> None:
        self._fs = fs_tools
        self._system = system_tools
        self._network = network_tools
        self._safety = safety
        self._handlers: dict[str, Callable[[dict[str, object]], ToolResult]] = {
            "create_file": self._create_file,
            "read_file": self._read_file,
            "delete_file": self._delete_file,
            "list_directory": self._list_directory,
            "run_shell": self._run_shell,
            "launch_app": self._launch_app,
            "open_path": self._open_path,
            "web_search": self._web_search,
            "http_get": self._http_get,
            "open_url": self._open_url,
        }

    def classify_intent(self, user_text: str) -> str:
        text = user_text.lower()
        action_patterns = (
            r"\b(create|write|save)\b.*\bfile\b",
            r"\b(read|show|open)\b.*\bfile\b",
            r"\b(delete|remove)\b.*\bfile\b",
            r"\b(run|execute)\b.*\b(command|script|powershell|terminal)\b",
            r"\blaunch\b.*\b(app|application)\b",
            r"\bopen\b.*\b(folder|directory|explorer)\b",
            r"\b(search|google|lookup|find)\b.*\b(web|internet|online)\b",
            r"\b(open|visit)\b.*\b(url|website|site)\b",
            r"\b(fetch|get)\b.*\b(url|website|web page)\b",
        )
        return "action" if any(re.search(pattern, text) for pattern in action_patterns) else "chat"

    def manifest_for_prompt(self) -> str:
        manifest = [
            {
                "name": "create_file",
                "description": "Create or overwrite a UTF-8 text file in workspace.",
                "arguments": {"path": "string", "content": "string"},
            },
            {
                "name": "read_file",
                "description": "Read a UTF-8 text file in workspace.",
                "arguments": {"path": "string"},
            },
            {
                "name": "delete_file",
                "description": "Delete a file in workspace (confirmation required).",
                "arguments": {"path": "string"},
            },
            {
                "name": "list_directory",
                "description": "List files and subdirectories under a workspace path.",
                "arguments": {"path": "string"},
            },
            {
                "name": "run_shell",
                "description": "Execute a PowerShell command in workspace.",
                "arguments": {"command": "string"},
            },
            {
                "name": "launch_app",
                "description": "Launch a local app executable with optional args.",
                "arguments": {"app": "string", "args": ["string"]},
            },
            {
                "name": "open_path",
                "description": "Open a file or folder in the system file explorer.",
                "arguments": {"path": "string"},
            },
            {
                "name": "web_search",
                "description": "Search the public web and return top results.",
                "arguments": {"query": "string", "max_results": "int"},
            },
            {
                "name": "http_get",
                "description": "Download a web page or API response from a URL.",
                "arguments": {"url": "string", "max_chars": "int"},
            },
            {
                "name": "open_url",
                "description": "Open a URL in the default browser.",
                "arguments": {"url": "string"},
            },
        ]
        return json.dumps(manifest, indent=2)

    def execute(
        self,
        tool_call: ToolCall,
        confirmation_callback: ConfirmationCallback | None = None,
    ) -> ToolResult:
        tool_name = tool_call.name.strip()
        arguments = tool_call.arguments
        handler = self._handlers.get(tool_name)
        if handler is None:
            return ToolResult(
                name=tool_name,
                success=False,
                output=f"Unknown tool: {tool_name}",
            )

        if self._safety.requires_confirmation(tool_name, arguments):
            prompt = (
                f"Confirm action '{tool_name}' with arguments "
                f"{json.dumps(arguments, ensure_ascii=True)}?"
            )
            confirmed = confirmation_callback(prompt) if confirmation_callback else False
            if not confirmed:
                return ToolResult(
                    name=tool_name,
                    success=False,
                    output="Action cancelled by user.",
                )

        try:
            return handler(arguments)
        except (
            ValueError,
            TypeError,
            PermissionError,
            FileNotFoundError,
            NotADirectoryError,
            OSError,
            RuntimeError,
            subprocess.TimeoutExpired,
        ) as exc:
            return ToolResult(name=tool_name, success=False, output=str(exc))

    def _create_file(self, args: dict[str, object]) -> ToolResult:
        path = str(args.get("path", ""))
        content = str(args.get("content", ""))
        return self._fs.create_file(path, content)

    def _read_file(self, args: dict[str, object]) -> ToolResult:
        path = str(args.get("path", ""))
        return self._fs.read_file(path)

    def _delete_file(self, args: dict[str, object]) -> ToolResult:
        path = str(args.get("path", ""))
        return self._fs.delete_file(path)

    def _list_directory(self, args: dict[str, object]) -> ToolResult:
        path = str(args.get("path", "."))
        return self._fs.list_directory(path)

    def _run_shell(self, args: dict[str, object]) -> ToolResult:
        command = str(args.get("command", ""))
        return self._system.run_shell(command)

    def _launch_app(self, args: dict[str, object]) -> ToolResult:
        app = str(args.get("app", ""))
        raw_args = args.get("args", [])
        if isinstance(raw_args, str):
            parsed_args = shlex.split(raw_args, posix=False)
        elif isinstance(raw_args, list):
            parsed_args = [str(item) for item in raw_args]
        else:
            raise ValueError("launch_app args must be a string or list of strings.")
        return self._system.launch_app(app, parsed_args)

    def _open_path(self, args: dict[str, object]) -> ToolResult:
        path = str(args.get("path", ""))
        return self._system.open_path(path)

    def _web_search(self, args: dict[str, object]) -> ToolResult:
        query = str(args.get("query", ""))
        max_results = self._to_int_or_none(args.get("max_results"))
        return self._network.web_search(query=query, max_results=max_results)

    def _http_get(self, args: dict[str, object]) -> ToolResult:
        url = str(args.get("url", ""))
        max_chars = self._to_int_or_default(args.get("max_chars"), 4000)
        return self._network.http_get(url=url, max_chars=max_chars)

    def _open_url(self, args: dict[str, object]) -> ToolResult:
        url = str(args.get("url", ""))
        return self._network.open_url(url=url)

    @staticmethod
    def _to_int_or_none(value: object) -> int | None:
        if value is None:
            return None
        if isinstance(value, int):
            return value
        text = str(value).strip()
        if not text:
            return None
        return int(text)

    @staticmethod
    def _to_int_or_default(value: object, default: int) -> int:
        maybe = ToolDispatcher._to_int_or_none(value)
        return maybe if maybe is not None else default
