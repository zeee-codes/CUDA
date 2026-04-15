from __future__ import annotations

from pathlib import Path
import subprocess

from config import ToolConfig
from core.models import ToolResult


class SystemTools:
    def __init__(self, config: ToolConfig) -> None:
        self.workspace_root = config.workspace_root.resolve()
        self.shell_timeout_seconds = config.shell_timeout_seconds

    def run_shell(self, command: str) -> ToolResult:
        if not command.strip():
            raise ValueError("Command cannot be empty.")

        completed = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
            cwd=str(self.workspace_root),
            capture_output=True,
            text=True,
            timeout=self.shell_timeout_seconds,
            check=False,
        )
        stdout = completed.stdout.strip()
        stderr = completed.stderr.strip()
        combined = "\n".join(part for part in (stdout, stderr) if part) or "(no output)"
        return ToolResult(
            name="run_shell",
            success=completed.returncode == 0,
            output=combined,
            data={"return_code": completed.returncode},
        )

    def launch_app(self, app: str, args: list[str] | None = None) -> ToolResult:
        if not app.strip():
            raise ValueError("Application path or name cannot be empty.")
        launch_args = args or []
        process = subprocess.Popen(  # noqa: S603
            [app, *launch_args],
            cwd=str(self.workspace_root),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return ToolResult(
            name="launch_app",
            success=True,
            output=f"Launched '{app}' (pid={process.pid}).",
            data={"app": app, "pid": process.pid, "args": launch_args},
        )

    def open_path(self, path_text: str) -> ToolResult:
        path = Path(path_text).expanduser()
        if not path.is_absolute():
            path = (self.workspace_root / path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Path does not exist: {path}")
        process = subprocess.Popen(  # noqa: S603
            ["explorer", str(path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return ToolResult(
            name="open_path",
            success=True,
            output=f"Opened path in Explorer: {path}",
            data={"path": str(path), "pid": process.pid},
        )

