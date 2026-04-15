from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import os
import platform
import shutil
import subprocess

from core.intent_parser import ParsedIntent


@dataclass(slots=True)
class ExecutionResult:
    success: bool
    response: str
    action: str
    target: str | None = None
    error: str | None = None


class CommandExecutionEngine:
    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root.resolve()
        home = Path.home()
        local_app_data_text = os.getenv("LOCALAPPDATA", "").strip()
        code_candidates: list[str] = ["code", "Code.exe"]
        if local_app_data_text:
            local_app_data = Path(local_app_data_text)
            code_candidates.append(str(local_app_data / "Programs" / "Microsoft VS Code" / "Code.exe"))
        code_candidates.extend(
            (
                str(Path(r"C:\Program Files\Microsoft VS Code\Code.exe")),
                str(Path(r"C:\Program Files (x86)\Microsoft VS Code\Code.exe")),
            )
        )
        self._app_launch_map: dict[str, str] = {
            "notepad": "notepad.exe",
            "chrome": "chrome.exe",
            "edge": "msedge.exe",
            "explorer": "explorer.exe",
            "word": "winword.exe",
            "excel": "excel.exe",
            "vs code": "code",
            "vscode": "code",
            "visual studio code": "code",
            "code": "code",
            "terminal": "wt.exe",
            "windows terminal": "wt.exe",
            "powershell": "pwsh.exe",
            "calculator": "calc",
            "calc": "calc",
            "cmd": "cmd",
            "command prompt": "cmd",
            "browser": "chrome.exe",
        }
        self._app_probe_candidates: dict[str, tuple[str, ...]] = {
            "code": tuple(code_candidates),
            "chrome": (
                "chrome.exe",
                str(Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")),
                str(Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe")),
            ),
            "edge": (
                "msedge.exe",
                str(Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")),
                str(Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")),
            ),
            "terminal": ("wt.exe", "cmd.exe", "powershell.exe"),
            "powershell": ("pwsh.exe", "powershell.exe"),
            "cmd": ("cmd.exe",),
            "explorer": ("explorer.exe",),
            "notepad": ("notepad.exe",),
        }
        self._app_aliases: dict[str, str] = {
            "visual studio code": "code",
            "vs code": "code",
            "vscode": "code",
            "ms edge": "edge",
            "microsoft edge": "edge",
            "edge browser": "edge",
            "windows terminal": "terminal",
            "terminal": "terminal",
            "command prompt": "cmd",
            "file explorer": "explorer",
            "windows explorer": "explorer",
            "browser": "chrome",
        }
        self._folder_aliases: dict[str, Path] = {
            "desktop": home / "Desktop",
            "downloads": home / "Downloads",
            "documents": home / "Documents",
            "music": home / "Music",
            "pictures": home / "Pictures",
            "videos": home / "Videos",
            "home": home,
            "user folder": home,
        }
        self._app_close_map: dict[str, str] = {
            "chrome": "chrome.exe",
            "edge": "msedge.exe",
            "code": "Code.exe",
            "terminal": "wt.exe",
            "explorer": "explorer.exe",
            "notepad": "notepad.exe",
        }

    def execute(self, intent: ParsedIntent) -> ExecutionResult:
        if intent.action == "open_app":
            return self._open_app(intent.target or "")
        if intent.action == "close_app":
            return self._close_app(intent.target or "")
        if intent.action == "open_path":
            return self._open_path(intent.target or "")
        if intent.action == "open_url":
            return self._open_url(intent.target or "")
        if intent.action == "system_query":
            return self._system_query(intent.target or "")
        return ExecutionResult(
            success=False,
            response="I understood that as conversation, not an executable command.",
            action=intent.action,
            target=intent.target,
            error="unsupported intent",
        )

    def _open_app(self, app_name: str) -> ExecutionResult:
        canonical = self._canonicalize_app_name(app_name)
        if canonical in self._folder_aliases:
            return self._open_path(str(self._folder_aliases[canonical]))
        if not canonical:
            return ExecutionResult(
                success=False,
                response="I need an app name to open.",
                action="open_app",
                target=app_name,
                error="missing app name",
            )

        mapped_target = self._app_launch_map.get(canonical)
        direct_candidates: list[str] = []
        if mapped_target:
            direct_candidates.append(mapped_target)
        probe_candidates = self._app_probe_candidates.get(canonical)
        if probe_candidates is not None:
            direct_candidates.extend(probe_candidates)
        direct_candidates.extend((canonical, f"{canonical}.exe"))

        seen_direct: set[str] = set()
        for target in direct_candidates:
            if target in seen_direct:
                continue
            seen_direct.add(target)
            if self._launch_direct_target(target):
                return ExecutionResult(
                    success=True,
                    response=f"Opening {canonical}...",
                    action="open_app",
                    target=canonical,
                    error=None,
                )

        named_path = self._resolve_named_path(canonical)
        if named_path is not None:
            return self._open_path(str(named_path))

        search_targets: list[str] = []
        if mapped_target:
            search_targets.append(mapped_target)
        search_targets.append(canonical)
        seen_search: set[str] = set()
        for target in search_targets:
            if target in seen_search:
                continue
            seen_search.add(target)
            if self._launch_windows_start(target):
                return ExecutionResult(
                    success=True,
                    response=f"Trying system search... Opening {canonical}...",
                    action="open_app",
                    target=canonical,
                    error=None,
                )

        return ExecutionResult(
            success=False,
            response=f"Trying system search... I couldn't open {canonical}.",
            action="open_app",
            target=canonical,
            error="launch failed",
        )

    def _close_app(self, app_name: str) -> ExecutionResult:
        canonical = self._canonicalize_app_name(app_name)
        process_name = self._app_close_map.get(canonical)
        if not process_name:
            return ExecutionResult(
                success=False,
                response=f"I don't know how to close {canonical or app_name}.",
                action="close_app",
                target=canonical or app_name,
                error="unsupported app",
            )

        try:
            completed = subprocess.run(  # noqa: S603
                ["taskkill", "/IM", process_name, "/F"],
                check=False,
                capture_output=True,
                text=True,
                timeout=6.0,
            )
        except OSError as exc:
            return ExecutionResult(
                success=False,
                response=f"I couldn't close {canonical}.",
                action="close_app",
                target=canonical,
                error=str(exc),
            )

        if completed.returncode != 0:
            return ExecutionResult(
                success=False,
                response=f"I couldn't close {canonical}.",
                action="close_app",
                target=canonical,
                error=(completed.stderr or completed.stdout or "taskkill failed").strip(),
            )

        return ExecutionResult(
            success=True,
            response=f"Closed {canonical}.",
            action="close_app",
            target=canonical,
            error=None,
        )

    def _canonicalize_app_name(self, app_name: str) -> str:
        cleaned = " ".join(app_name.strip().lower().split())
        if not cleaned:
            return ""
        return self._app_aliases.get(cleaned, cleaned)

    def _open_path(self, raw_target: str) -> ExecutionResult:
        target = raw_target.strip().strip("\"")
        if not target:
            return ExecutionResult(
                success=False,
                response="I need a path to open.",
                action="open_path",
                target=raw_target,
                error="missing path",
            )

        path = Path(target).expanduser()
        alias_path = self._folder_aliases.get(target.lower())
        if alias_path is not None:
            path = alias_path
        if not path.is_absolute():
            path = (self.workspace_root / path).resolve()

        if not path.exists():
            resolved_named = self._resolve_named_path(target)
            if resolved_named is not None:
                path = resolved_named

        if not path.exists():
            return ExecutionResult(
                success=False,
                response=f"I couldn't find that path: {path}",
                action="open_path",
                target=str(path),
                error="path not found",
            )

        try:
            subprocess.Popen(  # noqa: S603
                ["explorer.exe", str(path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            return ExecutionResult(
                success=False,
                response=f"I found the path, but Explorer failed to open it: {path}",
                action="open_path",
                target=str(path),
                error=str(exc),
            )

        return ExecutionResult(
            success=True,
            response=f"Opening path: {path}",
            action="open_path",
            target=str(path),
            error=None,
        )

    def _open_url(self, url: str) -> ExecutionResult:
        cleaned = url.strip()
        if not cleaned.startswith(("http://", "https://")):
            return ExecutionResult(
                success=False,
                response="That URL is invalid. Use http:// or https://.",
                action="open_url",
                target=cleaned,
                error="invalid url",
            )

        try:
            os.startfile(cleaned)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001
            return ExecutionResult(
                success=False,
                response=f"I couldn't open that URL: {cleaned}",
                action="open_url",
                target=cleaned,
                error=str(exc),
            )

        return ExecutionResult(
            success=True,
            response=f"Opening URL: {cleaned}",
            action="open_url",
            target=cleaned,
            error=None,
        )

    def _system_query(self, query_name: str) -> ExecutionResult:
        key = query_name.lower().strip()
        if key == "time":
            now = datetime.now().strftime("%I:%M %p").lstrip("0")
            return ExecutionResult(
                success=True,
                response=f"It is {now}.",
                action="system_query",
                target="time",
            )
        if key == "date":
            today = datetime.now().strftime("%A, %B %d, %Y")
            return ExecutionResult(
                success=True,
                response=f"Today is {today}.",
                action="system_query",
                target="date",
            )
        if key == "system":
            details = (
                f"{platform.system()} {platform.release()}, "
                f"Python {platform.python_version()}."
            )
            return ExecutionResult(
                success=True,
                response=f"System status: {details}",
                action="system_query",
                target="system",
            )
        return ExecutionResult(
            success=False,
            response="I can answer time, date, or system status queries.",
            action="system_query",
            target=query_name,
            error="unsupported system query",
        )

    @staticmethod
    def _resolve_executable(candidates: tuple[str, ...]) -> str | None:
        for candidate in candidates:
            path_candidate = Path(candidate)
            if path_candidate.is_absolute() and path_candidate.exists():
                return str(path_candidate)
            resolved = shutil.which(candidate)
            if resolved:
                return resolved
        return None

    def _launch_direct_target(self, target: str) -> bool:
        executable = self._resolve_executable((target,))
        if executable is None:
            return False
        try:
            subprocess.Popen(  # noqa: S603
                [executable],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            return False
        return True

    @staticmethod
    def _launch_windows_start(target: str) -> bool:
        cleaned = target.strip().strip("\"").strip("'")
        if not cleaned:
            return False
        command = f'start "" "{cleaned}"'
        try:
            process = subprocess.Popen(  # noqa: S602,S603
                command,
                shell=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                return process.wait(timeout=2.0) == 0
            except subprocess.TimeoutExpired:
                return True
        except OSError:
            return False

    def _resolve_named_path(self, target_name: str) -> Path | None:
        cleaned = target_name.strip().strip("\"").strip("'")
        if not cleaned:
            return None
        lowered = cleaned.lower()
        max_depth = 3

        search_roots = [
            self._folder_aliases["desktop"],
            self._folder_aliases["documents"],
            self._folder_aliases["downloads"],
        ]
        for base in search_roots:
            if not base.exists():
                continue
            for root, dirs, files in os.walk(base):
                rel_depth = len(Path(root).relative_to(base).parts)
                if rel_depth >= max_depth:
                    dirs[:] = []

                for name in dirs:
                    if name.lower() == lowered:
                        return Path(root) / name
                for name in files:
                    if name.lower() == lowered:
                        return Path(root) / name
        return None

