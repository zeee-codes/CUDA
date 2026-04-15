from __future__ import annotations

from pathlib import Path

from config import ToolConfig
from core.models import ToolResult


class FileSystemTools:
    def __init__(self, config: ToolConfig) -> None:
        self.workspace_root = config.workspace_root.resolve()
        self.read_max_chars = config.read_max_chars

    def _resolve_path(self, path_text: str) -> Path:
        if not path_text.strip():
            raise ValueError("A non-empty path is required.")

        candidate = Path(path_text).expanduser()
        if not candidate.is_absolute():
            candidate = self.workspace_root / candidate
        resolved = candidate.resolve()

        try:
            resolved.relative_to(self.workspace_root)
        except ValueError as exc:
            raise PermissionError(
                f"Path '{resolved}' is outside workspace root '{self.workspace_root}'."
            ) from exc
        return resolved

    def create_file(self, path_text: str, content: str) -> ToolResult:
        path = self._resolve_path(path_text)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return ToolResult(
            name="create_file",
            success=True,
            output=f"Created file: {path}",
            data={"path": str(path), "chars_written": len(content)},
        )

    def read_file(self, path_text: str) -> ToolResult:
        path = self._resolve_path(path_text)
        if not path.exists():
            raise FileNotFoundError(f"File does not exist: {path}")
        if not path.is_file():
            raise ValueError(f"Path is not a file: {path}")

        text = path.read_text(encoding="utf-8")
        truncated = text[: self.read_max_chars]
        was_truncated = len(text) > len(truncated)
        suffix = "\n\n[Output truncated]" if was_truncated else ""
        return ToolResult(
            name="read_file",
            success=True,
            output=f"{truncated}{suffix}",
            data={
                "path": str(path),
                "truncated": was_truncated,
                "total_chars": len(text),
            },
        )

    def delete_file(self, path_text: str) -> ToolResult:
        path = self._resolve_path(path_text)
        if not path.exists():
            raise FileNotFoundError(f"File does not exist: {path}")
        if not path.is_file():
            raise ValueError(f"Path is not a file: {path}")
        path.unlink()
        return ToolResult(
            name="delete_file",
            success=True,
            output=f"Deleted file: {path}",
            data={"path": str(path)},
        )

    def list_directory(self, path_text: str = ".") -> ToolResult:
        path = self._resolve_path(path_text)
        if not path.exists():
            raise FileNotFoundError(f"Directory does not exist: {path}")
        if not path.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {path}")
        entries = sorted(item.name for item in path.iterdir())
        listing = "\n".join(entries)
        if not listing:
            listing = "(empty)"
        return ToolResult(
            name="list_directory",
            success=True,
            output=listing,
            data={"path": str(path), "count": len(entries)},
        )

