from __future__ import annotations

from dataclasses import dataclass
from difflib import get_close_matches
import re

from core.command_normalization import normalize_command


@dataclass(slots=True)
class ParsedIntent:
    action: str
    target: str | None = None
    confidence: float = 0.0
    normalized_text: str = ""

    @property
    def actionable(self) -> bool:
        return self.action in {"open_app", "close_app", "open_path", "open_url", "system_query"}


class IntentParser:
    _APP_ALIASES: dict[str, tuple[str, ...]] = {
        "notepad": ("notepad",),
        "chrome": ("chrome", "google chrome", "chrome browser"),
        "edge": ("edge", "microsoft edge", "ms edge", "msedge", "edge browser"),
        "explorer": ("explorer", "file explorer", "windows explorer"),
        "code": ("code", "vs code", "visual studio code"),
        "terminal": ("terminal", "windows terminal"),
        "powershell": ("powershell", "power shell"),
        "cmd": ("command prompt", "cmd"),
        "calculator": ("calculator", "calc"),
    }

    _SYSTEM_PATTERNS: dict[str, tuple[str, ...]] = {
        "time": (r"\bwhat time\b", r"\btime is it\b", r"\bcurrent time\b"),
        "date": (r"\bwhat date\b", r"\btoday date\b", r"\bcurrent date\b", r"\bwhat day\b"),
        "system": (r"\bsystem status\b", r"\bsystem info\b", r"\bmachine status\b"),
    }
    _COMMON_WEB_TLDS = {
        "ai",
        "app",
        "co",
        "com",
        "dev",
        "edu",
        "gov",
        "info",
        "io",
        "me",
        "net",
        "org",
        "uk",
        "us",
        "xyz",
    }
    _CONVERSATIONAL_TARGET_HINTS = {
        "about",
        "analyze",
        "compare",
        "describe",
        "discuss",
        "explain",
        "explaining",
        "how",
        "learn",
        "summarize",
        "tell",
        "through",
        "understand",
        "what",
        "when",
        "where",
        "why",
    }

    def __init__(self) -> None:
        self._alias_to_app: dict[str, str] = {}
        for app, aliases in self._APP_ALIASES.items():
            for alias in aliases:
                self._alias_to_app[alias] = app

    def parse(self, text: str) -> ParsedIntent:
        normalized = normalize_command(text)
        if not normalized:
            return ParsedIntent(action="chat", confidence=0.0, normalized_text="")

        for query_name, patterns in self._SYSTEM_PATTERNS.items():
            if any(re.search(pattern, normalized) for pattern in patterns):
                return ParsedIntent(
                    action="system_query",
                    target=query_name,
                    confidence=0.96,
                    normalized_text=normalized,
                )

        if normalized.startswith("open "):
            target_text = normalized[5:].strip()
            target_text, target_kind = self._strip_target_prefix(target_text)
            if not target_text:
                return ParsedIntent(action="chat", confidence=0.0, normalized_text=normalized)

            if target_kind == "path":
                return ParsedIntent(
                    action="open_path",
                    target=target_text,
                    confidence=0.92,
                    normalized_text=normalized,
                )

            normalized_url = self._normalize_web_url(target_text)
            if normalized_url is not None:
                return ParsedIntent(
                    action="open_url",
                    target=normalized_url,
                    confidence=0.98,
                    normalized_text=normalized,
                )

            if self._looks_like_path(target_text):
                return ParsedIntent(
                    action="open_path",
                    target=target_text,
                    confidence=0.92,
                    normalized_text=normalized,
                )

            app_name, confidence = self._match_app(target_text)
            if app_name is not None:
                return ParsedIntent(
                    action="open_app",
                    target=app_name,
                    confidence=confidence,
                    normalized_text=normalized,
                )

            if self._is_probably_conversational_target(target_text):
                return ParsedIntent(action="chat", confidence=0.0, normalized_text=normalized)

            return ParsedIntent(
                action="open_app",
                target=target_text,
                confidence=0.62,
                normalized_text=normalized,
            )

        if normalized.startswith("close "):
            target_text = normalized[6:].strip()
            target_text, _target_kind = self._strip_target_prefix(target_text)
            if not target_text:
                return ParsedIntent(action="chat", confidence=0.0, normalized_text=normalized)

            app_name, confidence = self._match_app(target_text)
            if app_name is not None:
                return ParsedIntent(
                    action="close_app",
                    target=app_name,
                    confidence=max(0.78, confidence),
                    normalized_text=normalized,
                )
            if self._is_probably_conversational_target(target_text):
                return ParsedIntent(action="chat", confidence=0.0, normalized_text=normalized)

            return ParsedIntent(
                action="close_app",
                target=target_text,
                confidence=0.62,
                normalized_text=normalized,
            )

        if normalized in self._alias_to_app:
            return ParsedIntent(
                action="open_app",
                target=self._alias_to_app[normalized],
                confidence=0.88,
                normalized_text=normalized,
            )

        return ParsedIntent(action="chat", confidence=0.0, normalized_text=normalized)

    def _match_app(self, target_text: str) -> tuple[str | None, float]:
        exact = self._alias_to_app.get(target_text)
        if exact is not None:
            return exact, 0.99

        choices = list(self._alias_to_app.keys())
        matched = get_close_matches(target_text, choices, n=1, cutoff=0.70)
        if not matched:
            return None, 0.0
        alias = matched[0]
        app_name = self._alias_to_app.get(alias)
        return app_name, 0.78 if app_name is not None else 0.0

    @staticmethod
    def _looks_like_path(text: str) -> bool:
        if text.startswith((".\\", "..\\", ".//", "../", "\\\\", "/")):
            return True
        if re.match(r"^[a-z]:\\", text):
            return True
        if "\\" in text or "/" in text:
            return True
        return False

    @classmethod
    def _normalize_web_url(cls, target_text: str) -> str | None:
        text = target_text.strip()
        if not text:
            return None
        if text.startswith(("http://", "https://")):
            return text
        if "\\" in text or " " in text:
            return None
        if re.match(r"^localhost(?::\d{2,5})?(?:[/?#].*)?$", text):
            return f"http://{text}"
        if not re.match(r"^(?:[a-z0-9-]+\.)+[a-z]{2,}(?::\d{2,5})?(?:[/?#].*)?$", text):
            return None

        host = text.split("/", maxsplit=1)[0].split("?", maxsplit=1)[0].split("#", maxsplit=1)[0]
        hostname = host.split(":", maxsplit=1)[0]
        tld = hostname.rsplit(".", maxsplit=1)[-1]
        if tld not in cls._COMMON_WEB_TLDS:
            return None
        return f"https://{text}"

    @classmethod
    def _is_probably_conversational_target(cls, target_text: str) -> bool:
        parts = target_text.split()
        if len(parts) >= 5:
            return True
        if len(parts) >= 3 and any(part in cls._CONVERSATIONAL_TARGET_HINTS for part in parts):
            return True
        return False

    @staticmethod
    def _strip_target_prefix(target_text: str) -> tuple[str, str | None]:
        text = target_text.strip()
        prefixes = (
            ("app ", "app"),
            ("application ", "app"),
            ("file ", "path"),
            ("folder ", "path"),
            ("directory ", "path"),
            ("path ", "path"),
        )
        for prefix, kind in prefixes:
            if text.startswith(prefix):
                return text[len(prefix) :].strip(), kind
        return text, None

