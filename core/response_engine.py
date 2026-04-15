from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Callable

from core.speech_style import CUDA_style


_KNOWLEDGE_ROUTES = {"SMALL_LLM", "BIG_LLM"}
_COMMAND_ROUTES = {"COMMAND"}
_SERIOUS_CONTEXT_HINTS = (
    "alert",
    "critical",
    "danger",
    "error",
    "failure",
    "medical",
    "safety",
    "security",
    "urgent",
    "warning",
)


@dataclass(slots=True, frozen=True)
class StyleContract:
    max_chars: int
    min_sentences: int = 0
    max_sentences: int | None = None
    concise: bool = False
    allow_humor: bool = False


class ResponseEngine:
    def __init__(
        self,
        update_ui: Callable[[str], None],
        speak_async: Callable[[str, str], None] | None = None,
    ) -> None:
        self._update_ui = update_ui
        self._speak_async = speak_async

    def style(
        self,
        text: str,
        *,
        mode: str,
        route_label: str | None = None,
        finalize: bool = True,
    ) -> str:
        contract = self._resolve_contract(text, mode=mode, route_label=route_label)
        min_sentences = contract.min_sentences if finalize else 0
        max_sentences = contract.max_sentences if finalize else None
        concise = contract.concise if finalize else False
        return CUDA_style(
            text,
            max_chars=contract.max_chars,
            min_sentences=min_sentences,
            max_sentences=max_sentences,
            concise=concise,
            allow_humor=contract.allow_humor,
        )

    def speak(self, text: str, *, mode: str, route_label: str | None = None) -> str:
        styled = self.style(text, mode=mode, route_label=route_label)
        if styled and self._speak_async is not None:
            self._speak_async(styled, mode)
        return styled

    def respond(
        self,
        text: str,
        *,
        mode: str,
        speak: bool,
        route_label: str | None = None,
    ) -> str:
        styled = self.style(text, mode=mode, route_label=route_label)
        if styled:
            self._update_ui(styled)
            if speak and self._speak_async is not None:
                self._speak_async(styled, mode)
        return styled

    @staticmethod
    def _resolve_contract(text: str, *, mode: str, route_label: str | None) -> StyleContract:
        normalized_mode = mode.strip().lower()
        normalized_route = (route_label or "").strip().upper()
        contract = StyleContract(max_chars=220)

        if normalized_mode == "friendly":
            contract = StyleContract(max_chars=760, min_sentences=3, max_sentences=6)
        elif normalized_mode in {"focused", "assistant"}:
            contract = StyleContract(max_chars=170, max_sentences=1, concise=True)
        elif normalized_mode in {"confident", "calm"}:
            contract = StyleContract(max_chars=180, max_sentences=2)
        elif normalized_mode == "alert":
            contract = StyleContract(max_chars=240, max_sentences=2, concise=True)

        if normalized_route in _KNOWLEDGE_ROUTES and "sources:" not in text.lower():
            contract = replace(
                contract,
                max_chars=max(contract.max_chars, 760),
                min_sentences=max(3, contract.min_sentences),
                max_sentences=6,
                concise=False,
            )

        if normalized_route in _COMMAND_ROUTES:
            contract = replace(
                contract,
                max_chars=min(contract.max_chars, 170),
                min_sentences=0,
                max_sentences=1,
                concise=True,
                allow_humor=False,
            )

        if "sources:" in text.lower():
            contract = replace(
                contract,
                max_chars=max(contract.max_chars, 980),
                min_sentences=0,
                max_sentences=None,
                concise=False,
            )

        allow_humor = (
            normalized_mode == "friendly"
            and normalized_route not in _COMMAND_ROUTES
            and ResponseEngine._can_use_light_humor(text)
        )
        return replace(contract, allow_humor=allow_humor)

    @staticmethod
    def _can_use_light_humor(text: str) -> bool:
        lowered = text.lower()
        if any(hint in lowered for hint in _SERIOUS_CONTEXT_HINTS):
            return False
        return bool(
            re.search(
                r"\b(joke|funny|playful|lighthearted|lol|haha)\b|[😂🤣😅😄]",
                lowered,
            )
        )

