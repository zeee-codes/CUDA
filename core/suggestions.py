from __future__ import annotations

from dataclasses import dataclass, field
import re

from core.intent_parser import IntentParser


@dataclass(slots=True, frozen=True)
class SuggestionRequest:
    route_kind: str
    user_text: str
    response_text: str
    route_label: str | None = None
    confidence: float | None = None
    metadata: dict[str, object] = field(default_factory=dict)


class ProactiveSuggestionEngine:
    _OPTIONAL_PREFIX = "Would you like me to "
    _RISKY_TOKENS = (
        " delete ",
        " del ",
        " remove ",
        " remove-item ",
        " rm -rf ",
        " format ",
        " shutdown ",
        " reboot ",
        " diskpart ",
        " reg delete ",
        " bcdedit ",
        " wipe ",
        " erase ",
    )
    _UNCERTAINTY_MARKERS = (
        "not sure",
        "unclear",
        "couldn't",
        "unable",
        "might",
        "may",
        "best effort",
    )
    _ACTION_FINALITY_PREFIXES = (
        "opening ",
        "opening url:",
        "opening path:",
        "it is ",
        "today is ",
        "system status:",
    )
    _TOPIC_STOP_WORDS = frozenset(
        {
            "a",
            "an",
            "and",
            "are",
            "for",
            "from",
            "how",
            "i",
            "is",
            "it",
            "me",
            "of",
            "on",
            "or",
            "please",
            "show",
            "the",
            "to",
            "what",
            "with",
            "you",
        }
    )

    def __init__(self, *, memory_manager: object | None = None) -> None:
        self._memory_manager = memory_manager
        self._intent_parser = IntentParser()
        self._last_signature = ""

    def build(self, request: SuggestionRequest) -> tuple[str, ...]:
        route_kind = self._normalize_route_kind(request.route_kind, request.route_label)
        response_text = " ".join(request.response_text.strip().split())
        if not response_text:
            return tuple()

        metadata = request.metadata if isinstance(request.metadata, dict) else {}
        if self._should_skip_for_finality(route_kind, response_text, metadata):
            return tuple()

        high_complexity = self._is_high_complexity(
            route_kind,
            user_text=request.user_text,
            response_text=response_text,
            confidence=request.confidence,
            metadata=metadata,
        )
        max_suggestions = 2 if high_complexity else 1
        candidates = self._route_candidates(
            route_kind,
            user_text=request.user_text,
            metadata=metadata,
        )
        prepared = self._prepare_candidates(candidates)
        if not prepared:
            return tuple()

        selected = tuple(prepared[:max_suggestions])
        signature = self._normalize_signature("||".join(selected))
        if signature and signature == self._last_signature:
            return tuple()
        if signature:
            self._last_signature = signature
        return selected

    @staticmethod
    def append_to_response(response: str, suggestions: tuple[str, ...]) -> str:
        if not suggestions:
            return response
        suffix = " ".join(item.strip() for item in suggestions if item.strip())
        if not suffix:
            return response
        return f"{response}\n\n{suffix}".strip()

    def _route_candidates(
        self,
        route_kind: str,
        *,
        user_text: str,
        metadata: dict[str, object],
    ) -> list[str]:
        if route_kind == "action":
            return self._action_candidates(user_text=user_text, metadata=metadata)
        if route_kind == "web":
            return self._web_candidates(user_text=user_text)
        if route_kind == "resume":
            return self._resume_candidates(metadata=metadata)
        if route_kind == "multi_step":
            return self._multi_step_candidates(metadata=metadata)
        return self._chat_candidates(user_text=user_text)

    def _action_candidates(self, *, user_text: str, metadata: dict[str, object]) -> list[str]:
        if bool(metadata.get("success", False)):
            next_step = self._resolve_safe_next_step(metadata)
            if next_step:
                return [f"continue with the next step: {next_step}"]
            task_name = self._active_task_name()
            if task_name:
                return [f"continue with the next step for {task_name}"]
            return ["handle the next small step"]

        subject = self._topic_hint(user_text)
        if subject:
            return [
                f"try a different app or path for {subject}",
                "check a safer fallback command",
            ]
        return ["try a different app or path", "check a safer fallback command"]

    def _web_candidates(self, *, user_text: str) -> list[str]:
        topic = self._topic_hint(user_text)
        candidates = ["open one of the cited sources"]
        if topic:
            candidates.append(f"drill down deeper on {topic}")
        else:
            candidates.append("drill down deeper on one of those results")
        return candidates

    def _chat_candidates(self, *, user_text: str) -> list[str]:
        topic = self._topic_hint(user_text)
        active_task = self._active_task_name()
        if topic and active_task:
            return [f"apply this to your {active_task} task on {topic}"]
        if topic:
            return [f"expand this with a practical example on {topic}"]
        if active_task:
            return [f"connect this to your {active_task} task"]
        return ["expand this with a practical example"]

    def _resume_candidates(self, *, metadata: dict[str, object]) -> list[str]:
        task_name = str(metadata.get("task_name", "")).strip() or self._active_task_name()
        next_step = self._resolve_safe_next_step(metadata)
        candidates: list[str] = []
        if next_step:
            candidates.append(f"continue with the next step: {next_step}")
        elif task_name:
            candidates.append(f"move {task_name} to the next milestone")
        else:
            candidates.append("move to the next milestone")
        candidates.append("give a quick checkpoint recap before we continue")
        return candidates

    def _multi_step_candidates(self, *, metadata: dict[str, object]) -> list[str]:
        next_step = self._resolve_safe_next_step(metadata)
        candidates: list[str] = []
        if next_step:
            candidates.append(f"continue with the next step: {next_step}")
        else:
            candidates.append("continue to the next milestone")
        candidates.append("give a quick progress recap before the next step")
        return candidates

    def _prepare_candidates(self, candidates: list[str]) -> list[str]:
        prepared: list[str] = []
        seen: set[str] = set()
        for candidate in candidates:
            prompt = self._to_optional_prompt(candidate)
            if not prompt or not self._is_safe_prompt(prompt):
                continue
            signature = self._normalize_signature(prompt)
            if signature in seen:
                continue
            seen.add(signature)
            prepared.append(prompt)
        return prepared

    def _to_optional_prompt(self, phrase: str) -> str:
        compact = " ".join(phrase.strip().split())
        if not compact:
            return ""
        if compact.lower().startswith(self._OPTIONAL_PREFIX.lower()):
            return compact.rstrip("?.!") + "?"
        compact = compact.rstrip("?.!")
        if not compact:
            return ""
        first = compact[0].lower() + compact[1:] if len(compact) > 1 else compact.lower()
        return f"{self._OPTIONAL_PREFIX}{first}?"

    def _is_safe_prompt(self, prompt: str) -> bool:
        lowered = f" {prompt.lower()} "
        if " i will " in lowered or " starting now " in lowered:
            return False
        if any(token in lowered for token in self._RISKY_TOKENS):
            return False
        core_text = lowered.replace(f" {self._OPTIONAL_PREFIX.lower()}", " ", 1).strip(" ?.")
        if core_text:
            parsed = self._intent_parser.parse(core_text)
            if parsed.actionable and parsed.action not in {
                "open_app",
                "open_path",
                "open_url",
                "system_query",
            }:
                return False
        return True

    def _resolve_safe_next_step(self, metadata: dict[str, object]) -> str:
        for key in ("pending_next_step", "next_step"):
            value = metadata.get(key)
            if not isinstance(value, str):
                continue
            candidate = " ".join(value.split())
            if candidate and self._is_safe_step(candidate):
                return candidate

        from_memory = self._memory_pending_step()
        if from_memory and self._is_safe_step(from_memory):
            return from_memory
        return ""

    def _is_safe_step(self, step_text: str) -> bool:
        lowered = f" {step_text.lower()} "
        if any(token in lowered for token in self._RISKY_TOKENS):
            return False
        parsed = self._intent_parser.parse(step_text)
        if parsed.actionable:
            return parsed.action in {"open_app", "open_path", "open_url", "system_query"}
        return True

    @staticmethod
    def _normalize_signature(text: str) -> str:
        return re.sub(r"\s+", " ", text.strip().lower())

    @staticmethod
    def _normalize_route_kind(route_kind: str, route_label: str | None) -> str:
        normalized = route_kind.strip().lower()
        if normalized in {"action", "web", "chat", "resume", "multi_step"}:
            return normalized
        if (route_label or "").strip().upper() == "COMMAND":
            return "action"
        return "chat"

    def _is_high_complexity(
        self,
        route_kind: str,
        *,
        user_text: str,
        response_text: str,
        confidence: float | None,
        metadata: dict[str, object],
    ) -> bool:
        if confidence is not None and confidence < 0.72:
            return True

        lowered_response = response_text.lower()
        if any(marker in lowered_response for marker in self._UNCERTAINTY_MARKERS):
            return True

        if route_kind == "web":
            return "sources:" in lowered_response or len(user_text.split()) >= 8
        if route_kind in {"resume", "multi_step"}:
            total_steps = metadata.get("total_steps")
            if isinstance(total_steps, int) and total_steps > 1:
                return True
            return bool(self._resolve_safe_next_step(metadata))
        if route_kind == "chat":
            return len(user_text.split()) >= 18 or user_text.count("?") > 1
        return False

    def _should_skip_for_finality(
        self,
        route_kind: str,
        response_text: str,
        metadata: dict[str, object],
    ) -> bool:
        if bool(metadata.get("direct_completion", False)):
            return True

        lowered = response_text.lower()
        if route_kind == "action":
            success = metadata.get("success")
            if success is True and any(lowered.startswith(prefix) for prefix in self._ACTION_FINALITY_PREFIXES):
                return True
            if success is True and re.search(r"\b(done|completed|all set|finished)\b", lowered):
                return True

        if route_kind in {"resume", "multi_step"}:
            all_succeeded = metadata.get("all_succeeded")
            completed_steps = metadata.get("completed_steps")
            total_steps = metadata.get("total_steps")
            if (
                all_succeeded is True
                and isinstance(completed_steps, int)
                and isinstance(total_steps, int)
                and total_steps > 0
                and completed_steps >= total_steps
            ):
                return True
        return False

    def _topic_hint(self, user_text: str) -> str:
        normalized = re.sub(r"[^a-z0-9\s]+", " ", user_text.lower())
        tokens = [
            token
            for token in normalized.split()
            if token not in self._TOPIC_STOP_WORDS and len(token) > 2
        ]
        if not tokens:
            return ""
        return " ".join(tokens[:3])

    def _active_task_name(self) -> str:
        if self._memory_manager is None:
            return ""

        active_getter = getattr(self._memory_manager, "get_active_session_context", None)
        if callable(active_getter):
            active_context = active_getter()
            if isinstance(active_context, dict):
                active_task = str(active_context.get("active_task", "")).strip()
                if active_task:
                    return active_task

        last_getter = getattr(self._memory_manager, "get_last_active_task_context", None)
        if callable(last_getter):
            last_context = last_getter()
            if isinstance(last_context, dict):
                last_task = str(last_context.get("task", "")).strip()
                if last_task:
                    return last_task
        return ""

    def _memory_pending_step(self) -> str:
        if self._memory_manager is None:
            return ""

        active_getter = getattr(self._memory_manager, "get_active_session_context", None)
        if callable(active_getter):
            active_context = active_getter()
            if isinstance(active_context, dict):
                metadata = active_context.get("metadata")
                if isinstance(metadata, dict):
                    value = metadata.get("pending_next_step")
                    if isinstance(value, str) and value.strip():
                        return " ".join(value.split())

        last_getter = getattr(self._memory_manager, "get_last_active_task_context", None)
        if callable(last_getter):
            last_context = last_getter()
            if isinstance(last_context, dict):
                metadata = last_context.get("metadata")
                if isinstance(metadata, dict):
                    value = metadata.get("pending_next_step")
                    if isinstance(value, str) and value.strip():
                        return " ".join(value.split())
        return ""

