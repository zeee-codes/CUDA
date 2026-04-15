from __future__ import annotations

from collections import deque
from copy import deepcopy
from datetime import datetime, timezone
import json
import logging
import re
from typing import Any, Sequence

from config import MemoryConfig
from core.models import ConversationTurn

LOGGER = logging.getLogger(__name__)


class MemoryManager:
    """
    Layered local memory:
    - short-term conversational turns
    - active session/task/topic metadata
    - lightweight persisted continuation metadata
    """

    _LOW_VALUE_USER_TURNS = frozenset(
        {
            "ok",
            "okay",
            "k",
            "kk",
            "thanks",
            "thank you",
            "great",
            "cool",
            "nice",
            "yes",
            "yep",
            "yeah",
            "no",
            "nope",
            "sure",
            "um",
            "uh",
            "hmm",
            "got it",
            "sounds good",
            "all good",
        }
    )
    _LOW_VALUE_ASSISTANT_TURNS = frozenset(
        {
            "ok",
            "okay",
            "done",
            "got it",
            "understood",
            "sure",
            "noted",
            "all set",
            "you're welcome",
            "you are welcome",
            "no problem",
        }
    )

    def __init__(
        self,
        config: MemoryConfig,
        *_unused: object,
        **_unused_kwargs: object,
    ) -> None:
        self.config = config
        turns = max(0, min(5, config.short_term_turns))
        self._short_term: deque[ConversationTurn] = deque(maxlen=turns)
        workflow_limit = max(1, min(32, config.workflow_state_limit))
        self._recent_workflow_state: deque[dict[str, Any]] = deque(maxlen=workflow_limit)
        self._active_session_context: dict[str, Any] = {}
        self._last_active_task_context: dict[str, Any] | None = None
        metadata_filename = config.metadata_filename.strip() or "layered_state.json"
        self._metadata_path = config.persist_dir / metadata_filename
        self._load_layered_metadata()

    def warmup(self) -> bool:
        return False

    @staticmethod
    def _utc_timestamp() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def _normalize_text(text: str) -> str:
        return re.sub(r"\s+", " ", text.strip().lower())

    @staticmethod
    def _tokenize_similarity(text: str) -> set[str]:
        cleaned = re.sub(r"[^a-z0-9\s]+", " ", text.lower())
        tokens = {token for token in cleaned.split() if len(token) >= 3}
        return tokens

    @classmethod
    def _is_low_value_text(cls, text: str, low_value_values: frozenset[str]) -> bool:
        normalized = cls._normalize_text(text)
        if not normalized:
            return True
        if normalized in low_value_values:
            return True
        compact = re.sub(r"[^a-z0-9]+", "", normalized)
        return len(compact) <= 1

    def _is_relevant_turn(self, user_text: str, assistant_text: str) -> bool:
        if not self.config.relevance_filter_enabled:
            return True

        normalized_user = self._normalize_text(user_text)
        normalized_assistant = self._normalize_text(assistant_text)
        if not normalized_user or not normalized_assistant:
            return False

        user_low_value = self._is_low_value_text(
            normalized_user,
            self._LOW_VALUE_USER_TURNS,
        )
        assistant_low_value = self._is_low_value_text(
            normalized_assistant,
            self._LOW_VALUE_ASSISTANT_TURNS,
        )
        if user_low_value and assistant_low_value:
            return False

        combined_signal = re.sub(
            r"[^a-z0-9]+",
            "",
            f"{normalized_user} {normalized_assistant}",
        )
        if len(combined_signal) < 8 and (user_low_value or assistant_low_value):
            return False

        return True

    def _load_layered_metadata(self) -> None:
        if not self.config.enabled or not self.config.persist_layered_metadata:
            return

        try:
            raw_payload = self._metadata_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return
        except OSError:
            LOGGER.debug(
                "Unable to read layered memory metadata: %s",
                self._metadata_path,
                exc_info=True,
            )
            return

        try:
            payload = json.loads(raw_payload)
        except json.JSONDecodeError:
            LOGGER.debug(
                "Ignoring malformed layered memory metadata: %s",
                self._metadata_path,
                exc_info=True,
            )
            return

        if not isinstance(payload, dict):
            return

        active_context = payload.get("active_session_context")
        if isinstance(active_context, dict):
            self._active_session_context = deepcopy(active_context)

        last_task_context = payload.get("last_active_task_context")
        if isinstance(last_task_context, dict):
            self._last_active_task_context = deepcopy(last_task_context)

        workflow_states = payload.get("recent_workflow_state")
        if isinstance(workflow_states, list):
            for item in workflow_states:
                if isinstance(item, dict):
                    self._recent_workflow_state.append(deepcopy(item))

    def _persist_layered_metadata(self) -> None:
        if not self.config.enabled or not self.config.persist_layered_metadata:
            return

        payload: dict[str, Any] = {
            "active_session_context": deepcopy(self._active_session_context),
            "last_active_task_context": deepcopy(self._last_active_task_context),
            "recent_workflow_state": list(deepcopy(self._recent_workflow_state)),
        }

        try:
            self.config.persist_dir.mkdir(parents=True, exist_ok=True)
            self._metadata_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            LOGGER.debug(
                "Unable to persist layered memory metadata: %s",
                self._metadata_path,
                exc_info=True,
            )

    def remember_turn(self, user_text: str, assistant_text: str) -> None:
        if not self.config.enabled:
            return
        if self._short_term.maxlen == 0:
            return
        if not self._is_relevant_turn(user_text=user_text, assistant_text=assistant_text):
            return
        self._short_term.append(
            ConversationTurn(
                user_text=user_text,
                assistant_text=assistant_text,
            )
        )

    def set_active_session_context(
        self,
        *,
        session_id: str | None = None,
        active_task: str | None = None,
        active_topic: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if session_id is not None:
            self._active_session_context["session_id"] = session_id.strip()
        if active_task is not None:
            self._active_session_context["active_task"] = active_task.strip()
        if active_topic is not None:
            self._active_session_context["active_topic"] = active_topic.strip()
        if metadata is not None:
            current_metadata = self._active_session_context.get("metadata")
            if not isinstance(current_metadata, dict):
                current_metadata = {}
            current_metadata.update(deepcopy(metadata))
            self._active_session_context["metadata"] = current_metadata

        self._active_session_context["updated_at"] = self._utc_timestamp()
        self._persist_layered_metadata()
        return self.get_active_session_context()

    def get_active_session_context(self) -> dict[str, Any]:
        return deepcopy(self._active_session_context)

    def set_last_active_task_context(
        self,
        task: str,
        *,
        topic: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        resolved_topic = (
            topic
            if topic is not None
            else str(self._active_session_context.get("active_topic", ""))
        )
        resolved_session_id = (
            session_id
            if session_id is not None
            else str(self._active_session_context.get("session_id", ""))
        )

        context: dict[str, Any] = {
            "task": task.strip(),
            "topic": resolved_topic.strip(),
            "session_id": resolved_session_id.strip(),
            "metadata": deepcopy(metadata) if metadata is not None else {},
            "updated_at": self._utc_timestamp(),
        }
        self._last_active_task_context = context
        self._persist_layered_metadata()
        return deepcopy(context)

    def get_last_active_task_context(self) -> dict[str, Any] | None:
        if self._last_active_task_context is None:
            return None
        return deepcopy(self._last_active_task_context)

    def clear_last_active_task_context(self) -> None:
        self._last_active_task_context = None
        self._persist_layered_metadata()

    def add_workflow_state(
        self,
        state: str,
        *,
        status: str = "in_progress",
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "state": state.strip(),
            "status": status.strip() or "in_progress",
            "details": deepcopy(details) if details is not None else {},
            "timestamp": self._utc_timestamp(),
        }

        active_task = self._active_session_context.get("active_task")
        if isinstance(active_task, str) and active_task.strip():
            entry["active_task"] = active_task.strip()
        active_topic = self._active_session_context.get("active_topic")
        if isinstance(active_topic, str) and active_topic.strip():
            entry["active_topic"] = active_topic.strip()

        self._recent_workflow_state.append(entry)
        self._persist_layered_metadata()
        return deepcopy(entry)

    def get_recent_workflow_state(
        self,
        limit: int | None = None,
    ) -> Sequence[dict[str, Any]]:
        entries = list(self._recent_workflow_state)
        if limit is not None:
            bounded_limit = max(0, int(limit))
            if bounded_limit == 0:
                return tuple()
            entries = entries[-bounded_limit:]
        return tuple(deepcopy(entry) for entry in entries)

    def clear_recent_workflow_state(self) -> None:
        self._recent_workflow_state.clear()
        self._persist_layered_metadata()

    def retrieve(self, query: str, top_k: int | None = None) -> list[object]:
        if not self.config.enabled:
            return []
        if not self._short_term:
            return []

        limit = max(1, int(top_k or 3))
        query_tokens = self._tokenize_similarity(query)
        scored: list[tuple[float, ConversationTurn]] = []
        for turn in self._short_term:
            haystack = f"{turn.user_text} {turn.assistant_text}"
            turn_tokens = self._tokenize_similarity(haystack)
            if not turn_tokens:
                continue
            if not query_tokens:
                score = 0.01
            else:
                overlap = len(query_tokens & turn_tokens)
                if overlap == 0:
                    continue
                score = overlap / max(len(query_tokens), 1)
            scored.append((score, turn))

        if not scored:
            return []
        ranked = sorted(scored, key=lambda item: item[0], reverse=True)
        return [turn for _score, turn in ranked[:limit]]

    def recent_turns(self) -> Sequence[ConversationTurn]:
        return tuple(self._short_term)

    def build_context_block(self, query: str) -> str:
        _ = query
        if not self.config.enabled:
            return ""

        if not self._short_term:
            return "Recent conversation:\nNone"

        recent_lines: list[str] = []
        for turn in self._short_term:
            recent_lines.append(f"User: {turn.user_text}")
            recent_lines.append(f"Assistant: {turn.assistant_text}")
        return "Recent conversation:\n" + "\n".join(recent_lines)
