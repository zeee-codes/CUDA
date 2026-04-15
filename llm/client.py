from __future__ import annotations

import json
import logging
import time
from typing import Any

import requests

from config import LLMConfig

LOGGER = logging.getLogger(__name__)


class OllamaClient:
    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._chat_url = f"{self.config.endpoint.rstrip('/')}/api/chat"
        self._tags_url = f"{self.config.endpoint.rstrip('/')}/api/tags"
        self._session = requests.Session()
        self._model_cache: list[str] = []
        self._model_cache_until = 0.0

    def set_model(self, model: str) -> None:
        clean = model.strip()
        if not clean:
            raise ValueError("Model name cannot be empty.")
        self.config.model = clean

    def list_models(self, *, refresh: bool = False) -> list[str]:
        now = time.monotonic()
        if not refresh and self._model_cache and now < self._model_cache_until:
            return list(self._model_cache)
        try:
            response = self._session.get(self._tags_url, timeout=8)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(
                "Ollama server is not reachable. Start it locally with: ollama serve"
            ) from exc
        payload = response.json()
        models = payload.get("models", [])
        names: list[str] = []
        for item in models:
            name = item.get("name")
            if isinstance(name, str) and name.strip():
                names.append(name.strip())
        self._model_cache = names
        self._model_cache_until = time.monotonic() + 8.0
        return names

    def has_model(self, model: str) -> bool:
        target = model.strip().lower()
        if not target:
            return False
        return any(name.lower() == target for name in self.list_models())

    def assert_ready(self) -> None:
        available = self.list_models(refresh=True)
        if not available:
            raise RuntimeError("Ollama is running but has no models installed.")
        preferred = (
            self.config.model,
            self.config.small_model,
            "llama3.1:8b",
            "qwen2.5:3b-instruct",
        )
        selected = self._first_available_model(available, preferred)
        if selected is None:
            raise RuntimeError(
                f"No preferred Ollama model is installed. Available: {', '.join(available[:12])}"
            )
        self.config.model = selected

    def chat(
        self,
        messages: list[dict[str, str]],
        json_mode: bool = False,
        *,
        model: str | None = None,
    ) -> str:
        model_name = model.strip() if model and model.strip() else self.config.model
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"

        last_error: Exception | None = None
        for attempt in range(1, self.config.max_retries + 1):
            started = time.perf_counter()
            try:
                response = self._session.post(
                    self._chat_url,
                    json=payload,
                    timeout=self.config.timeout_seconds,
                )
                response.raise_for_status()
                elapsed = time.perf_counter() - started
                LOGGER.info(
                    "Ollama chat success model=%s attempt=%s elapsed=%.2fs",
                    model_name,
                    attempt,
                    elapsed,
                )
                data = response.json()
                message = data.get("message", {})
                content = message.get("content", "")
                return content.strip()
            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                LOGGER.warning(
                    "Ollama chat attempt %s/%s failed: %s",
                    attempt,
                    self.config.max_retries,
                    exc,
                )
                if attempt >= self.config.max_retries:
                    break
                sleep_seconds = self.config.retry_backoff_seconds * (2 ** (attempt - 1))
                time.sleep(sleep_seconds)

        raise RuntimeError(f"Ollama chat request failed: {last_error}") from last_error

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
    ):
        model_name = model.strip() if model and model.strip() else self.config.model
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
            },
        }

        last_error: Exception | None = None
        for attempt in range(1, self.config.max_retries + 1):
            started = time.perf_counter()
            try:
                with self._session.post(
                    self._chat_url,
                    json=payload,
                    timeout=self.config.timeout_seconds,
                    stream=True,
                ) as response:
                    response.raise_for_status()
                    for raw_line in response.iter_lines(decode_unicode=True):
                        if not raw_line:
                            continue
                        try:
                            data = json.loads(raw_line)
                        except json.JSONDecodeError:
                            continue
                        content = str(data.get("message", {}).get("content", ""))
                        if content:
                            yield content
                        if data.get("done"):
                            break
                elapsed = time.perf_counter() - started
                LOGGER.info(
                    "Ollama stream success model=%s attempt=%s elapsed=%.2fs",
                    model_name,
                    attempt,
                    elapsed,
                )
                return
            except requests.RequestException as exc:
                last_error = exc
                LOGGER.warning(
                    "Ollama stream attempt %s/%s failed: %s",
                    attempt,
                    self.config.max_retries,
                    exc,
                )
                if attempt >= self.config.max_retries:
                    break
                sleep_seconds = self.config.retry_backoff_seconds * (2 ** (attempt - 1))
                time.sleep(sleep_seconds)

        raise RuntimeError(f"Ollama streaming request failed: {last_error}") from last_error

    @staticmethod
    def _first_available_model(available: list[str], preferred: tuple[str, ...]) -> str | None:
        lookup = {name.lower(): name for name in available}
        for candidate in preferred:
            chosen = lookup.get(candidate.lower().strip())
            if chosen:
                return chosen
        return available[0] if available else None

