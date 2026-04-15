from __future__ import annotations

import textwrap


class TerminalUI:
    _STATE_LINES = {
        "IDLE": "🟢 Idle...",
        "LISTENING": "🎤 Listening...",
        "THINKING": "🧠 Thinking...",
        "EXECUTING": "⚙️ Executing...",
        "SPEAKING": "🗣️ Speaking...",
    }

    def __init__(self, assistant_name: str = "CUDA", debug: bool = False) -> None:
        self.assistant_name = assistant_name
        self.debug = debug
        self._state = "IDLE"
        self._turn = 0
        self._width = 78

    def boot(self, wake_enabled: bool, wake_phrase: str) -> None:
        self._print_block(f"🤖 {self.assistant_name}: Ready.")
        wake_line = (
            f"Wake-word mode: ON ({wake_phrase})"
            if wake_enabled
            else "Wake-word mode: OFF (always listening)"
        )
        self._print_block(wake_line)

    def set_state(self, state: str) -> None:
        normalized = self._normalize_state(state)
        if normalized == self._state:
            return
        self._state = normalized
        self._print_block(self._STATE_LINES[normalized])

    def system(self, message: str) -> None:
        if self.debug:
            self._print_block(f"ℹ️ {message}")

    def user(self, message: str) -> None:
        self._turn += 1
        self._print_block(f"🧑 You: {message.strip() or '...'}")

    def assistant(self, message: str) -> None:
        self._print_block(f"🤖 {self.assistant_name}: {message.strip() or '...'}")

    def tool(self, message: str) -> None:
        if self.debug:
            self._print_block(f"🧰 Tool: {message}")

    def error(self, message: str) -> None:
        self._print_block(f"⚠️ {message}")

    def _print_block(self, message: str) -> None:
        print("-" * self._width)
        wrapped = textwrap.wrap(
            message.strip() if message.strip() else "...",
            width=self._width,
            break_long_words=False,
            break_on_hyphens=False,
        )
        if not wrapped:
            wrapped = ["..."]
        for line in wrapped:
            print(line)
        print("-" * self._width)

    @classmethod
    def _normalize_state(cls, state: str) -> str:
        upper = state.strip().upper()
        if upper in cls._STATE_LINES:
            return upper

        lowered = state.strip().lower()
        if "speak" in lowered:
            return "SPEAKING"
        if any(token in lowered for token in ("think", "process", "warm")):
            return "THINKING"
        if any(token in lowered for token in ("execute", "executing", "running command")):
            return "EXECUTING"
        if any(token in lowered for token in ("listen", "wake", "conversation")):
            return "LISTENING"
        return "IDLE"


