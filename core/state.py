from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from threading import Lock
from typing import Callable


class AssistantState(str, Enum):
    IDLE = "IDLE"
    ACTIVE = "ACTIVE"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    EXECUTING = "EXECUTING"
    SPEAKING = "SPEAKING"


@dataclass(slots=True)
class StateSnapshot:
    state: AssistantState = AssistantState.IDLE
    amplitude: float = 0.0
    transcript: str = ""
    response: str = ""


StateListener = Callable[[StateSnapshot], None]


class StateManager:
    def __init__(self) -> None:
        self._lock = Lock()
        self._snapshot = StateSnapshot()
        self._listeners: list[StateListener] = []

    def subscribe(self, listener: StateListener) -> None:
        with self._lock:
            self._listeners.append(listener)

    def snapshot(self) -> StateSnapshot:
        with self._lock:
            return replace(self._snapshot)

    def set_state(self, state: AssistantState) -> None:
        self._update(state=state)

    def set_amplitude(self, amplitude: float) -> None:
        clamped = max(0.0, min(1.0, float(amplitude)))
        self._update(amplitude=clamped)

    def set_transcript(self, transcript: str) -> None:
        self._update(transcript=transcript.strip())

    def set_response(self, response: str) -> None:
        self._update(response=response.strip())

    def _update(self, **changes: object) -> None:
        with self._lock:
            self._snapshot = replace(self._snapshot, **changes)
            snapshot = replace(self._snapshot)
            listeners = list(self._listeners)

        for listener in listeners:
            listener(snapshot)

