from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class DecisionMode(str, Enum):
    CHAT = "chat"
    TOOL = "tool"


@dataclass(slots=True)
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AssistantDecision:
    mode: DecisionMode
    reply: str = ""
    tool_call: ToolCall | None = None


@dataclass(slots=True)
class ToolResult:
    name: str
    success: bool
    output: str
    data: dict[str, Any] | None = None

    def to_prompt_block(self) -> str:
        status = "success" if self.success else "error"
        return f"Tool: {self.name}\nStatus: {status}\nOutput:\n{self.output}"


@dataclass(slots=True)
class ConversationTurn:
    user_text: str
    assistant_text: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

