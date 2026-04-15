from __future__ import annotations

import json
import re
from typing import Any

from core.models import AssistantDecision, DecisionMode, ToolCall, ToolResult
from llm.client import OllamaClient

CHAT_PROMPT = """You are CUDA, an advanced AI assistant.
- Your name is CUDA and your user is Zaid.
- Default to a calm, confident, precise tone.
- For knowledge and explanation questions, answer in 3 to 6 informative sentences.
- Go longer only when the user explicitly asks for deeper detail.
- For direct command acknowledgements, use one brief actionable sentence.
- Use light humor only when context is clearly playful and non-serious.
- Do not use humor for failures, warnings, safety, health, finance, or other serious contexts.
- Avoid vague claims and avoid fluff.
- Use concrete details whenever possible.
"""

TOOL_PLANNER_PROMPT = """You are CUDA's action planner.
Decide whether to answer normally or call exactly one tool.
Return JSON only, no markdown.

JSON schema:
{
  "mode": "chat" | "tool",
  "reply": "string",
  "tool": {
    "name": "string",
    "arguments": { "key": "value" }
  }
}

Rules:
- Use mode="tool" when the user asks to create/read/delete files, run commands, launch apps, browse URLs, fetch web pages, or search the web.
- Use mode="chat" for pure discussion/explanations.
- Keep "reply" concise and direct.
- Include "tool" only for mode="tool".
"""

TOOL_RESPONSE_PROMPT = """You are CUDA, a smart and concise assistant.
A tool has just executed. Use the tool result to answer clearly.
Keep successful command acknowledgements brief and actionable.
Maintain a calm, confident tone by default.
Use light humor only in clearly playful, low-risk contexts.
If tool failed, explain the failure and the best next action.
"""

INTENT_FALLBACK_PROMPT = """You map noisy user commands to a strict intent schema.
Return JSON only:
{
  "action": "open_app" | "open_path" | "open_url" | "system_query" | "chat",
  "target": "string",
  "confidence": 0.0
}

Rules:
- Use "chat" if not confident enough.
- Do not invent execution results.
- Keep confidence realistic (0.0 to 1.0).
"""


class AssistantBrain:
    def __init__(self, client: OllamaClient) -> None:
        self._client = client

    def chat(
        self,
        user_text: str,
        context_block: str | None = None,
        *,
        model: str | None = None,
    ) -> str:
        messages = [
            {"role": "system", "content": CHAT_PROMPT},
            {"role": "user", "content": self._compose_user_prompt(user_text, context_block)},
        ]
        return self._client.chat(messages=messages, json_mode=False, model=model)

    def chat_stream(
        self,
        user_text: str,
        context_block: str | None = None,
        *,
        model: str | None = None,
    ):
        messages = [
            {"role": "system", "content": CHAT_PROMPT},
            {"role": "user", "content": self._compose_user_prompt(user_text, context_block)},
        ]
        return self._client.chat_stream(messages=messages, model=model)

    def plan(
        self,
        user_text: str,
        context_block: str | None,
        tool_manifest: str,
    ) -> AssistantDecision:
        messages = [
            {
                "role": "system",
                "content": (
                    f"{TOOL_PLANNER_PROMPT}\n\nAvailable tools:\n{tool_manifest}"
                ),
            },
            {
                "role": "user",
                "content": self._compose_user_prompt(user_text, context_block),
            },
        ]
        raw = self._client.chat(messages=messages, json_mode=True)
        return self._parse_decision(raw)

    def respond_with_tool(
        self,
        user_text: str,
        context_block: str | None,
        tool_result: ToolResult,
    ) -> str:
        prompt_parts = [
            self._compose_user_prompt(user_text, context_block),
            f"Tool output:\n{tool_result.to_prompt_block()}",
        ]
        messages = [
            {"role": "system", "content": TOOL_RESPONSE_PROMPT},
            {
                "role": "user",
                "content": "\n\n".join(prompt_parts),
            },
        ]
        return self._client.chat(messages=messages, json_mode=False)

    def infer_intent(
        self,
        user_text: str,
    ) -> tuple[str, str, float] | None:
        messages = [
            {"role": "system", "content": INTENT_FALLBACK_PROMPT},
            {"role": "user", "content": user_text},
        ]
        raw = self._client.chat(messages=messages, json_mode=True)
        payload = self._extract_json(raw)
        if not payload:
            return None

        action = str(payload.get("action", "")).strip().lower()
        target = str(payload.get("target", "")).strip()
        confidence_raw = payload.get("confidence", 0.0)
        try:
            confidence = float(confidence_raw)
        except (TypeError, ValueError):
            confidence = 0.0

        if action not in {"open_app", "open_path", "open_url", "system_query", "chat"}:
            return None
        return action, target, max(0.0, min(1.0, confidence))

    def resolve_model_for_route_label(self, route_label: str) -> str:
        preferred = self._client.config.small_model
        if route_label == "BIG_LLM":
            preferred = self._client.config.large_model
        try:
            if preferred and self._client.has_model(preferred):
                return preferred
        except RuntimeError:
            pass
        return self._client.config.model

    @staticmethod
    def _compose_user_prompt(user_text: str, context_block: str | None) -> str:
        if context_block and context_block.strip():
            return f"Context:\n{context_block.strip()}\n\nUser request:\n{user_text}"
        return user_text

    def _parse_decision(self, raw: str) -> AssistantDecision:
        payload = self._extract_json(raw)
        if payload is None:
            return AssistantDecision(mode=DecisionMode.CHAT, reply=raw.strip())

        mode_value = str(payload.get("mode", "chat")).strip().lower()
        reply = str(payload.get("reply", "")).strip()
        if mode_value == DecisionMode.TOOL.value:
            tool_payload = payload.get("tool")
            if not isinstance(tool_payload, dict):
                return AssistantDecision(mode=DecisionMode.CHAT, reply=reply or raw.strip())
            tool_name = str(tool_payload.get("name", "")).strip()
            arguments = tool_payload.get("arguments", {})
            if not isinstance(arguments, dict):
                arguments = {}
            if not tool_name:
                return AssistantDecision(mode=DecisionMode.CHAT, reply=reply or raw.strip())
            return AssistantDecision(
                mode=DecisionMode.TOOL,
                reply=reply,
                tool_call=ToolCall(name=tool_name, arguments=arguments),
            )
        return AssistantDecision(mode=DecisionMode.CHAT, reply=reply or raw.strip())

    def _extract_json(self, raw: str) -> dict[str, Any] | None:
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
            return None
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if not match:
                return None
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
            return data if isinstance(data, dict) else None


