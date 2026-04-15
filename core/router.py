from __future__ import annotations

from dataclasses import dataclass
import re

from core.command_normalization import normalize_command

_EXECUTION_KEYWORDS = ("open", "launch", "start", "close", "run")
_WEB_KEYWORDS = ("search", "latest", "news", "what is", "who is", "current events")
_MEMORY_KEYWORDS = (
    "remember",
    "earlier",
    "previous",
    "we talked",
    "what were we discussing",
    "what were we doing",
    "continue",
    "resume",
    "where we left off",
)
_MULTI_STEP_CONNECTORS = (" and then ", " then ", " after that ", ", then ", " and ")
_MULTI_STEP_ACTION_KEYWORDS = ("open", "launch", "start", "close", "search")
_COMPLEX_CHAT_HINTS = (
    r"\b(explain|analyze|compare|design|architecture|quantum)\b",
    r"\b(step by step|deep dive|trade[- ]?off|in detail|thoroughly)\b",
    r"\b(optimi[sz]e|scalability|performance)\b",
    r"\b(reason deeply|deep reasoning|advanced)\b",
)


@dataclass(slots=True, frozen=True)
class QueryDecision:
    kind: str
    route_label: str
    confidence: float


def _contains_keyword(normalized_text: str, keyword: str) -> bool:
    if " " in keyword:
        return keyword in normalized_text
    return bool(re.search(rf"\b{re.escape(keyword)}\b", normalized_text))


def _contains_any(normalized_text: str, keywords: tuple[str, ...]) -> bool:
    return any(_contains_keyword(normalized_text, keyword) for keyword in keywords)


def _count_hits(normalized_text: str, keywords: tuple[str, ...]) -> int:
    count = 0
    for keyword in keywords:
        if " " in keyword:
            count += normalized_text.count(keyword)
        else:
            count += len(re.findall(rf"\b{re.escape(keyword)}\b", normalized_text))
    return count


def _is_simple_chat(input_text: str) -> bool:
    normalized = normalize_command(input_text)
    if not normalized:
        return True
    if any(re.search(pattern, normalized) for pattern in _COMPLEX_CHAT_HINTS):
        return False
    if normalized.count("?") > 1:
        return False
    return len(normalized.split()) <= 18


def _is_multi_step_query(normalized_text: str) -> bool:
    padded = f" {normalized_text} "
    has_connector = any(connector in padded for connector in _MULTI_STEP_CONNECTORS)
    if not has_connector:
        return False
    action_hits = _count_hits(normalized_text, _MULTI_STEP_ACTION_KEYWORDS)
    return action_hits >= 2


def _decision(
    query_text: str,
    *,
    kind: str,
    route_label: str,
    confidence: float,
) -> QueryDecision:
    print("[ROUTER]", query_text, "->", kind)
    return QueryDecision(kind=kind, route_label=route_label, confidence=confidence)


def classify_query(input_text: str) -> QueryDecision:
    normalized = normalize_command(input_text)
    if not normalized:
        return _decision(
            input_text,
            kind="chat",
            route_label="SMALL_LLM",
            confidence=0.35,
        )

    # Priority: execution > web > memory > multi_step > chat
    if _contains_any(normalized, _EXECUTION_KEYWORDS):
        return _decision(
            input_text,
            kind="execution",
            route_label="COMMAND",
            confidence=0.92,
        )
    if _contains_any(normalized, _WEB_KEYWORDS):
        return _decision(
            input_text,
            kind="web",
            route_label="BIG_LLM",
            confidence=0.90,
        )
    if _contains_any(normalized, _MEMORY_KEYWORDS):
        return _decision(
            input_text,
            kind="memory",
            route_label="SMALL_LLM",
            confidence=0.88,
        )
    if _is_multi_step_query(normalized):
        return _decision(
            input_text,
            kind="multi_step",
            route_label="COMMAND",
            confidence=0.86,
        )

    route_label = "SMALL_LLM" if _is_simple_chat(normalized) else "BIG_LLM"
    return _decision(
        input_text,
        kind="chat",
        route_label=route_label,
        confidence=0.70,
    )


def is_command(input_text: str) -> bool:
    normalized = normalize_command(input_text)
    if not normalized:
        return False
    return _contains_any(normalized, _EXECUTION_KEYWORDS)


def is_resume_request(input_text: str) -> bool:
    normalized = normalize_command(input_text)
    if not normalized:
        return False
    return _contains_any(
        normalized,
        ("continue", "resume", "where we left off", "what were we discussing"),
    )


def route(input_text: str) -> str:
    decision = classify_query(input_text)
    if decision.kind in {"execution", "multi_step"}:
        return "COMMAND"
    return decision.route_label


def is_simple(input_text: str) -> bool:
    return _is_simple_chat(input_text)
