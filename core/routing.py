from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(slots=True, frozen=True)
class RouteDecision:
    target: str
    reason: str


_COMPLEX_PATTERNS = (
    r"\b(architect|architecture|design)\b",
    r"\b(compare|trade[- ]?off|pros and cons)\b",
    r"\b(step by step|multi[- ]?step|break down)\b",
    r"\b(optimi[sz]e|performance|scalability)\b",
    r"\b(root cause|debug deeply|investigate)\b",
    r"\b(why|how exactly)\b",
)


def route_task(input_text: str, *, command_detected: bool) -> RouteDecision:
    if command_detected:
        return RouteDecision(
            target="execution_engine",
            reason="deterministic command detected",
        )

    text = " ".join(input_text.lower().split())
    if not text:
        return RouteDecision(target="small_model", reason="empty input fallback")

    if any(re.search(pattern, text) for pattern in _COMPLEX_PATTERNS):
        return RouteDecision(target="large_model", reason="complexity pattern matched")

    words = len(text.split())
    if words >= 28:
        return RouteDecision(target="large_model", reason="long, likely multi-hop query")

    if text.count("?") > 1:
        return RouteDecision(target="large_model", reason="multi-question prompt")

    return RouteDecision(target="small_model", reason="simple conversational request")
