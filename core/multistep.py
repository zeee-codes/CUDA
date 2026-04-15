from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable


@dataclass(slots=True, frozen=True)
class WorkflowStep:
    index: int
    text: str
    kind: str
    route_label: str


@dataclass(slots=True, frozen=True)
class WorkflowPlan:
    input_text: str
    understood_text: str
    steps: tuple[WorkflowStep, ...]

    @property
    def is_multistep(self) -> bool:
        return len(self.steps) > 1


@dataclass(slots=True, frozen=True)
class StepObservation:
    step: WorkflowStep
    success: bool
    output: str


@dataclass(slots=True, frozen=True)
class WorkflowSummary:
    successful_steps: int
    total_steps: int
    failed_step_index: int | None = None

    @property
    def completed_steps(self) -> int:
        return self.successful_steps

    @property
    def all_succeeded(self) -> bool:
        return (
            self.total_steps > 0
            and self.successful_steps == self.total_steps
            and self.failed_step_index is None
        )


@dataclass(slots=True, frozen=True)
class WorkflowResult:
    plan: WorkflowPlan
    observations: tuple[StepObservation, ...]
    summary: WorkflowSummary
    response: str


class MultiStepOrchestrator:
    _CHAIN_CONNECTORS: tuple[tuple[str, str | None], ...] = (
        (" and then ", None),
        (" then ", None),
        (" and search for ", "search for "),
        (" and search ", "search "),
    )
    _TRAILING_CONNECTORS: tuple[str, ...] = (
        "and then",
        "then",
        "after that",
        "next",
        "and search for",
        "and search",
    )

    def __init__(
        self,
        classify_step: Callable[[str], tuple[str, str]] | None = None,
    ) -> None:
        self._classify_step = classify_step or (lambda _text: ("chat", "SMALL_LLM"))

    def execute(
        self,
        input_text: str,
        *,
        execute_step: Callable[[WorkflowStep], tuple[bool, str]],
    ) -> WorkflowResult:
        understood_text = self.understand(input_text)
        plan = self.decide(understood_text, original_input=input_text)
        observations = self.act(plan, execute_step=execute_step)
        summary = self.observe(plan, observations)
        response = self.respond(plan, observations, summary)
        return WorkflowResult(
            plan=plan,
            observations=observations,
            summary=summary,
            response=response,
        )

    @staticmethod
    def understand(input_text: str) -> str:
        return " ".join(input_text.strip().split())

    def decide(self, understood_text: str, *, original_input: str | None = None) -> WorkflowPlan:
        fragments = self.split_chain(understood_text)
        steps: list[WorkflowStep] = []
        for index, fragment in enumerate(fragments, start=1):
            kind, route_label = self._classify_step(fragment)
            normalized_kind = (kind or "chat").strip() or "chat"
            if normalized_kind == "multi_step":
                normalized_kind = "chat"
            steps.append(
                WorkflowStep(
                    index=index,
                    text=fragment,
                    kind=normalized_kind,
                    route_label=(route_label or "SMALL_LLM").strip(),
                )
            )

        return WorkflowPlan(
            input_text=original_input if original_input is not None else understood_text,
            understood_text=understood_text,
            steps=tuple(steps),
        )

    @staticmethod
    def act(
        plan: WorkflowPlan,
        *,
        execute_step: Callable[[WorkflowStep], tuple[bool, str]],
    ) -> tuple[StepObservation, ...]:
        observations: list[StepObservation] = []
        for step in plan.steps:
            success, output = execute_step(step)
            observations.append(
                StepObservation(
                    step=step,
                    success=bool(success),
                    output=str(output).strip(),
                )
            )
            if not success:
                break
        return tuple(observations)

    @staticmethod
    def observe(
        plan: WorkflowPlan,
        observations: tuple[StepObservation, ...],
    ) -> WorkflowSummary:
        failed_step_index = next((item.step.index for item in observations if not item.success), None)
        successful_steps = sum(1 for item in observations if item.success)
        return WorkflowSummary(
            successful_steps=successful_steps,
            total_steps=len(plan.steps),
            failed_step_index=failed_step_index,
        )

    @classmethod
    def respond(
        cls,
        plan: WorkflowPlan,
        observations: tuple[StepObservation, ...],
        summary: WorkflowSummary,
    ) -> str:
        if not observations:
            return ""
        if not plan.is_multistep:
            return observations[0].output

        lines = ["Workflow summary:"]
        for observation in observations:
            step_label = f"Step {observation.step.index} ({observation.step.text})"
            if observation.output:
                lines.append(f"{step_label}: {cls._compact_output(observation.output)}")
            else:
                lines.append(step_label)

        lines.append(f"Completed {summary.successful_steps}/{summary.total_steps} steps.")
        if summary.failed_step_index is not None:
            lines.append(f"Stopped at step {summary.failed_step_index}.")
        return "\n".join(lines).strip()

    @classmethod
    def split_chain(cls, normalized_text: str) -> list[str]:
        cleaned = cls._strip_trailing_connector(cls.understand(normalized_text))
        if not cleaned:
            return []

        pieces: list[str] = []
        pending = [cleaned]
        while pending:
            segment = cls._strip_trailing_connector(pending.pop(0))
            if not segment:
                continue

            split_result = cls._split_once(segment)
            if split_result is None:
                compact = segment.strip(" ,.;")
                if compact:
                    pieces.append(compact)
                continue

            left, right = split_result
            if left:
                pieces.append(left)
            if right:
                pending.insert(0, right)

        return pieces

    @classmethod
    def _split_once(cls, segment: str) -> tuple[str, str] | None:
        matches: list[tuple[int, int, str, str | None]] = []
        for connector, right_prefix in cls._CHAIN_CONNECTORS:
            connector_index = segment.find(connector)
            if connector_index >= 0:
                matches.append((connector_index, -len(connector), connector, right_prefix))
        if not matches:
            return None

        _, _, connector, right_prefix = min(matches)
        left, right = segment.split(connector, maxsplit=1)
        left_value = left.strip(" ,.;")
        right_value = right.strip(" ,.;")
        if right_prefix and right_value and not right_value.startswith("search "):
            right_value = f"{right_prefix}{right_value}"
        return left_value, right_value

    @classmethod
    def _strip_trailing_connector(cls, segment: str) -> str:
        cleaned = segment.strip()
        if not cleaned:
            return ""

        changed = True
        while changed:
            changed = False
            for connector in cls._TRAILING_CONNECTORS:
                pattern = rf"\s+{re.escape(connector)}\s*$"
                updated = re.sub(pattern, "", cleaned, flags=re.IGNORECASE).strip()
                if updated != cleaned:
                    cleaned = updated
                    changed = True
                    break
        return cleaned

    @staticmethod
    def _compact_output(text: str, *, limit: int = 220) -> str:
        compact = " ".join(text.split())
        if len(compact) <= limit:
            return compact
        return f"{compact[: limit - 1].rstrip()}…"

