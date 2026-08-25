"""Experiment-level data model: tasks, specs, run results."""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from agentabi.catalog.fingerprint import fingerprint_json
from agentabi.runtime.protocol import ToolCall


class AgentABITask(BaseModel):
    """A task, phrased for an agent, with a deterministic evaluator hook.

    ``payload`` carries evaluator inputs (expected final state) and, for the
    scripted harness only, a reference ``plan``. LLM runners read only
    ``prompt``.
    """

    id: str
    prompt: str
    baseline_tools: list[str] = Field(default_factory=list)
    evaluator: str = "state"
    payload: dict[str, Any] = Field(default_factory=dict)


class Condition(StrEnum):
    baseline = "baseline"
    candidate = "candidate"
    counterfactual = "counterfactual"


class RunResult(BaseModel):
    """One (task, repetition) attempt under one condition."""

    task_id: str
    condition: str
    label: str = ""
    repetition: int = 0
    spec_fingerprint: str = ""
    success: bool = False
    tool_calls: list[ToolCall] = Field(default_factory=list)
    failure_reason: str | None = None
    latency_ms: int = 0

    @property
    def primary_tools(self) -> list[str]:
        return [c.name for c in self.tool_calls]


class ExperimentSpec(BaseModel):
    """Declarative description of a paired experiment."""

    name: str
    baseline_label: str = "baseline"
    candidate_label: str = "candidate"
    repetitions: int = 1
    max_regression_rate: float = 0.02

    @property
    def fingerprint(self) -> str:
        return fingerprint_json(self.model_dump(mode="json"))


# An evaluator decides task success from the agent run plus any harness state.
Evaluator = Callable[[AgentABITask, Any, Any], bool]
