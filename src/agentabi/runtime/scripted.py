"""A deterministic scripted agent.

The scripted runner executes a *reference plan* (a short sequence of steps)
against whatever catalog it is given. At each step it selects a tool by lexical
affinity between the step's **intent** and each tool's name, description, and
parameter names — a deliberately simple, deterministic model of how tool
surface form (names + descriptions) steers agent selection.

This runner exists so the full AgentABI protocol (paired execution, regression
extraction, counterfactual attribution) can run in tests, CI, and demos without
API keys. It is a harness, *not* evidence about LLM behavior — for real
evidence use an LLM runner such as :class:`agentabi.runtime.openai_runner.OpenAIRunner`.

Selection model (documented, deterministic):

- vocabulary = intent tokens (lowercase, punctuation split, light stemming)
  plus adjacent-token joins ("look up" -> "lookup"), so compound tool names
  match natural phrasing
- affinity = 2 * fraction of tool-name tokens matched
            + 1 * fraction of description tokens matched
            + 0.5 * fraction of parameter-name tokens matched
- highest affinity wins; ties break alphabetically

Argument degradation model: when a step needs a parameter the selected tool
does not expose (e.g. an alias hides ``email``), the runner forwards the value
through the tool's generic ``query`` parameter if present — mirroring what a
real agent does when a filter parameter disappears from the interface.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from agentabi.runtime.protocol import AgentRun, ToolSession

_WORD = re.compile(r"[a-z0-9]+")
_PATH = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


def _tokens(text: str) -> list[str]:
    toks = _WORD.findall(text.lower())
    return [_stem(t) for t in toks]


def _stem(tok: str) -> str:
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _vocab(intent: str) -> set[str]:
    it = _tokens(intent)
    bigrams = {a + b for a, b in zip(it, it[1:], strict=False)}
    return set(it) | bigrams


def name_tokens(name: str) -> list[str]:
    return [t for t in name.lower().replace("-", "_").split("_") if t]


def affinity(tool: Any, intent: str) -> float:
    """Lexical affinity between a tool and a step intent."""
    vocab = _vocab(intent)
    nt = name_tokens(tool.name)
    dt = _tokens(tool.description or "")
    pt = [t for p in tool.input_schema.get("properties", {}) for t in name_tokens(p)]
    name_hit = sum(1 for t in nt if t in vocab) / max(len(nt), 1)
    desc_hit = sum(1 for t in dt if t in vocab) / max(len(dt), 1)
    param_hit = sum(1 for t in set(pt) if t in vocab) / max(len(set(pt)), 1)
    return 2.0 * name_hit + 1.0 * desc_hit + 0.5 * param_hit


def resolve_tool(session: ToolSession, intent: str) -> Any | None:
    """Pick the tool with the highest affinity; deterministic tie-breaking."""
    ranked = sorted(session.tools, key=lambda t: (-affinity(t, intent), t.name))
    return ranked[0] if ranked else None


def extract_path(result: Any, path: str) -> tuple[bool, Any]:
    """Tiny JSON-path subset: ``a.b[0].c``. Returns (found, value)."""
    node: Any = result
    for m in _PATH.finditer(path):
        key, idx = m.group(1), m.group(2)
        try:
            if idx is not None:
                node = node[int(idx)]
            else:
                node = node[key]
        except (KeyError, IndexError, TypeError):
            return False, None
    return True, node


class PlanStep(BaseModel):
    """One step of a reference plan."""

    intent: str
    args: dict[str, str] = Field(default_factory=dict)
    extract: dict[str, str] = Field(default_factory=dict)


class ScriptedRunner:
    """Executes a reference plan with a name-biased tool resolver.

    A fresh runner is created per task (see ``scripted_runner_factory``); the
    plan lives in the task payload and is a property of the *harness*, not of
    the system under test.
    """

    def __init__(self, plan: list[PlanStep], *, max_steps: int = 12):
        self.plan = plan
        self.max_steps = max_steps

    async def run(self, prompt: str, session: ToolSession) -> AgentRun:
        run = AgentRun(task_id="", success=False)
        vars: dict[str, Any] = {}
        for step in self.plan[: self.max_steps]:
            tool = resolve_tool(session, step.intent)
            if tool is None:
                run.failure_reason = "no_tool_available"
                return run
            args = self._build_args(tool, step.args, vars)
            try:
                result = await session.call(tool.name, args)
            except Exception as exc:  # noqa: BLE001 - failure is the signal
                run.failure_reason = f"tool_error:{type(exc).__name__}"
                return run
            if not self._extract(step, result, vars, run):
                return run
        run.success = True
        run.final_answer = "plan completed"
        return run

    def _build_args(
        self, tool: Any, step_args: dict[str, str], vars: dict[str, Any]
    ) -> dict[str, Any]:
        props: dict[str, Any] = tool.input_schema.get("properties", {})
        args: dict[str, Any] = {}
        for key, raw in step_args.items():
            value = raw
            if isinstance(raw, str):
                try:
                    value = raw.format(**{k: str(v) for k, v in vars.items()})
                except KeyError:
                    value = raw
            if key in props:
                args[key] = value
            elif "query" in props and "query" not in args:
                # degraded interface: forward the lost filter through `query`
                args["query"] = value
        return args

    def _extract(
        self, step: PlanStep, result: Any, vars: dict[str, Any], run: AgentRun
    ) -> bool:
        for var, path in step.extract.items():
            if isinstance(result, dict) and result.get("count") is not None:
                count = result["count"]
                if count == 0:
                    run.failure_reason = "no_match"
                    return False
                if isinstance(count, int) and count > 1:
                    # multiple candidates and no way to disambiguate further
                    run.failure_reason = "ambiguous_match"
                    return False
            found, value = extract_path(result, path)
            if not found:
                run.failure_reason = f"extraction_failed:{path}"
                return False
            vars[var] = value
        return True
