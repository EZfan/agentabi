"""Paired experiment execution.

For every (task, repetition) the harness builds a *fresh* backend and overlay,
connects an MCP client, and lets the runner attempt the task. Fresh state per
attempt keeps conditions comparable and makes failures deterministic.

The harness is the unit of reuse for attribution: counterfactual conditions are
just ``run_spec`` calls with ``MutationSpec`` subsets restricted to the
regression tasks.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from typing import Any

from fastmcp import Client, FastMCP

from agentabi.experiment.model import AgentABITask, Condition, RunResult
from agentabi.overlay.mutations import MutationSpec
from agentabi.overlay.server import build_overlay
from agentabi.runtime.session import McpToolSession

BackendFactory = Callable[[], FastMCP | Awaitable[FastMCP]]
StateFactory = Callable[[], Any]
RunnerFactory = Callable[[AgentABITask], Any]


class FixtureBundle:
    """A backend factory + state factory + evaluator + tasks."""

    def __init__(
        self,
        *,
        backend_factory: BackendFactory,
        state_factory: StateFactory | None = None,
        evaluator: Callable[[AgentABITask, Any, Any], bool] | None = None,
        tasks: list[AgentABITask] | None = None,
    ):
        self.backend_factory = backend_factory
        self.state_factory = state_factory or (lambda: None)
        self.evaluator = evaluator or (lambda task, run, state: run.success)
        self.tasks = tasks or []


class ExperimentHarness:
    """Runs conditions against a fixture and returns paired RunResults."""

    def __init__(self, fixture: FixtureBundle, runner_factory: RunnerFactory):
        self.fixture = fixture
        self.runner_factory = runner_factory

    async def run_spec(
        self,
        spec: MutationSpec,
        *,
        condition: Condition | str = Condition.candidate,
        tasks: list[AgentABITask] | None = None,
        repetitions: int = 1,
        session_policy: Any | None = None,
    ) -> list[RunResult]:
        tasks = tasks if tasks is not None else self.fixture.tasks
        results: list[RunResult] = []
        for task in tasks:
            for rep in range(repetitions):
                # fresh runner per attempt: agent state (memory, caches) must
                # not leak across repetitions any more than backend state does
                runner = self.runner_factory(task)
                results.append(
                    await self._run_once(task, runner, spec, condition, rep, session_policy)
                )
        return results

    async def _run_once(
        self,
        task: AgentABITask,
        runner: Any,
        spec: MutationSpec,
        condition: Condition | str,
        rep: int,
        session_policy: Any | None = None,
    ) -> RunResult:
        backend = self.fixture.backend_factory()
        if hasattr(backend, "__await__"):
            backend = await backend
        state = self.fixture.state_factory()
        overlay = await build_overlay(backend, spec)
        started = time.perf_counter()
        try:
            async with Client(overlay) as client:
                session = McpToolSession(client)
                await session.refresh()
                if session_policy is not None:
                    from agentabi.runtime.disclosure import DisclosingSession

                    session = DisclosingSession(session, session_policy)
                    await session.refresh()
                agent_run = await runner.run(task.prompt, session)
        except Exception as exc:  # noqa: BLE001 - one bad attempt must not kill the experiment
            from agentabi.runtime.protocol import AgentRun

            agent_run = AgentRun(
                task_id=task.id, success=False, failure_reason=f"runner_error:{type(exc).__name__}"
            )
            session_calls = []
        else:
            session_calls = session.calls
        latency_ms = int((time.perf_counter() - started) * 1000)
        success = bool(self.fixture.evaluator(task, agent_run, state))
        condition_name = condition.value if isinstance(condition, Condition) else str(condition)
        return RunResult(
            task_id=task.id,
            condition=condition_name,
            label=spec.label,
            repetition=rep,
            spec_fingerprint=_spec_fp(spec),
            success=success,
            tool_calls=session_calls or agent_run.tool_calls,
            failure_reason=agent_run.failure_reason,
            latency_ms=latency_ms,
        )


def _spec_fp(spec: MutationSpec) -> str:
    from agentabi.catalog.fingerprint import fingerprint_json

    return fingerprint_json(spec.model_dump(mode="json"))[:16]
