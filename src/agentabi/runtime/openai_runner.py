"""A generic OpenAI-compatible tool-calling agent.

Works with any OpenAI-compatible endpoint (OpenAI, Azure via gateway, vLLM,
litellm, Ollama, ...). The agent sees exactly the catalog exposed by the
overlay and must finish within ``max_tool_steps``.
"""

from __future__ import annotations

import json
from typing import Any

from openai import AsyncOpenAI

from agentabi.runtime.protocol import AgentRun, ToolSession

SYSTEM_PROMPT = (
    "You are a tool-using agent. Complete the user's task by calling the "
    "provided tools. Call at most one tool per turn. Prefer the most "
    "specific tool for each subtask. When you are done, reply with a short "
    "summary of what you did."
)


class OpenAIRunner:
    """LLM agent loop over an OpenAI-compatible chat completions API."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tool_steps: int = 16,
        system_prompt: str = SYSTEM_PROMPT,
    ):
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tool_steps = max_tool_steps
        self.system_prompt = system_prompt

    def _tools_payload(self, session: ToolSession) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description or "",
                    "parameters": _sanitize_schema(t.input_schema),
                },
            }
            for t in session.tools
        ]

    async def run(self, prompt: str, session: ToolSession) -> AgentRun:
        run = AgentRun(task_id="", success=False)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]
        for _ in range(self.max_tool_steps):
            resp = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self._tools_payload(session),
                temperature=self.temperature,
            )
            msg = resp.choices[0].message
            if not msg.tool_calls:
                run.final_answer = msg.content or ""
                run.success = True  # provisional; evaluator decides final success
                return run
            messages.append(msg.model_dump())
            for tc in msg.tool_calls:
                fn = tc.function
                try:
                    args = json.loads(fn.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                try:
                    result = await session.call(fn.name, args)
                    content = json.dumps(result, default=str)
                except Exception as exc:  # noqa: BLE001 - feed errors back to the model
                    content = f"ERROR: {exc}"
                    run.failure_reason = f"tool_error:{fn.name}"
                messages.append(
                    {"role": "tool", "tool_call_id": tc.id, "content": content}
                )
        run.failure_reason = "max_tool_steps_exceeded"
        return run


def _sanitize_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Drop JSON Schema keywords some OpenAI-compatible endpoints reject."""
    if isinstance(schema, dict):
        return {
            k: _sanitize_schema(v)
            for k, v in schema.items()
            if k not in {"additionalProperties", "$defs", "definitions"}
        }
    if isinstance(schema, list):
        return [_sanitize_schema(v) for v in schema]
    return schema
