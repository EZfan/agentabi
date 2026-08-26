"""LLM-proposed description repairs — the LLM proposes, the benchmark decides.

The design contract for repair 4 (description disambiguation): a model
generates candidate replacement descriptions for the interfering tool; every
proposal is then put through the same empirical verification as deterministic
repairs (recover regressions, no side effects). The LLM never judges whether
its own fix works.

The proposer is pluggable: pass any async callable producing description
strings. :func:`openai_proposer` uses an OpenAI-compatible endpoint; tests
use deterministic stubs.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable

from openai import AsyncOpenAI

from agentabi.repair.repairs import RepairSpec

Proposer = Callable[[str, str, str, list[str]], Awaitable[list[str]]]

_PROPOSAL_PROMPT = """You are repairing an agent toolchain compatibility problem.

A tool named "{tool}" was added to an agent's tool set, and agents now
misuse it: they pick it for tasks it cannot handle, breaking tasks that
previously worked with an older tool.

Current description of "{tool}":
{description}

A failing task (example):
{example}

Write {k} alternative descriptions for "{tool}". Each must:
- clearly state when NOT to use this tool,
- point to the canonical tool to use instead when appropriate,
- stay under 40 words.

Respond with ONLY a JSON array of {k} strings."""

_JSON_ARRAY = re.compile(r"\[.*\]", re.DOTALL)


async def openai_proposer(
    model: str,
    base_url: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.7,
) -> Proposer:
    """Build a proposer backed by an OpenAI-compatible endpoint."""
    client = AsyncOpenAI(base_url=base_url, api_key=api_key)

    async def propose(
        tool: str, description: str, example: str, _unused: list[str], k: int = 3
    ) -> list[str]:
        resp = await client.chat.completions.create(
            model=model,
            temperature=temperature,
            messages=[
                {
                    "role": "user",
                    "content": _PROPOSAL_PROMPT.format(
                        tool=tool, description=description or "(none)", example=example, k=k
                    ),
                }
            ],
        )
        text = resp.choices[0].message.content or "[]"
        match = _JSON_ARRAY.search(text)
        try:
            items = json.loads(match.group(0) if match else text)
        except json.JSONDecodeError:
            return []
        return [s.strip() for s in items if isinstance(s, str) and s.strip()][:k]

    return propose


async def propose_description_repairs(
    tool: str,
    current_description: str,
    failing_prompts: list[str],
    proposer: Proposer,
    *,
    k: int = 3,
) -> list[RepairSpec]:
    """Generate candidate description repairs for one interfering tool."""
    example = failing_prompts[0] if failing_prompts else "(no failing task available)"
    descriptions = await proposer(tool, current_description, example, failing_prompts[:5], k=k)
    return [
        RepairSpec(
            kind="description_disambiguation",
            target=tool,
            note=note,
            replace_description=True,
            label=f"llm-desc:{tool}#{i + 1}",
        )
        for i, note in enumerate(descriptions)
    ]
