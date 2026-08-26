"""Repair verification with a real LLM: disclosure + LLM-proposed descriptions.

Extends the deterministic repair menu with model-generated description
proposals — the LLM proposes, the benchmark decides::

    python experiments/repair_llm.py --model qwen2.5-7b-instruct \
        --endpoint http://127.0.0.1:8100/v1 --api-key none
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

for _var in ("all_proxy", "ALL_PROXY", "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
    os.environ.pop(_var, None)

from agentabi.experiment.model import Condition  # noqa: E402
from agentabi.fixtures.crm import alias_candidate, crm_harness  # noqa: E402
from agentabi.overlay.mutations import MutationSpec  # noqa: E402
from agentabi.repair.llm_proposals import (  # noqa: E402
    openai_proposer,
    propose_description_repairs,
)
from agentabi.repair.repairs import RepairSpec  # noqa: E402
from agentabi.repair.verify import verify_repair  # noqa: E402
from agentabi.runtime.openai_runner import OpenAIRunner  # noqa: E402

RESULTS_DIR = Path(__file__).parent / "results"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5-7b-instruct")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8100/v1")
    parser.add_argument("--api-key", default="none")
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--proposals", type=int, default=3)
    args = parser.parse_args()

    harness = crm_harness()
    harness.runner_factory = lambda task: OpenAIRunner(
        model=args.model, base_url=args.endpoint, api_key=args.api_key,
        temperature=0.0, max_tool_steps=10,
    )
    spec = alias_candidate()

    t0 = time.time()
    baseline = await harness.run_spec(MutationSpec(label="baseline"),
                                      condition=Condition.baseline, repetitions=args.reps)
    candidate = await harness.run_spec(spec, condition=Condition.candidate,
                                       repetitions=args.reps)

    results = {}
    repairs = [
        RepairSpec(kind="disclosure", target="lookup_customer"),
        RepairSpec(kind="quarantine", target="lookup_customer"),
    ]
    # LLM proposes replacement descriptions; benchmark verifies each
    proposer = await openai_proposer(args.model, base_url=args.endpoint,
                                     api_key=args.api_key, temperature=0.7)
    reg_prompts = [
        t.prompt for t in harness.fixture.tasks
        if any(r.task_id == t.id and not r.success for r in candidate)
    ][:3]
    llm_repairs = await propose_description_repairs(
        "lookup_customer", "Look up customer information.", reg_prompts,
        proposer, k=args.proposals,
    )
    print(f"LLM proposed {len(llm_repairs)} descriptions:")
    for r in llm_repairs:
        print(f"  - {r.note}")
    repairs += llm_repairs

    for repair in repairs:
        report = await verify_repair(
            harness, baseline=baseline, candidate_spec=spec, candidate=candidate,
            repair=repair, repetitions=args.reps,
        )
        results[repair.display_name()] = {
            "kind": repair.kind.value,
            "note": repair.note,
            "repaired_perf": report.repaired_perf,
            "recovered_share": report.recovered_share,
            "side_effect_failures": report.side_effect_failures,
            "accepted": report.accepted,
        }
        verdict = "ACCEPT" if report.accepted else "REJECT"
        print(f"{repair.display_name():40s} recovered={report.recovered_share:.0%} "
              f"side_effects={report.side_effect_failures or 'none'} {verdict}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"repair-llm-{args.model.replace('/', '_').replace(':', '_')}.json"
    out.write_text(json.dumps({
        "model": args.model, "endpoint": args.endpoint, "reps": args.reps,
        "candidate": "alias", "repairs": results,
        "elapsed_s": round(time.time() - t0, 1),
    }, indent=2))
    print(f"written to {out}")


if __name__ == "__main__":
    asyncio.run(main())
