"""Week-1 GO/NO-GO experiment: does tool-space evolution break real LLM agents?

Runs the CRM fixture with real LLM runners (OpenAI-compatible endpoints)
under baseline vs candidate catalogs, then applies the full AgentABI protocol:
paired execution, regression extraction, counterfactual attribution.

Usage::

    python experiments/week1_llm.py --model glm-4.7 --candidate alias
    python experiments/week1_llm.py --model llama3.1:8b-instruct-fp16 \
        --endpoint http://127.0.0.1:11434/v1 --candidate alias --reps 3

Results are appended to experiments/results/<model>-<candidate>.json and a
markdown summary is written next to it.

NOTE: proxy environment variables are stripped at startup — local endpoints
(litellm proxy, ollama) must not be routed through a SOCKS proxy.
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
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")

from agentabi.attribution.ablation import attribute_regressions  # noqa: E402
from agentabi.experiment.model import Condition  # noqa: E402
from agentabi.fixtures.crm import (  # noqa: E402
    alias_candidate,
    crm_harness,
    description_drift_candidate,
    param_hide_candidate,
    pure_alias_candidate,
    removal_candidate,
)
from agentabi.metrics.displacement import displacement_edges  # noqa: E402
from agentabi.metrics.regression import confusion, pair_runs, regression_rate  # noqa: E402
from agentabi.metrics.statistics import bootstrap_rr_ci, mcnemar_p  # noqa: E402
from agentabi.overlay.mutations import MutationSpec  # noqa: E402
from agentabi.runtime.openai_runner import OpenAIRunner  # noqa: E402

CANDIDATES = {
    "pure-alias": pure_alias_candidate,
    "alias": alias_candidate,
    "param-hide": param_hide_candidate,
    "removal": removal_candidate,
    "description-drift": description_drift_candidate,
}

RESULTS_DIR = Path(__file__).parent / "results"


def llm_runner_factory(model: str, endpoint: str, api_key: str, temperature: float):
    def factory(task):
        return OpenAIRunner(
            model=model,
            base_url=endpoint,
            api_key=api_key,
            temperature=temperature,
            max_tool_steps=10,
        )

    return factory


async def run_experiment(
    model: str,
    endpoint: str,
    api_key: str,
    candidate_name: str,
    reps: int,
    temperature: float,
    with_repair: bool = False,
) -> dict:
    harness = crm_harness()
    harness.runner_factory = llm_runner_factory(model, endpoint, api_key, temperature)
    candidate_spec = CANDIDATES[candidate_name]()

    t0 = time.time()
    baseline = await harness.run_spec(
        MutationSpec(label="baseline"), condition=Condition.baseline, repetitions=reps
    )
    candidate = await harness.run_spec(
        candidate_spec, condition=Condition.candidate, repetitions=reps
    )
    elapsed = time.time() - t0

    pairs = pair_runs(baseline, candidate)
    cm = confusion(pairs)
    from agentabi.metrics.statistics import (
        mcnemar_task_level,
        paired_permutation_test,
        task_confusion,
    )

    task_cm = task_confusion(baseline, candidate)
    result = {
        "model": model,
        "endpoint": endpoint,
        "candidate": candidate_name,
        "repetitions": reps,
        "temperature": temperature,
        "baseline_success": sum(1 for r in baseline if r.success),
        "baseline_total": len(baseline),
        "candidate_success": sum(1 for r in candidate if r.success),
        "confusion": cm.model_dump(),
        "regression_rate": round(regression_rate(pairs), 4),
        # task-level (majority) inferential statistics — the unit is the task
        "task_confusion": task_cm.model_dump(),
        "task_mcnemar_p": round(mcnemar_task_level(baseline, candidate), 5),
        "task_permutation_p": round(
            paired_permutation_test(baseline, candidate, n_perm=10000), 5
        ),
        # deprecated rep-level p, kept for continuity with older result files
        "mcnemar_p": round(mcnemar_p(pairs), 5),
        "rr_ci95": [round(x, 4) for x in bootstrap_rr_ci(pairs, n_boot=2000)],
        "displacement": [e.model_dump() | {"weight": round(e.weight, 3)} for e in displacement_edges(pairs)],
        "failures": {
            "baseline": sorted(
                {r.task_id for r in baseline if not r.success}
            ),
            "candidate": sorted(
                (r.task_id, r.failure_reason or "") for r in candidate if not r.success
            ),
        },
        "elapsed_s": round(elapsed, 1),
    }

    if cm.regression > 0:
        report = await attribute_regressions(
            harness, baseline=baseline, candidate_spec=candidate_spec, candidate=candidate,
            repetitions=reps, sham=True,
        )
        result["sham_perf"] = report.sham_perf
        result["attribution"] = [
            {
                "mutation": r.mutation.model_dump(mode="json"),
                "nrs": r.nrs,
                "nrs_sham": r.nrs_sham,
                "counterfactual_perf": r.counterfactual_perf,
            }
            for r in report.ranked
        ]
        if with_repair:
            from agentabi.repair.verify import verify_repairs

            repairs = await verify_repairs(
                harness, baseline=baseline, candidate_spec=candidate_spec,
                candidate=candidate, repetitions=reps,
            )
            result["repairs"] = [
                {
                    "repair": r.repair.model_dump(mode="json"),
                    "repaired_perf": r.repaired_perf,
                    "recovered_share": r.recovered_share,
                    "side_effect_failures": r.side_effect_failures,
                    "accepted": r.accepted,
                }
                for r in repairs
            ]
    return result


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--endpoint", default="http://127.0.0.1:13456/v1",
        help="OpenAI-compatible endpoint (default: local litellm proxy)",
    )
    parser.add_argument("--api-key", default="sk-local")
    parser.add_argument("--candidate", default="alias", choices=sorted(CANDIDATES))
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--repair", action="store_true",
                        help="also verify deterministic repairs (quarantine/namespace/description)")
    args = parser.parse_args()

    print(f"== {args.model} vs {args.candidate} (reps={args.reps}, T={args.temperature})")
    result = await run_experiment(
        args.model, args.endpoint, args.api_key, args.candidate, args.reps,
        args.temperature, with_repair=args.repair,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    slug = args.model.replace("/", "_").replace(":", "_")
    out = RESULTS_DIR / f"{slug}-{args.candidate}.json"
    out.write_text(json.dumps(result, indent=2))

    cm = result["confusion"]
    print(f"baseline {result['baseline_success']}/{result['baseline_total']}  "
          f"candidate {result['candidate_success']}/{result['baseline_total']}")
    print(f"stable={cm['stable_success']} regressions={cm['regression']} "
          f"improvements={cm['improvement']} stable_fail={cm['stable_failure']}")
    print(f"RR={result['regression_rate']:.1%}  McNemar p={result['mcnemar_p']}  "
          f"CI95={result['rr_ci95']}")
    for e in result["displacement"]:
        print(f"displacement: {e['new_tool']} -> {e['old_tool']} ({e['weight']:.0%})")
    for a in result.get("attribution", []):
        m = a["mutation"]
        print(f"attribution: {m['kind']}:{m.get('name') or m.get('target')} NRS={a['nrs']}")
    for r in result.get("repairs", []):
        rp = r["repair"]
        print(f"repair: {rp['kind']}:{rp['target']} recovered={r['recovered_share']:.0%} "
              f"side_effects={r['side_effect_failures'] or 'none'} "
              f"{'ACCEPT' if r['accepted'] else 'REJECT'}")
    print(f"results written to {out} ({result['elapsed_s']}s)")


if __name__ == "__main__":
    asyncio.run(main())
