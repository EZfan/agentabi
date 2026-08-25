"""End-to-end example: alias addition induces non-monotonic regression.

Run with the repo's venv:

    python examples/alias_interference/run_demo.py

The candidate catalog adds ``lookup_customer`` — an alias that forwards to
``search_customer`` but hides its ``email`` filter parameter. Backend
functionality is byte-for-byte identical; only the action space evolves.
"""

from __future__ import annotations

import asyncio

from agentabi.attribution.ablation import attribute_regressions
from agentabi.catalog.capture import capture_catalog
from agentabi.catalog.diff import diff_catalogs
from agentabi.experiment.model import Condition
from agentabi.fixtures.crm import alias_candidate, crm_harness
from agentabi.metrics.regression import confusion, pair_runs, regression_rate
from agentabi.metrics.statistics import mcnemar_p
from agentabi.overlay.mutations import MutationSpec
from agentabi.overlay.server import build_overlay


async def main() -> None:
    harness = crm_harness()
    candidate_spec = alias_candidate()

    # 1. paired execution ------------------------------------------------
    baseline = await harness.run_spec(MutationSpec(label="baseline"), condition=Condition.baseline)
    candidate = await harness.run_spec(candidate_spec, condition=Condition.candidate)

    # 2. structural diff ---------------------------------------------------
    base_catalog = await capture_catalog(harness.fixture.backend_factory(), label="baseline")
    cand_catalog = await capture_catalog(
        await build_overlay(harness.fixture.backend_factory(), candidate_spec),
        label=candidate_spec.label,
    )
    print("structural changes:", diff_catalogs(base_catalog, cand_catalog).summary_lines())

    # 3. behavioral diff ----------------------------------------------------
    pairs = pair_runs(baseline, candidate)
    cm = confusion(pairs)
    print(
        f"stable={cm.stable_success}  regressions={cm.regression}  "
        f"improvements={cm.improvement}"
    )
    print(f"regression rate = {regression_rate(pairs):.1%}  (McNemar p={mcnemar_p(pairs):.4f})")

    # 4. counterfactual blame ------------------------------------------------
    report = await attribute_regressions(
        harness, baseline=baseline, candidate_spec=candidate_spec, candidate=candidate
    )
    for r in report.ranked:
        m = r.mutation
        print(f"NRS({m.kind.value}:{m.name or m.target}) = {r.nrs:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
