"""Compatibility envelope: compatibility is a region, not a boolean.

The envelope aggregates paired-experiment results over (model, runtime,
candidate change) triples::

    E(ε) = { (m, r, c) : RR(m, r, c) ≤ ε }

A cell is *in the envelope* at threshold ε when its regression rate is
within tolerance. Cells whose baseline run solved too few tasks (default
< 50%) are marked ``below_floor`` — regression rates are meaningless when
the agent could not solve the baseline in the first place.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field


def runtime_of(endpoint: str) -> str:
    """Infer the serving stack from the endpoint (documented heuristic)."""
    if "11434" in endpoint:
        return "ollama"
    if "8100" in endpoint:
        return "vllm"
    if "13456" in endpoint:
        return "litellm-api"
    if not endpoint:
        return "scripted"
    return endpoint


class EnvelopeCell(BaseModel):
    model: str
    runtime: str
    candidate: str
    repetitions: int = 1
    baseline_success: int = 0
    baseline_total: int = 0
    regressions: int = 0
    regression_rate: float = 0.0
    mcnemar_p: float | None = None
    rr_ci95: list[float] = Field(default_factory=list)
    source: str = ""

    @property
    def baseline_perf(self) -> float:
        return self.baseline_success / self.baseline_total if self.baseline_total else 0.0

    @property
    def significant(self) -> bool:
        return self.mcnemar_p is not None and self.mcnemar_p < 0.05

    def verdict(self, epsilon: float, floor: float = 0.5) -> str:
        if self.baseline_total and self.baseline_perf < floor:
            return "below_floor"
        return "PASS" if self.regression_rate <= epsilon else "FAIL"


class CompatibilityEnvelope(BaseModel):
    epsilon: float
    floor: float = 0.5
    cells: list[EnvelopeCell] = Field(default_factory=list)

    @property
    def models(self) -> list[str]:
        return sorted({c.model for c in self.cells})

    @property
    def candidates(self) -> list[str]:
        return sorted({c.candidate for c in self.cells})

    def in_envelope(self) -> list[EnvelopeCell]:
        return [c for c in self.cells if c.verdict(self.epsilon, self.floor) == "PASS"]

    def to_csv(self) -> str:
        """Flat CSV export: one row per cell, verdicts included."""
        lines = [
            "model,runtime,candidate,k,baseline_success,baseline_total,"
            "regressions,regression_rate,mcnemar_p,rr_ci_lo,rr_ci_hi,verdict,source"
        ]
        for c in sorted(self.cells, key=lambda x: (x.model, x.candidate)):
            lo = f"{c.rr_ci95[0]}" if len(c.rr_ci95) > 0 else ""
            hi = f"{c.rr_ci95[1]}" if len(c.rr_ci95) > 1 else ""
            lines.append(
                f"{c.model},{c.runtime},{c.candidate},{c.repetitions},"
                f"{c.baseline_success},{c.baseline_total},{c.regressions},"
                f"{c.regression_rate},{c.mcnemar_p if c.mcnemar_p is not None else ''},"
                f"{lo},{hi},{c.verdict(self.epsilon, self.floor)},{c.source}"
            )
        return "\n".join(lines) + "\n"

    def matrix(self) -> list[list[str]]:
        """(model × candidate) grid of verdicts for display."""
        return [
            [
                next(
                    (
                        f"{c.regression_rate:.0%}"
                        if c.verdict(self.epsilon, self.floor) != "below_floor"
                        else "—"
                    )
                    for c in self.cells
                    if c.model == m and c.candidate == cand
                )
                or ""
                for cand in self.candidates
            ]
            for m in self.models
        ]


def cell_from_result(result: dict, source: str = "") -> EnvelopeCell:
    """Build a cell from a week1_llm.py result JSON (dict)."""
    confusion = result.get("confusion", {})
    return EnvelopeCell(
        model=result["model"],
        runtime=runtime_of(result.get("endpoint", "")),
        candidate=result.get("candidate", "?"),
        repetitions=result.get("repetitions", 1),
        baseline_success=result.get("baseline_success", 0),
        baseline_total=result.get("baseline_total", 0),
        regressions=confusion.get("regression", 0),
        regression_rate=result.get("regression_rate", 0.0),
        mcnemar_p=result.get("mcnemar_p"),
        rr_ci95=result.get("rr_ci95", []),
        source=source,
    )


def build_envelope(
    results_dir: str | Path, epsilon: float = 0.05, floor: float = 0.5
) -> CompatibilityEnvelope:
    """Aggregate every result JSON in a directory into an envelope."""
    cells: list[EnvelopeCell] = []
    for path in sorted(Path(results_dir).glob("*.json")):
        try:
            data = json.loads(path.read_text())
            cells.append(cell_from_result(data, source=path.name))
        except (json.JSONDecodeError, KeyError):
            continue  # not a week1 result file — skip
    return CompatibilityEnvelope(epsilon=epsilon, floor=floor, cells=cells)
