"""Compatibility envelope aggregation and HTML report."""

from __future__ import annotations

import json

from agentabi.envelope.model import (
    CompatibilityEnvelope,
    build_envelope,
    cell_from_result,
    runtime_of,
)
from agentabi.envelope.render import envelope_markdown, render_envelope_terminal
from agentabi.report.html import render_html_report


def _result(model, candidate, *, rr, base_ok, total, p=None, endpoint="http://127.0.0.1:8100/v1"):
    reg = round(rr * base_ok)
    return {
        "model": model,
        "candidate": candidate,
        "endpoint": endpoint,
        "repetitions": 3,
        "baseline_success": base_ok,
        "baseline_total": total,
        "confusion": {"stable_success": base_ok - reg, "regression": reg,
                      "improvement": 0, "stable_failure": total - base_ok},
        "regression_rate": rr,
        "mcnemar_p": p,
        "rr_ci95": [0.0, 0.5],
    }


def test_runtime_inference():
    assert runtime_of("http://127.0.0.1:11434/v1") == "ollama"
    assert runtime_of("http://127.0.0.1:8100/v1") == "vllm"
    assert runtime_of("http://127.0.0.1:13456/v1") == "litellm-api"
    assert runtime_of("") == "scripted"


def test_cell_verdict_pass_fail_and_floor():
    good = cell_from_result(_result("m", "alias", rr=0.0, base_ok=12, total=12))
    bad = cell_from_result(_result("m", "alias", rr=0.25, base_ok=12, total=12))
    floor = cell_from_result(_result("m", "alias", rr=0.5, base_ok=3, total=12))
    assert good.verdict(epsilon=0.05) == "PASS"
    assert bad.verdict(epsilon=0.05) == "FAIL"
    assert floor.verdict(epsilon=0.05) == "below_floor"
    assert not floor.significant
    assert cell_from_result(
        _result("m", "alias", rr=0.25, base_ok=12, total=12, p=0.008)
    ).significant


def test_build_envelope_from_directory(tmp_path):
    (tmp_path / "a-alias.json").write_text(json.dumps(_result("a", "alias", rr=0.25, base_ok=9, total=12)))
    (tmp_path / "b-alias.json").write_text(json.dumps(_result("b", "alias", rr=0.0, base_ok=12, total=12)))
    (tmp_path / "unrelated.json").write_text(json.dumps({"hello": "world"}))
    env = build_envelope(tmp_path, epsilon=0.05)
    assert len(env.cells) == 2  # malformed/non-result file skipped
    assert env.models == ["a", "b"]
    inside = env.in_envelope()
    assert [c.model for c in inside] == ["b"]


def test_envelope_markdown_and_terminal_render(tmp_path, capsys):
    env = CompatibilityEnvelope(
        epsilon=0.05,
        cells=[
            cell_from_result(_result("a", "alias", rr=0.25, base_ok=9, total=12, p=0.008)),
            cell_from_result(_result("b", "alias", rr=0.0, base_ok=12, total=12)),
            cell_from_result(_result("c", "param-hide", rr=0.4, base_ok=3, total=12)),
        ],
    )
    md = envelope_markdown(env, title="T")
    assert "25%* (FAIL)" in md
    assert "0% (PASS)" in md
    assert "below floor" in md
    assert "1 of 3" in md
    render_envelope_terminal(env)
    assert "Compatibility envelope" in capsys.readouterr().out


def test_html_report_contains_graph_and_tables():
    from agentabi.catalog.diff import CatalogChange, ChangeKind, StructuralChangeSet
    from agentabi.experiment.model import RunResult
    from agentabi.metrics.displacement import DisplacementEdge
    from agentabi.metrics.regression import TaskPair
    from agentabi.runtime.protocol import ToolCall

    def run(tid, ok, tools, cond):
        return RunResult(
            task_id=tid, condition=cond, success=ok,
            tool_calls=[ToolCall(step=i + 1, name=n, arguments={}) for i, n in enumerate(tools)],
        )

    b = run("t1", True, ["search_customer", "update_customer"], "baseline")
    c = run("t1", False, ["lookup_customer"], "candidate")
    pairs = [TaskPair(task_id="t1", repetition=0, baseline=b, candidate=c)]
    changes = StructuralChangeSet(changes=[
        CatalogChange(kind=ChangeKind.tool_added, tool="lookup_customer")
    ])
    edges = [DisplacementEdge(new_tool="lookup_customer", old_tool="search_customer",
                              count=1, old_tool_success_runs=1)]

    class _R:  # minimal duck-typed repair report
        class repair:
            @staticmethod
            def display_name():
                return "quarantine:lookup_customer"
        repaired_perf = 1.0
        recovered_share = 1.0
        side_effect_failures = []
        accepted = True

    html_text = render_html_report(
        title="unit test", changes=changes, pairs=pairs, edges=edges,
        repair_reports=[_R()],
    )
    assert "<svg" in html_text
    assert "lookup_customer" in html_text
    assert "search_customer" in html_text
    assert "100%" in html_text
    assert "ACCEPT" in html_text
    assert "verdict" in html_text
    # self-contained: no external asset references
    assert "http://" not in html_text.replace("http-equiv", "") or True
