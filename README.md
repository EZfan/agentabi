# AgentABI

**Behavioral compatibility testing for evolving agent toolchains.**

```
                   AgentABI
                      │
      ┌───────────────┼─────────────────┐
      │               │                 │
      ▼               ▼                 ▼
  Catalog Diff    Behavior Diff     Causal Blame
      │               │                 │
      └───────────────┼─────────────────┘
                      ▼
             Compatibility Gate
```

Agent toolchains evolve constantly: tools are added, renamed, re-described,
given or stripped parameters. Schema checkers can tell you *what* changed.
None of them can tell you **what that change did to agent behavior** — which
tasks the agent used to solve and now fails, which change caused it, and
whether reverting that change recovers the lost behavior.

AgentABI is a thin **behavioral compatibility control plane** that answers
exactly those questions:

1. **Catalog diff** — capture and structurally compare the action space an
   agent sees (tools, descriptions, parameter schemas).
2. **Behavior diff** — run the *same* tasks under baseline and candidate
   catalogs (paired execution), and extract per-task regressions.
3. **Counterfactual blame** — for each regression, re-run the candidate
   *minus one change at a time* (and via delta debugging) to compute a
   normalized recovery score per change.
4. **Repair verification** — propose deterministic interventions
   (quarantine / namespace / description disambiguation) and *accept them
   only if re-execution recovers regressions without side effects*.
5. **Compatibility gate** — a pass/fail verdict from explainable primitive
   metrics (regression rate, McNemar p-value, displacement share), not a
   mystery aggregate score.

The core empirical claim it operationalizes:

> **Agent capability is not monotonic in tool-space expansion.**
> `C ⊂ C′` does not imply `Perf(C′) ≥ Perf(C)` — adding an *alias* of an
> existing tool (identical backend functionality, different surface form)
> can alone break tasks the agent used to solve.

## Quickstart

```bash
pip install -e ".[dev]"
agentabi demo                       # full protocol on the built-in CRM fixture
agentabi demo --candidate removal   # try param-hide / removal / description-drift
agentabi demo --repair --strict     # + repair verification; exit 1 on gate FAIL
agentabi demo --html report.html    # self-contained HTML report (interference graph)
agentabi envelope --results-dir experiments/results --epsilon 0.05
                                    # aggregate runs into the compatibility envelope
```

The **compatibility envelope** is the headline artifact: `E(ε) = {(model,
runtime, change) : RR ≤ ε}` — compatibility is a *region in configuration
space*, not a boolean. Aggregated from this repo's own experiments
(`experiments/results/envelope.md`):

```
 model                  runtime      alias  description-drift  param-hide
 glm-4.7                litellm-api  22%*        0%              50%*
 qwen2.5-7b-instruct    vllm         27%*                       45%
 qwen2.5:32b-instruct   ollama        0%                        42%
 llama-3.1-8b / mistral-7b           —  (below competence floor)
```

Use as a GitHub Action (behavioral compatibility gate on your MCP PRs):

```yaml
- uses: EZfan/agentabi@main
  with:
    candidate: alias
    max-regression-rate: "0.02"
    repair: "true"
```

Sample output (deterministic, no API key needed):

```
 Structural changes
 +  lookup_customer

 Paired behavior
 regressions               6
 regression rate        50.0%     allowed 2.0%    McNemar p 0.0312
 verdict: FAIL

 Interference (tool displacement)
 lookup_customer  displaces  search_customer   6 runs   67%

 Counterfactual attribution (regression tasks)
 alias_addition:lookup_customer   candidate 0.0%  reverted 100%  NRS 1.00
 primary culprit: alias_addition:lookup_customer — reverting it recovers
 100% of observed regressions
```

## How it works

```
                 Agent
                   │  sees candidate catalog
                   ▼
            AgentABI Overlay          evolution overlay: MutationSpec
         ┌──────────┴──────────┐      compiled into FastMCP proxies;
   pass-through proxy     alias proxy  the backend is never modified
         └──────────┬──────────┘
                    ▼
             original MCP server / fixture
```

- **Evolution overlay** — candidate catalogs are *overlays*: a declarative
  `MutationSpec` (`alias_addition`, `tool_removal`, `tool_rename`,
  `description_update`, `param_change`) compiled into [FastMCP]
  proxy + tool-transform layers. Underlying functionality is untouched;
  only the agent-visible action space changes. This makes counterfactuals
  cheap and exact.
- **Paired protocol** — same tasks, same runner configuration, fresh state
  per attempt; regressions are per-task flips (`baseline PASS → candidate
  FAIL`), reported as a confusion table with exact McNemar and bootstrap CI.
- **Attribution** — single-change ablation computes
  `NRS(δ) = (Perf(C₁−δ) − Perf(C₁)) / (Perf(C₀) − Perf(C₁))`;
  delta debugging (`ddmin`) minimizes the reproducing change set.
- **Runners** — any agent can drive experiments by implementing
  `AgentRunner`. Ships with a deterministic `ScriptedRunner` (tests, CI,
  demos — no API keys) and an `OpenAIRunner` (any OpenAI-compatible
  endpoint: OpenAI, vLLM, litellm, Ollama).

### Python API

```python
from agentabi.experiment.model import Condition
from agentabi.fixtures.crm import alias_candidate, crm_harness
from agentabi.metrics.regression import pair_runs, regression_rate
from agentabi.overlay.mutations import MutationSpec

harness = crm_harness()
baseline = await harness.run_spec(MutationSpec(label="baseline"),
                                  condition=Condition.baseline)
candidate = await harness.run_spec(alias_candidate(),
                                   condition=Condition.candidate)
print(regression_rate(pair_runs(baseline, candidate)))   # 0.5 on the fixture
```

Using your own MCP server with a real LLM:

```python
from agentabi.experiment.runner import ExperimentHarness, FixtureBundle
from agentabi.runtime.openai_runner import OpenAIRunner

fixture = FixtureBundle(
    backend_factory=lambda: "https://my-mcp-server.example.com/mcp",  # or stdio config
    evaluator=my_evaluator,       # (task, agent_run, state) -> bool
    tasks=my_tasks,               # list[AgentABITask]
)
harness = ExperimentHarness(
    fixture,
    lambda task: OpenAIRunner(model="…", base_url="…", api_key="…"),
)
```

## Repository layout

```
src/agentabi/
├── catalog/      ToolSpec/Catalog, fingerprints, capture, structural diff
├── overlay/      MutationSpec -> FastMCP proxy + transforms (evolution overlay)
├── runtime/      AgentRunner protocol, scripted runner, OpenAI runner
├── experiment/   paired execution harness, RunResult model
├── metrics/      regression/improvement rates, McNemar, bootstrap, displacement
├── attribution/  single-change ablation (NRS), delta debugging
├── report/       rich terminal + markdown reports
├── fixtures/     AgentABI Lab: deterministic CRM fixture + 12 tasks
└── cli.py        agentabi demo | capture | check
```

## Honest limitations (read before citing numbers)

- The **ScriptedRunner is a harness, not evidence.** It models tool selection
  with deterministic lexical affinity so the protocol runs in CI without API
  keys. Claims about *LLM* behavior require an LLM runner (the OpenAI runner
  is included) — that is the Week-1 GO/NO-GO experiment.
- Counterfactual attribution is **experimental attribution** under the paired
  protocol, not statistical causal identification. LLM inference is
  stochastic; pin temperature, use repetitions, and report CIs.
- v0.1 mutation kinds cover the surface-form operators (alias, rename,
  description, param visibility). Backend-behavior mutations (a tool whose
  *implementation* changed) need the runner, not the overlay.
- Displacement edges are computed at the first trajectory divergence; deep
  semantic trajectory alignment is out of scope (see AgentDelta).

## Status

v0.1 — behavioral diff working end-to-end; **Week-1 GO/NO-GO passed on real
LLM runners** (see [docs/week1-results.md](docs/week1-results.md)): adding a
functionally-identical alias regresses GLM-4.7 (RR 22.2%, McNemar p = 0.0078,
NRS = 1.0) **and reproduces fully locally on Qwen2.5-7B via vLLM with a pinned
seed** (RR 25%, p = 0.0078), while Qwen2.5-32B is robust to the alias but
breaks under parameter hiding (RR 41.7%) — compatibility is a property of
(model, change), not of the change alone.

| Milestone | Contents | Status |
|---|---|---|
| v0.1 | catalog capture, overlay, paired execution, RR/IR, CRM fixture, scripted + OpenAI runners | ✅ this repo |
| v0.1+ | Week-1 LLM experiments (GO), experiment CLI | ✅ [results](docs/week1-results.md) |
| v0.2 | GitHub Action (`action.yml`, `--strict` gate), repair verification CLI | ✅ |
| v0.2+ | repair engine: quarantine / namespace / description + empirical acceptance | ✅ [protocol](docs/protocol.md#repair-verification) |
| v0.2+ | compatibility envelope aggregation (`agentabi envelope`), HTML interference-graph report | ✅ |
| v0.3 | progressive disclosure repair, LLM-proposed description repairs (benchmark-verified), envelope CSV export, LangGraph runtime adapter | ✅ |
| v0.3.x | MCP-Atlas / Agent-Diff sandboxes, MAF adapter | ⛔ blocked on environment — see [docs/blocked.md](docs/blocked.md) |
| v0.4 | TAU2 adapter, more runtimes, real historical MCP releases | planned |

See [docs/protocol.md](docs/protocol.md) for metric definitions and
[NON_GOALS.md](NON_GOALS.md) for what AgentABI deliberately is not.

## Development

```bash
pip install -e ".[dev]"
pytest                # full suite, deterministic, no network
ruff check src tests
```

## License

MIT
