# Architecture

## The one diagram

```
                             AgentABI

                 ┌──────────────────────┐
                 │  ExperimentHarness   │   paired execution, fresh state
                 └──────────┬───────────┘   per attempt
               ┌────────────┴────────────┐
               ▼                         ▼
        baseline spec             candidate spec (MutationSpec)
               │                         │
               ▼                         ▼
      FastMCP proxy A          FastMCP proxy B + transforms
      pass-through             (alias proxies: renamed clone,
                                everything else disabled)
               │                         │
               └────────────┬────────────┘
                            ▼
                    original MCP server        never modified
                            ▼
                  AgentRunner (scripted / OpenAI / …)
                            ▼
              RunResult ──► metrics ──► attribution ──► report/gate
```

## Layers and responsibilities

| Layer | Module | Owns |
|---|---|---|
| Catalog | `agentabi.catalog` | ToolSpec/Catalog models, canonical fingerprints, capture, structural diff |
| Overlay | `agentabi.overlay` | MutationSpec → FastMCP proxy + tool transforms |
| Runtime | `agentabi.runtime` | AgentRunner protocol, MCP-backed tool session, scripted + OpenAI runners |
| Experiment | `agentabi.experiment` | paired harness, RunResult, fixture bundle |
| Metrics | `agentabi.metrics` | confusion, RR/IR, McNemar, bootstrap, displacement |
| Attribution | `agentabi.attribution` | single-change ablation (NRS), ddmin |
| Reporting | `agentabi.report` | terminal (rich), markdown |
| Fixtures | `agentabi.fixtures` | deterministic CRM lab (Track A) |

## Key invariants

1. **The backend is never modified.** All evolution happens in the overlay,
   so counterfactuals (`candidate minus δ`) are exact and cheap — recompile
   the spec, re-run the tasks.
2. **Every comparison is paired.** No aggregate-vs-aggregate accuracy
   claims anywhere in the codebase.
3. **Everything comparable gets a fingerprint.** Tools, catalogs, and specs
   hash over canonical JSON, so run artifacts can be deduplicated and
   attributed offline.
4. **Evaluators are deterministic.** Task success is asserted on final
   backend state, not judged by an LLM.

## Two experimental tracks

- **Track A — AgentABI Lab (in repo):** deterministic fixtures (CRM today)
  with state-assertion evaluators. Causality is exact; external validity is
  limited by construction.
- **Track B — external validity (planned):** MCP-Atlas Docker environments
  and 500 public tasks, reached through the same overlay; Agent-Diff
  deterministic state sandboxes for third-party APIs.

## Runner contract

```python
class AgentRunner(Protocol):
    async def run(self, prompt: str, session: ToolSession) -> AgentRun: ...
```

The harness owns the MCP connection to the overlay and hands the runner a
`ToolSession` (`.tools` + `async .call(name, args)`). The runner decides
*how* to act; the harness decides *what happened* (evaluator). New runtimes
(Microsoft Agent Framework, LangGraph, …) are adapters over this contract.
