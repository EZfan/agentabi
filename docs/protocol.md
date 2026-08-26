# Experiment protocol & metric definitions

## Paired execution

Every experiment runs the same task set under two *conditions*:

- **baseline** — the current catalog `C₀` (pass-through overlay, identity
  mutation spec)
- **candidate** — the evolved catalog `C₁ = overlay(C₀, Δ)` where `Δ` is a
  `MutationSpec`

Both conditions use the same runner configuration (model, temperature,
system prompt), the same task prompts, and a **fresh backend state per
attempt** so outcomes are reproducible and never leak across tasks.

Repetitions: CI mode uses `repetitions = 1` with `temperature = 0`;
research mode uses `repetitions ≥ 3` and reports uncertainty.

## Confusion table and rates

Each (task, repetition) pair falls into exactly one cell:

```
                 candidate
              pass      fail
    baseline ┌─────────┬─────────┐
    pass     │    a    │    b    │   b = regressions
    fail     │    c    │    d    │   c = improvements
              └─────────┴─────────┘
```

- **Regression Rate** `RR = b / (a + b)` — of the tasks the baseline solved,
  the share the candidate breaks. This is the primary gate metric.
- **Improvement Rate** `IR = c / (c + d)` — evolution can also help.

## Significance and uncertainty

- **Exact McNemar** on the discordant counts `(b, c)`:
  `p = 2 · Σ_{i≤min(b,c)} C(n, i) / 2ⁿ` with `n = b + c`.
- **Bootstrap CI for RR** — percentile bootstrap over task-level resampling
  (clustered by task id so repetitions of one task stay together), default
  2000 resamples.

## Tool displacement (interference edges)

For each regression pair, find the first trajectory step where baseline and
candidate differ; over the prefixes up to that step:

```
gained = tools(candidate) − tools(baseline)
lost   = tools(baseline) − tools(candidate)
edge   gained → lost, weight = N(gained, lost | regression) / N(lost | baseline success)
```

The weight reads as "the share of the old tool's successful usage that the
new tool displaced" — the edge weight of the interference graph.

## Counterfactual attribution

For each change `δ ∈ Δ`:

```
Recovery(δ) = Perf(C₁ − δ) − Perf(C₁)
NRS(δ)      = Recovery(δ) / (Perf(C₀) − Perf(C₁))
```

`Perf` is the success rate over **regression tasks only** (re-run from
scratch with fresh state). `NRS ∈ [0, 1]` reads as "fraction of the observed
regression recovered by reverting this single change". With multiple changes,
**ddmin** (Zeller-style delta debugging) finds a 1-minimal subset `Δ*` that
still reproduces the regression, using real experiments as the predicate.

**Honesty note.** This is *experimental attribution* under a paired
intervention protocol — strong evidence, but not statistical causal
identification. LLM rollouts are stochastic; pin what you can, repeat what
you cannot, and report the CIs.

## Compatibility gate

```
compatibility:
  max_regression_rate: 0.02      # RR must be ≤ this
```

Verdicts come from the primitive metrics directly. There is intentionally
**no aggregate score**.

## Repair verification

Repairs are *interventions on the candidate catalog* that try to recover
regressions without reverting the evolution. v0.3 ships four operators:

- ``quarantine`` — disable the interfering tool
- ``namespace`` — rename with a discouraging prefix (``legacy_``)
- ``description_disambiguation`` — replace or append a steering description
- ``disclosure`` — hide the tool from the agent's initial view but keep it
  loadable via a synthetic ``load_more_tools`` meta tool (progressive
  disclosure as a client-side catalog policy; the transport still accepts
  hidden tools, the agent just is not shown them)

Additionally, **LLM-proposed description repairs** follow the strict
contract: a model *proposes* candidate replacement descriptions
(:mod:`agentabi.repair.llm_proposals`), and every proposal goes through the
same empirical verification. The LLM never judges whether its own fix works.

A repair is **accepted** only if it passes two empirical checks:

1. *Recovery* — re-running the regression tasks under the repaired catalog
   closes a positive share of the candidate-vs-baseline gap
   (``recovered_share``, NRS-style).
2. *No side effects* — re-running the previously-passing tasks under the
   repaired catalog breaks none of them (catches over-firing quarantines).

The check is runtime-relative, and this is the point: for the CRM alias
interference, the scripted resolver accepts only quarantine and disclosure
(namespace and description repairs score 0 — it matches names, not
semantics), while Qwen2.5-7B accepts namespace at 133% recovery (it
understands "legacy") and description at 33%. Repairs are never assumed —
they are re-executed.

## Planned: compatibility envelope

With several models × runtimes × catalog policies, the envelope is

```
E = { (m, r, c) : RR(m, r, c) < ε }
```

i.e. "compatible" is a region in configuration space, not a boolean.
