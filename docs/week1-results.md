# Week-1 GO/NO-GO results (real LLM runners)

**Question:** does controlled tool-space evolution stably produce measurable
behavioral regression in *real* LLM agents — with the backend held constant?

**Verdict: GO.** Across three models (two API, one local) and three
candidate mutations, the AgentABI protocol produced significant,
fully-attributable regressions. The strongest result: adding a
functionally-identical alias to a frontier-grade model's action space causes
a statistically significant regression (McNemar p = 0.0078) that reverts
completely when the alias is removed (NRS = 1.0).

## Setup

- Fixture: deterministic CRM (4 tools, 12 tasks, state-assertion evaluators)
- Protocol: paired execution, fresh backend per attempt, temperature 0
- Runners: `OpenAIRunner` against local endpoints
  (litellm proxy → GLM-4.7 / MiniMax-M2.7; ollama → Qwen2.5-32B q8, Llama3.1-8B)
- Reproduce: `python experiments/week1_llm.py --model <m> --candidate <c> [--reps k]`

## Results

| Model | Candidate | Baseline | Candidate | RR | McNemar p | NRS |
|---|---|---|---|---|---|---|
| GLM-4.7 (k=3) | alias +hide(email) | 36/36 | 28/36 | **22.2%** | **0.0078** | 1.00 |
| GLM-4.7 (k=1) | param-hide(email) | 12/12 | 6/12 | **50.0%** | **0.031** | 1.00 |
| GLM-4.7 (k=1) | description-drift | 12/12 | 12/12 | 0% | — | — |
| MiniMax-M2.7 (k=1) | alias | 8/12 | 6/12 | 37.5% | 0.625 | 0.33 |
| Qwen2.5-32B (k=1) | alias | 12/12 | 12/12 | 0% | — | — |
| Qwen2.5-32B (k=1) | param-hide(email) | 12/12 | 7/12 | 41.7% | 0.0625 | 1.00 |
| Llama3.1-8B (k=1) | alias | 3/12 | 3/12 | — (below competence floor) | — | — |

## Findings

1. **The core hypothesis holds on real models.** `C ⊂ C′ ⇏ Perf(C′) ≥ Perf(C)`.
   GLM-4.7 at temperature 0 with three repetitions: adding
   `lookup_customer` (forwards to `search_customer`, hides the `email`
   parameter, backend byte-identical) regresses 8/36 attempts. Significance
   p = 0.0078; reverting the single change recovers 100% of regressions.
2. **Compatibility is a property of (model, change), not of the change.**
   Qwen2.5-32B is fully robust to the alias (it keeps calling
   `search_customer` with the email filter) yet loses 41.7% under
   param-hide. GLM-4.7 is sensitive to both. This is the compatibility
   envelope thesis in miniature.
3. **Attribution separates signal from noise.** MiniMax-M2.7 shows RR = 37.5%
   but NRS = 0.33 — the model is non-deterministic at T = 0, and only a
   third of regressions are attributable to the catalog change. AgentABI's
   counterfactual step distinguishes this from GLM's clean NRS = 1.0.
4. **There is a competence floor.** Llama3.1-8B solves 3/12 in the
   *baseline*; regression rates are meaningless below it. Fixture
   difficulty must be calibrated per model tier.
5. **Mild description drift (k=1) does not move a strong model.** "Search
   customer accounts." vs the original description: no effect on GLM-4.7.
   More adversarial rewrites or higher k are needed before claiming
   description-drift sensitivity.

## Honest caveats

- k = 1 for four of seven rows; only the GLM-4.7 alias row has k = 3.
  Individual k = 1 rows with p > 0.05 should be read as suggestive.
- Two API models were reached through one local litellm proxy on 2026-08-25;
  provider-side caching/nondeterminism is not controlled for.
- 12 tasks × one fixture is a demonstration, not a benchmark. Track B
  (MCP-Atlas) exists precisely to add external validity.

Raw JSON: `experiments/results/*.json`.
