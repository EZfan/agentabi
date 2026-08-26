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

### vLLM local track (fully self-contained, seed pinned)

Same protocol against `vllm serve` (vLLM 0.11.0, seed 0, bf16, local
weights) — no external API in the loop at all:

| Model | Candidate | Baseline | Candidate | RR | McNemar p | NRS |
|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct (k=3) | alias +hide(email) | 32/36 | 24/36 | **25.0%** | **0.0078** | 1.125 |
| Qwen2.5-7B-Instruct (k=1) | param-hide(email) | 11/12 | 6/12 | 45.5% | 0.0625 | 1.00 |
| Llama-3.1-8B-Instruct (k=3) | alias | 9/36 | 9/36 | — (below competence floor) | — | — |
| Mistral-7B-Instruct-v0.3 (k=3) | alias | 6/36 | 3/36 | — (below competence floor) | — | — |

Reproduce locally:

```bash
vllm serve <path/to/Qwen2.5-7B-Instruct> --served-model-name qwen2.5-7b-instruct \
  --port 8100 --enable-auto-tool-choice --tool-call-parser hermes
python experiments/week1_llm.py --model qwen2.5-7b-instruct \
  --endpoint http://127.0.0.1:8100/v1 --api-key none --candidate alias --reps 3
```

### Repair verification (detect → attribute → repair → verify)

With the repair engine enabled (`--repair`), three deterministic repairs are
proposed against the alias interference and **verified by re-execution**
(Qwen2.5-7B on vLLM, k=3, RR 27.3%, p = 0.0039, NRS = 1.0):

| Repair | Scripted runner | Qwen2.5-7B (LLM) | Side effects |
|---|---|---|---|
| quarantine (`lookup_customer` off) | **100% recovered, ACCEPT** | **100% recovered, ACCEPT** | none |
| namespace → `legacy_lookup_customer` | 0% recovered, REJECT | **133% recovered, ACCEPT** | none |
| description disambiguation (steering note) | 0% recovered, REJECT | 33% recovered, ACCEPT | none |
| disclosure (hidden from initial view, loadable) | **100% recovered, ACCEPT** | 50% recovered, ACCEPT (k=1) | none |
| LLM-proposed descriptions (3 candidates) | — | 1 accepted (50%), **2 rejected** | none |

The last two rows are the v0.3 additions. Disclosure is "quarantine but
loadable": the scripted runner never asks for more tools so it recovers
fully, while the LLM sometimes calls `load_more_tools` and picks the alias
anyway — 50%. The LLM-proposal row shows the contract working as designed:
the model wrote three candidate descriptions and the benchmark empirically
rejected two of them; the accepted one recovered half the regressions.

The same repair menu scores completely differently across runtimes: the
scripted resolver matches tool *names*, so a namespace prefix changes nothing
(it even keeps picking the alias) and descriptions are weak signals; the LLM
reads semantics, so "legacy_" fully demotes the alias (over-recovery beyond
the baseline gap) and the steering note partially redirects it. Repairs are
runtime-relative — which is exactly why AgentABI verifies them by
re-execution instead of trusting the operator's intent.

## Compatibility envelope (ε = 5%)

Aggregated via `agentabi envelope --results-dir experiments/results`
(full matrix with cell detail: `experiments/results/envelope.md`):

```
 model                  runtime      alias  description-drift  param-hide
 glm-4.7                litellm-api  22%*        0%              50%*
 qwen2.5-7b-instruct    vllm         27%*                       45%
 qwen2.5:32b-instruct   ollama        0%                        42%
 m2.7                   litellm-api   38%
 llama-3.1-8b / mistral-7b           —  (below competence floor)
```

Reading: *inside* the envelope at ε = 5% are (GLM-4.7, description-drift),
(Qwen2.5-32B, alias), and the below-floor cells are undefined — meaning the
same `alias` change is compatible with one Qwen model and not with another,
and no model in the matrix tolerates `param-hide`. "Is this server change
compatible?" has no model-independent answer; the envelope is the answer.

## Findings

1. **The core hypothesis holds on real models.** `C ⊂ C′ ⇏ Perf(C′) ≥ Perf(C)`.
   GLM-4.7 at temperature 0 with three repetitions: adding
   `lookup_customer` (forwards to `search_customer`, hides the `email`
   parameter, backend byte-identical) regresses 8/36 attempts. Significance
   p = 0.0078; reverting the single change recovers 100% of regressions.
1b. **It reproduces fully locally.** Qwen2.5-7B-Instruct on vLLM with a
   pinned seed shows the same effect (RR 25%, p = 0.0078) with zero external
   dependencies — fixture, overlay, and model all on one box. NRS = 1.125
   (over-recovery) also demonstrates that T = 0 + seed does not make vLLM
   bit-deterministic across server states; AgentABI's paired protocol
   absorbs this rather than hiding it.
2. **Compatibility is a property of (model, change), not of the change.**
   Qwen2.5-32B is fully robust to the alias (it keeps calling
   `search_customer` with the email filter) yet loses 41.7% under
   param-hide. GLM-4.7 and Qwen2.5-7B are sensitive to both. This is the
   compatibility envelope thesis in miniature.
3. **Attribution separates signal from noise.** MiniMax-M2.7 shows RR = 37.5%
   but NRS = 0.33 — the model is non-deterministic at T = 0, and only a
   third of regressions are attributable to the catalog change. AgentABI's
   counterfactual step distinguishes this from GLM's clean NRS = 1.0.
4. **There is a competence floor, and it is parser-dependent.** On this
   fixture only Qwen (7B and 32B) and GLM-4.7 clear the floor; Llama-3.1-8B
   and Mistral-7B solve ≤ 25% of the *baseline* (both via their strict
   native tool parsers; Llama's `llama3_json` rejects multi-call turns).
   Regression rates are meaningless below the floor — fixture difficulty
   must be calibrated per model tier.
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
