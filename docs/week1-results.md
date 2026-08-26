# Experiment results (corrected protocol, 2026-08-26)

**Protocol corrections applied before these numbers** (they invalidate parts
of the earlier report):

1. **Alias × schema factorial** — the original `alias` candidate is alias
   addition *with the email parameter hidden*: a composite operator. Results
   below separate pure alias addition from schema deficit.
2. **Task-level statistics** — the experimental unit is the task; repeated
   trials are within-task measurements. All significance below is task-level
   (majority outcome, exact McNemar + sign-flip permutation). Replication-level
   p-values from earlier reports were pseudoreplicated and are retracted.
3. **Sham-controlled attribution** — counterfactual recovery is measured
   against a *candidate replay* on the same regression tasks, not against the
   original candidate run, separating intervention effects from re-roll noise.
4. **Event-aligned interference** — downstream actions after a divergence are
   reported as omissions, not displacement edges.

## The 2×2 factorial (Qwen2.5-7B-Instruct, vLLM, k=3, T=0)

| Cell | Operator | Perf | RR (rep) | task reg/imp | task McNemar p | permutation p |
|---|---|---|---|---|---|---|
| C0 | baseline | 33/36 | — | — | — | — |
| C1 | **pure alias** (full params) | 30/36 | 18.2% | 2 / 1 | **1.0** | 0.75 |
| C2 | **param-hide** on search itself | 18/36 | 45.5% | 5 / 0 | 0.0625 | 0.065 |
| C3 | alias + hidden email on alias | 24/36 | 27.3% | 3 / 0 | 0.25 | 0.25 |

Second model, C1 only: **GLM-4.7 pure alias, k=3: 36/36 vs 36/36, zero
flips** — no measurable effect at all.

## Findings (replacing the earlier headline)

1. **Pure alias addition does not significantly harm these models.** GLM-4.7
   ignores it entirely (0/36 flips); Qwen2.5-7B shows *churn* — 2 task-level
   regressions against 1 improvement, every task-level test far from
   significance. The earlier claim "an alias alone breaks tasks" was
   confounded by the hidden parameter and is **retracted**.
2. **The schema deficit is the driver of harm.** Hiding the email parameter
   on the canonical tool (C2) produces the strongest, most consistent damage
   (15/36 rep-level regressions, 5/12 tasks, task p = 0.0625 at N=12).
3. **Where the deficit lives modulates exposure.** C3 (deficit on the added
   alias, canonical tool intact) sits between C1 and C2: harm occurs exactly
   when the agent selects the deficient alias — selection probability gates
   exposure to the deficit.
4. **Sham-controlled attribution: the recoveries are real.** In every cell,
   replaying the *unchanged* candidate on the regression tasks scores 0.0
   (sham perf), while reverting the responsible change recovers fully
   (NRS_sham = 1.0 in C1/C2/C3). The attribution is not regression-to-mean.
5. **The fixture is underpowered for task-level inference.** Rep-level
   p-values of 0.0039–6e-5 collapse to 0.0625–0.25 with N = 12 tasks. This
   is the strongest argument for Track B (MCP-Atlas, hundreds of tasks).

## Method note on the factorial cells

C2 and C3 differ in *where* the deficit is attached (canonical tool vs
added alias), so the design is "deficit presence × deficit placement" rather
than a strict 2×2 over independent factors. The interpretation above treats
it accordingly.

## Repair verification (re-execute regression tasks)

| Repair | Scripted runner | Qwen2.5-7B (LLM) | Side effects |
|---|---|---|---|
| quarantine (`lookup_customer` off) | **100% recovered, ACCEPT** | **100% recovered, ACCEPT** | none |
| namespace → `legacy_lookup_customer` | 0% recovered, REJECT | **133% recovered, ACCEPT** | none |
| description disambiguation (steering note) | 0% recovered, REJECT | 33% recovered, ACCEPT | none |
| disclosure (hidden from initial view, loadable) | **100% recovered, ACCEPT** | 50% recovered, ACCEPT (k=1) | none |
| LLM-proposed descriptions (3 candidates) | — | 1 accepted (50%), **2 rejected** | none |

Repair effectiveness is runtime-relative — which is why repairs are verified
by re-execution rather than assumed.

## Compatibility envelope (ε = 5%, task-floor 50%)

Aggregated via `agentabi envelope --results-dir experiments/results`
(full matrix with cell detail: `experiments/results/envelope.md`):

```
 model                  runtime      pure-alias  alias  description-drift  param-hide
 glm-4.7                litellm-api    0%*         22%*        0%              50%*
 qwen2.5-7b-instruct    vllm           18%         27%*                       45%*
 qwen2.5:32b-instruct   ollama                     0%                          42%
 m2.7                   litellm-api                38%
 llama-3.1-8b / mistral-7b          —  (below competence floor)
```

* = rep-level descriptive significance only (superseded by the task-level
table above for the corrected runs). "Is this server change compatible?"
has no model-independent answer; the envelope is the answer.

## Reproduce

```bash
vllm serve <path/to/Qwen2.5-7B-Instruct> --served-model-name qwen2.5-7b-instruct \
  --port 8100 --enable-auto-tool-choice --tool-call-parser hermes
python experiments/week1_llm.py --model qwen2.5-7b-instruct \
  --endpoint http://127.0.0.1:8100/v1 --api-key none --candidate pure-alias --reps 3
# candidates: pure-alias | alias | param-hide | removal | description-drift
```

Raw JSON: `experiments/results/*.json`. Historical note: result files
written before 2026-08-26 contain rep-level `mcnemar_p` and prefix-based
displacement; treat those fields as superseded.
