# Compatibility envelope

`E(ε) = { (model, runtime, change) : RR ≤ 5% }` — 4 of 14 cells are inside the envelope. Cells show RR; `*` marks McNemar p < 0.05; `—` marks below-floor (baseline solved < 50%, verdict undefined).

| model | runtime | alias | description-drift | param-hide | pure-alias |
|---|---|---|---|---|---|
| glm-4.7 | litellm-api | 22%* (FAIL) | 0% (PASS) | 50%* (FAIL) | 0% (PASS) |
| llama-3.1-8b-instruct | vllm | — (below floor) |  |  |  |
| llama3.1:8b-instruct-fp16 | ollama | — (below floor) |  |  |  |
| m2.7 | litellm-api | 38% (FAIL) |  |  |  |
| mistral-7b-instruct-v0.3 | vllm | — (below floor) |  |  |  |
| qwen2.5-7b-instruct | vllm | 27%* (FAIL) |  | 45%* (FAIL) | 18% (FAIL) |
| qwen2.5:32b-instruct-q8_0 | ollama | 0% (PASS) |  | 42% (FAIL) |  |

## Cell detail

| model | runtime | change | k | baseline | regressions | RR | McNemar p | verdict |
|---|---|---|---|---|---|---|---|---|
| glm-4.7 | litellm-api | alias | 3 | 36/36 | 8 | 22.2% | 0.00781 | FAIL |
| glm-4.7 | litellm-api | description-drift | 1 | 12/12 | 0 | 0.0% | 1.0 | PASS |
| glm-4.7 | litellm-api | param-hide | 1 | 12/12 | 6 | 50.0% | 0.03125 | FAIL |
| glm-4.7 | litellm-api | pure-alias | 3 | 36/36 | 0 | 0.0% | 1.0 | PASS |
| llama-3.1-8b-instruct | vllm | alias | 3 | 9/36 | 0 | 0.0% | 1.0 | below_floor |
| llama3.1:8b-instruct-fp16 | ollama | alias | 1 | 3/12 | 0 | 0.0% | 1.0 | below_floor |
| m2.7 | litellm-api | alias | 1 | 8/12 | 3 | 37.5% | 0.625 | FAIL |
| mistral-7b-instruct-v0.3 | vllm | alias | 3 | 6/36 | 3 | 50.0% | 0.25 | below_floor |
| qwen2.5-7b-instruct | vllm | alias | 3 | 33/36 | 9 | 27.3% | 0.00391 | FAIL |
| qwen2.5-7b-instruct | vllm | alias | 1 | 0/0 | 0 | 0.0% | — | PASS |
| qwen2.5-7b-instruct | vllm | param-hide | 3 | 33/36 | 15 | 45.5% | 6e-05 | FAIL |
| qwen2.5-7b-instruct | vllm | pure-alias | 3 | 33/36 | 6 | 18.2% | 0.50781 | FAIL |
| qwen2.5:32b-instruct-q8_0 | ollama | alias | 1 | 12/12 | 0 | 0.0% | 1.0 | PASS |
| qwen2.5:32b-instruct-q8_0 | ollama | param-hide | 1 | 12/12 | 5 | 41.7% | 0.0625 | FAIL |
