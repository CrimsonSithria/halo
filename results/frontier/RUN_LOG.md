# Ward Watch frontier comparison and 4-bit CPU edge benchmark

## Summary

Round 2 Qwen3-4B (`Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554` with LoRA adapter `saaaxxx/ward-watch-round2-messy` at `b2a31f978778bc06d43e841574b59aa91cc79b0d`) quantized to 4-bit `Q4_K_M` GGUF (`2,381.6 MiB` on disk) matches its full BF16 scores on both `dev` (`100.0%` strict paired) and `dev-messy` (`96.3%` strict paired) while running on CPU only (`llama.cpp`, `-ngl 0`, `4.71 GiB` peak RSS). On those two splits, both BF16 and 4-bit CPU Round 2 Qwen3-4B outperform all three frontier cloud models scored via Baseten Model APIs (`DeepSeek-V4-Pro-0813`, `GLM-5.4`, and `NVIDIA-Nemotron-3-Ultra-550B-A55B`). On unseen `dev-hard` mechanisms, `DeepSeek-V4-Pro-0813` (`46.3%`) and `GLM-5.4` (`31.5%`) lead Round 2 Qwen3-4B (`24.1%` BF16, `13.0%` Q4_K_M).

No frozen test split was evaluated or tuned on. All evaluations below use the plain prompt, temperature `0.0`, seven-turn cap, and the exact Ward Watch environment and grading code in `probe/eval_ward.py`.

## Scores across Ward Watch dev splits

Each split has 108 cases (54 paired twins): `dev` (`913dcf4e...`), `dev-messy` (`2fc8f300...`), and `dev-hard` (`9e9561ad...`, frozen unseen mechanisms). Values are `strict paired / paired` accuracy (single greedy run per split).

| Model | Precision / runtime | `dev` | `dev-messy` | `dev-hard` (frozen) | API cost |
| --- | --- | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Instruct-2507` (base) | BF16 GPU (prior run) | 1.9% / 13.0% | 1.9% / 14.8% | 0.0% / 0.0% | — |
| `Qwen3-4B` Round 2 (BF16) | BF16 GPU (prior run) | 100.0% / 100.0% | 96.3% / 98.1% | 24.1% / 25.9% | — |
| `Qwen3-4B` Round 2 (`Q4_K_M`) | 4-bit GGUF, CPU only (`-ngl 0`) | 100.0% / 100.0% | 96.3% / 98.1% | 13.0% / 16.7% | $0.00 |
| `deepseek-ai/DeepSeek-V4-Pro-0813` | Baseten Model API | 81.5% / 100.0% | 85.2% / 100.0% | 46.3% / 63.0% | $2.473 |
| `zai-org/GLM-5.4` | Baseten Model API | 51.9% / 100.0% | 53.7% / 100.0% | 31.5% / 98.1% | $1.301 |
| `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B` | Baseten Model API | 50.0% / 94.4% | 37.0% / 83.3% | 0.0% / 44.4% | $1.503 |

## Frontier cloud evaluation details

Evaluator: `probe/eval_frontier.py` against `https://inference.baseten.co/v1/chat/completions` with OpenAI native tool calls, `temperature=0.0`, `max_tokens=2048`, concurrency `3`, and automatic retry/backoff on HTTP 429. Zero malformed tool calls occurred across all nine frontier runs (972 cases total). Total measured Baseten Model API spend was **$5.276**.

| Model | Split | Strict paired | Paired | Missed esc. | False alarm | Wall time | Cost | Output |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `DeepSeek-V4-Pro-0813` | `dev` | 81.5% | 100.0% | 0.0% | 0.0% | 193.1s | $0.564 | [JSON](deepseek-v4-pro-dev.json) |
| `DeepSeek-V4-Pro-0813` | `dev-messy` | 85.2% | 100.0% | 0.0% | 0.0% | 253.6s | $0.874 | [JSON](deepseek-v4-pro-dev-messy.json) |
| `DeepSeek-V4-Pro-0813` | `dev-hard` | 46.3% | 63.0% | 52.8% | 0.0% | 438.8s | $1.034 | [JSON](deepseek-v4-pro-dev-hard.json) |
| `GLM-5.4` | `dev` | 51.9% | 100.0% | 0.0% | 0.0% | 150.6s | $0.415 | [JSON](glm-5.4-dev.json) |
| `GLM-5.4` | `dev-messy` | 53.7% | 100.0% | 0.0% | 0.0% | 180.6s | $0.391 | [JSON](glm-5.4-dev-messy.json) |
| `GLM-5.4` | `dev-hard` | 31.5% | 98.1% | 2.8% | 0.0% | 195.5s | $0.495 | [JSON](glm-5.4-dev-hard.json) |
| `Nemotron-3-Ultra-550B-A55B` | `dev` | 50.0% | 94.4% | 3.4% | 0.0% | 274.5s | $0.536 | [JSON](nemotron-3-ultra-550b-dev.json) |
| `Nemotron-3-Ultra-550B-A55B` | `dev-messy` | 37.0% | 83.3% | 18.8% | 5.3% | 303.0s | $0.472 | [JSON](nemotron-3-ultra-550b-dev-messy.json) |
| `Nemotron-3-Ultra-550B-A55B` | `dev-hard` | 0.0% | 44.4% | 27.8% | 5.6% | 317.4s | $0.494 | [JSON](nemotron-3-ultra-550b-dev-hard.json) |

## 4-bit CPU-only quantization and benchmark

The pinned Round 2 LoRA adapter (`saaaxxx/ward-watch-round2-messy@b2a31f978778bc06d43e841574b59aa91cc79b0d`) was merged into `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554`, converted to F16 GGUF, and quantized with `llama.cpp` to `Q4_K_M` (`2,497,278,912` bytes, `2,381.6 MiB`).

Evaluations ran with `probe/eval_edge_cpu.py` against `llama-server` on CPU only (`-ngl 0`, `--ctx-size 4096`, `--cache-ram 0`, `-fa on`, greedy decoding, `max_new_tokens=320`). Full 108-case splits ran on Modal CPU-only containers (`gpu=None`, `16` threads, `probe/modal_eval_edge_cpu.py`); a 10-case (5-pair) sample also ran locally on a 4-vCPU Xeon host (`4` threads). Zero malformed tool calls, turn-limit hits, or token-limit turns occurred in any run.

| Run | Cases | Threads | Strict / paired | Missed esc. | Gen tok/s | Prompt tok/s | Mean / p95 review | Idle / peak RSS | Output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `dev` (full, Modal CPU) | 108 | 16 | 100.0% / 100.0% | 0.0% | 13.92 | 109.9 | 22.9s / 29.4s | 4,733 / 4,820 MiB | [JSON](../edge/round2-q4_k_m-cpu-dev.json) |
| `dev-messy` (full, Modal CPU) | 108 | 16 | 96.3% / 98.1% | 3.1% | 18.54 | 118.2 | 19.9s / 25.2s | 4,733 / 4,820 MiB | [JSON](../edge/round2-q4_k_m-cpu-dev-messy.json) |
| `dev-hard` (full, Modal CPU) | 108 | 16 | 13.0% / 16.7% | 94.4% | 16.85 | 109.6 | 21.7s / 30.3s | 4,733 / 4,818 MiB | [JSON](../edge/round2-q4_k_m-cpu-dev-hard.json) |
| `dev` (4-vCPU Xeon sample) | 10 | 4 | 100.0% / 100.0% | — | 5.93 | 47.1 | 54.6s / 66.9s | 4,702 / 4,785 MiB | [JSON](../edge/round2-q4_k_m-cpu-4core-sample.json) |

## Private demo deployment

- Baseten custom model deployment (`deploy/baseten-ward-watch-4b/config.yaml`) was attempted and rejected by the account (`Your account does not support deploying custom models. Contact support@baseten.co to enable`). The Truss config is kept in the repository if support enables custom deploys later.
- Round 2 Qwen3-4B is deployed privately on Modal (`deploy/modal_ward_watch_4b.py`, L4 GPU, vLLM `0.11.0`, LoRA adapter `ward-watch-round2`, Hermes tool parser, `requires_proxy_auth=True`):
  - Endpoint: `https://crimsonsithria--ward-watch-qwen3-4b-round2-serve.us-east.modal.run`
  - Unauthenticated requests return HTTP `401`. Callers must send a Modal Proxy Auth token (`Modal-Key` and `Modal-Secret` generated under Modal Workspace Settings > Proxy Auth Tokens, not a CLI token) and select model `ward-watch-round2`.
  - In-container smoke test verified `/health`, `/v1/models` (`['Qwen/Qwen3-4B-Instruct-2507', 'ward-watch-round2']`), and `/v1/chat/completions` (`'OK'`).
