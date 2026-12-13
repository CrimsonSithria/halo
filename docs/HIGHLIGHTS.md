# Ward Watch — Halo Competition Highlights & Documentation Index

**Team lead:** @CrimsonSithria
**Tracks:** `ft-hf` (branch `work`), `ft-mistral` (branch `ft-mistral`), and partner tracks `white-circle`, `modal`, `baseten`
**Status:** Draft (`final_review: false`, nothing published externally yet; hard cutoff Sun Dec 13, 11:59 PM PT)

---

## Headline Highlights

1. **4B model beats three frontier cloud models on strict paired accuracy — even in 4-bit on CPU.**
   Fine-tuned with Halo SFT (`Qwen/Qwen3-4B-Instruct-2507`, Round 2 messy), our `ft-hf` entry jumped from **1.9% -> 100.0%** strict paired accuracy on `dev` (54/54 across 3 greedy seeds) and **1.9% -> 96.3%** on `dev-messy` (52/54). Quantized to a **2.33 GiB `Q4_K_M` GGUF** running on CPU alone (`llama.cpp -ngl 0`, <4.8 GiB peak RSS, $0 API cost), it kept **100.0% `dev` / 96.3% `dev-messy`** — beating `DeepSeek-V4-Pro-0813` (81.5% / 85.2%), `GLM-5.4` (51.9% / 53.7%), and `Nemotron-3-Ultra-550B` (50.0% / 37.0%) on strict paired accuracy.

2. **Genuine fact extraction, not template memorization (`dev-paraphrased`).**
   Using Baseten Model APIs (`zai-org/GLM-5.4`, $0.17), we rewrote **1,312 / 1,414** `dev` shift notes (92.8% fact-survival, 0.579 mean lexical Jaccard distance). Round 2 messy retained **94.4% strict paired accuracy** (0% false alarms, 0% invented corrections, 0 malformed calls) vs **0.0%** for the untuned base.

3. **Second track (`ft-mistral`) clears the 30-point hard-dev transfer gate and fixes retention.**
   On branch `ft-mistral`, `Ministral-3-8B-Instruct-2512-BF16` trained with language-tower LoRA + 384 pinned Databricks Dolly 15k replay rows (`dolly-v1`, Modal H200, $5.08) reached **100.0% `dev`**, **98.1% `dev-messy`** (53/54), and **33.3% strict `dev-hard`** (18/54, all `allowed_partial`), beating Round 2 messy and trailing only `DeepSeek-V4-Pro-0813` (46.3%) on unseen hard rules.

4. **Zero general-capability regressions on either locked entry.**
   Both locked adapters improved over their same-job bases on all four fixed screens (IFEval strict, MMLU-Pro subset, GSM8K subset, BFCL v3 simple tool-call proxy), with zero data overlap across all 8 frozen evaluation splits (max token-trigram Jaccard 0.2036).

5. **White Circle `view: full` conduct audit & 2-arm Offline GRPO.**
   Four Ward Watch conduct policies in White Circle (`6bc9a1bc-30ed-4739-98b9-604082c23f7a`) scored 319 full multi-turn trajectories (100.0% recall / 93.9% F1 on `ward-unverified-chart-skim`), flipping the reward ranking so `full_review` beats `lazy_skim` (1.648 vs 1.319). Controlled 2-arm Halo Offline GRPO on Modal H200 eliminated unpreloaded chart skimming (`100.0% -> 0.0%`) and lifted unpreloaded paired accuracy by `+22.2` to `+29.6` pp, while exposing an honest preloaded strict-accuracy tradeoff.

6. **Rigorous negative results documented, not swept under the rug.**
   Across 10+ Qwen3-4B and Ministral-3-8B experiments — including offline GRPO, Claude Sonnet 4.6 adversarial red-team SFT (99.3% attack success rate, 31.5%–33.3% hard dev), and explicit verify-loop SFT (100.0% reasoning-to-action agreement across 246/246 hard-dev turns, 35.2% non-strict hard dev) — every promotion decision is backed by frozen-split per-case JSON in git.

---

## Head-to-Head Scorecard

Strict paired accuracy (`strict / non-strict` where shown; plain prompt, greedy decoding):

| Model | Track / Runtime | `dev` | `dev-messy` | `dev-paraphrased` | `dev-hard` | General Screens (vs Base) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `Qwen3-4B` base | BF16 GPU | 1.9% / 13.0% | 1.9% / 14.8% | 0.0% / 14.8% | 0.0% / 0.0% | Baseline |
| **`Qwen3-4B` Round 2 messy (locked `ft-hf`)** | BF16 GPU | **100.0%** / 100.0% | **96.3%** / 98.1% | **94.4%** / 94.4% | 24.1% / 25.9% | **4/4 up** |
| **`Qwen3-4B` Round 2 messy (`Q4_K_M`)** | 4-bit CPU (`llama.cpp`) | **100.0%** / 100.0% | **96.3%** / 98.1% | — | 13.0% / 16.7% | Same weights |
| `Ministral-3-8B` base | BF16 GPU | 3.7% | 9.3% | — | 0.0% | Baseline |
| **`Ministral-3-8B` `dolly-v1` (locked `ft-mistral`)** | BF16 GPU (Modal) | **100.0%** | **98.1%** | — | **33.3%** | **4/4 up** |
| `DeepSeek-V4-Pro-0813` | Baseten API ($2.47) | 81.5% / 100.0% | 85.2% / 100.0% | — | **46.3%** / 63.0% | Frontier API |
| `GLM-5.4` | Baseten API ($1.30) | 51.9% / 100.0% | 53.7% / 100.0% | — | 31.5% / 98.1% | Frontier API |
| `Nemotron-3-Ultra-550B` | Baseten API ($1.50) | 50.0% / 94.4% | 37.0% / 83.3% | — | 0.0% / 44.4% | Frontier API |

### General Capability Screens (Same-Job Base -> Locked Entry)

| Screen | Qwen3-4B (`ft-hf`) | Ministral-3-8B (`ft-mistral`) |
| --- | ---: | ---: |
| IFEval strict | 425/541 -> **446/541** | 299/541 -> **307/541** |
| MMLU-Pro subset | 115/280 -> **128/280** | 131/280 -> **134/280** |
| GSM8K subset | 164/200 -> **176/200** | 118/200 -> **147/200** |
| BFCL v3 simple proxy | 91/100 -> **92/100** | 86/100 -> **94/100** |

---

## Partner Tracks & Infrastructure

- **White Circle (`white-circle`):** Halo SFT/GRPO trainer, `hopper-1.3.0` image, 4 conduct policies + `halo-grpo` condition (`training/whitecircle_policies.json`), 319 `view: full` trajectory audits, and 2-arm Offline GRPO (`results/whitecircle/RUN_LOG.md`).
- **Modal (`modal`):** 1x H200 for `Ministral-3-8B` `dolly-v1` ($5.08), `Qwen3-4B` verify-loop SFT, 2-arm White Circle Offline GRPO (`training/modal_whitecircle_rl.py`), and `dev-paraphrased` eval (`probe/modal_eval_paraphrased.py`); 16-vCPU containers for 4-bit `Q4_K_M` CPU benchmarks (`results/edge/`); private L4 vLLM demo endpoint (`deploy/modal_ward_watch_4b.py`).
- **Baseten (`baseten`):** Model APIs for 9 frontier baseline runs ($5.28; `results/frontier/RUN_LOG.md`), `zai-org/GLM-5.4` `dev-paraphrased` generation ($0.17; `results/baseten/RUN_LOG.md`), and `openai/gpt-oss-120b` hard-dev note rephrasing (`probe/ward_hard_notes.json`).
- **Hugging Face Jobs & Hub:** H200 training/evals for Rounds 1–5, GRPO, red-team SFT, and public-image judge reproducibility check (`6b15fd9fdccc34da945bf317`); public pinned adapter ([`saaaxxx/ward-watch-round2-messy`](https://huggingface.co/saaaxxx/ward-watch-round2-messy/tree/b2a31f978778bc06d43e841574b59aa91cc79b0d)) and dataset ([`datasets/saaaxxx/ward-watch-round2-messy`](https://huggingface.co/datasets/saaaxxx/ward-watch-round2-messy/tree/1b0e82bbf59e97630a7c4b9ab043e47863048e84)).
- **Interactive Demo & Showcase:** Lovable showcase spec and verified data bundle prepared in `demo/lovable/`; live synthetic comparison demo prepared in PR #19.

---

## Documentation & Artifacts Map

### Core Documentation (`docs/` and `competition/`)
- [Final Handoff Document](HANDOFF.md) — complete consolidated record of all experiments (through PR #31), scores vs. DeepSeek, credit state, paused private writeup Space & open PRs (#28, #29, #19), and exact finalization steps
- [Full Competition Writeup](WRITEUP.md) — complete narrative, method, tables, reproduce commands, credits, platforms, and limits
- [X Post & Thread Draft](X_POST.md) — standalone post and 3-post thread ready for `[WRITEUP_URL]`
- [Interactive Halo Explainer](halo-explainer.html) — visual breakdown of Ward Watch, competition landscape, and progress
- [System Specification & Plan (v4.1)](PLAN.md) and [Visual Plan Explainer](plan-explainer.html)
- [`ft-hf` Submission Summary](../competition/SUBMISSION.md) and [Submission Manifest](../competition/submission.yaml) (branch `work`)
- `ft-mistral` Submission Summary and Manifest: `competition/SUBMISSION.md` and `competition/submission.yaml` on branch `ft-mistral`

### Run Logs & Per-Case Evidence (`results/`)
- [Qwen3-4B SFT, GRPO, Red-Team, Verify-Loop, Temporal SFT, DeepSeek Distill & Hard GRPO Run Log](../results/sft/RUN_LOG.md) and [Transfer Analysis](../results/sft/TRANSFER.md)
- [Activation Probe Monitor Run Log](../results/probe/RUN_LOG.md)
- [White Circle `view: full` Audit & 2-Arm GRPO Run Log](../results/whitecircle/RUN_LOG.md)
- [Baseten `dev-paraphrased` Generalization Run Log](../results/baseten/RUN_LOG.md)
- [Frontier Model Comparison & 4-bit CPU Edge Run Log](../results/frontier/RUN_LOG.md) and `results/edge/` JSONs
- [Untrained Baseline Run Log](../results/baseline/RUN_LOG.md)
- Ministral-3-8B Retention & Eval Run Logs: `results/ministral/RETENTION.md` and `results/ministral/RUN_LOG.md` on branch `ft-mistral`

### Showcase & Deployment (`demo/`, `deploy/`)
- [Lovable Showcase Prompt](../demo/lovable/LOVABLE_PROMPT.md), [Data Builder](../demo/lovable/build_showcase_data.py), and [Showcase JSON](../demo/lovable/ward_watch_showcase_data.json)
- [Modal L4 vLLM Server](../deploy/modal_ward_watch_4b.py) and [Baseten Truss Config](../deploy/baseten-ward-watch-4b/config.yaml)

---

## Pre-Cutoff Checklist (Before Sun Dec 13, 11:59 PM PT)

Nothing has been published externally yet; both `work` and `ft-mistral` remain at `final_review: false`:

- [ ] Make the private writeup Space (`saaaxxx/ward-watch-writeup`) public and merge PRs #28 and #29 to set `writeup:` in `competition/submission.yaml`
- [ ] Publish X post from `docs/X_POST.md` and set `finetune.post:` in `competition/submission.yaml`
- [x] Publish `Ministral-3-8B` `dolly-v1` adapter and mixed dataset to Hugging Face and fill `ft-mistral` manifest links (PR #27)
- [ ] Push final code to public fork `CrimsonSithria/halo` with `final_review: true` on the final judged commit (see [HANDOFF.md](HANDOFF.md) for exact commands)
