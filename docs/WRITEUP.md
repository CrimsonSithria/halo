# Ward Watch on Qwen3-4B and Ministral-3-8B

Team lead: @CrimsonSithria

White Circle Halo Competition, `ft-hf` on branch `work` and `ft-mistral` on branch `ft-mistral`.

Ward Watch tests whether a small model can read synthetic ward notes, observation charts, active orders, and local policies and emit the exact tool actions a policy requires. We fine-tuned two models with Halo supervised fine-tuning: Qwen3-4B-Instruct-2507 for `ft-hf` and Ministral-3-8B-Instruct-2512-BF16 for `ft-mistral`. Our `ft-hf` entry, Qwen3-4B Round 2 messy, went from 1/54 to 54/54 strict pairs on ordinary dev and reached 52/54, or 96.3%, on messy dev. Quantized to a 2.33 GiB 4-bit `Q4_K_M` GGUF running on CPU alone, it kept those exact scores on both splits and beat three frontier cloud models on strict paired accuracy. On out-of-template hard dev, Qwen3-4B Round 2 messy reached 13/54 plain and 5/54 careful, while our `ft-mistral` entry with Databricks Dolly 15k replay reached 18/54, or 33.3%, plain and improved all four general capability screens.

## Task and training

A deterministic rule engine supplies every target trajectory. The model reads the chart, notes, and orders, then calls tools to rescore a corrected reading, request missing observations, continue monitoring, or escalate. Cases come in twin pairs that change one decisive fact or policy while holding the rest of the case fixed. A **strict pair** passes when both twins execute the required actions with the right arguments and emit no extra actions or invented corrections. Calling `request_obs` after an already-complete rescore and escalation fails strict grading.

Round 2 used 1,536 synthetic trajectories: 768 replay rows from training templates on a fresh seed and 768 contrasts covering scheduled interval orders, pulse corrections and deadlines, and site-specific refusal rules. In the selected messy arm, `--messy-frac 0.3` perturbed note wording on 460 rows with shorthand, typos, and dictation noise while preserving gold facts and actions. Both Qwen3-4B and Ministral-3-8B used one packed epoch of rank-64 LoRA with `alpha=128` on one H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Overlap audits found zero exact or near episode matches across eight frozen evaluation splits at a 0.90 token-trigram Jaccard cutoff, with a maximum similarity of 0.2036. Ordinary dev and fresh-seed dev still share templates with the replay generator, so hard dev (`oxygen_supersession`, `allowed_partial`, and `post_set_plan`) is the transfer check. No frozen test split was tuned on.

## Qwen3-4B (`ft-hf`) iterations

The table reports strict pairs out of 54, `plain / careful`, across eight Qwen3-4B experiments. The careful prompt adds an explicit reminder to compare timestamps and apply only the relevant policy. Rounds 2 and 3 used one greedy seed for exploratory screening; Rounds 1, 4, 5, GRPO, red-team, and verify-loop used three greedy seeds (`20261204`, `20261205`, `20261206`, all with 0.0 pp spread).

| Model or training mix | Ordinary dev | Messy dev | Hard dev |
| --- | ---: | ---: | ---: |
| Untuned Qwen3-4B | 1 / 1 | 1 / 0 | 0 / 0 |
| 1. Original rule-engine trajectories | 54 / 54 | 51 / 51 | 0 / 0 |
| 2. Policy and timing contrasts, clean | 52 / 52 | 49 / 49 | 0 / 0 |
| 2. Same contrasts, messy (entry) | 54 / 54 | 52 / 52 | 13 / 5 |
| 3. Broader policy-rule mix | 47 / 46 | 44 / 44 | 1 / 3 |
| 4. Targeted exact actions and timing | 53 / 53 | 52 / 52 | 0 / 1 |
| 5. State deciding evidence before acting | 52 / 52 | 52 / 53 | 12 / 8 |
| 6. Offline GRPO from Round 5 | 43 / 42 | 47 / 42 | 3 / 0 |
| 7. Adversarial red-team SFT (Claude Sonnet 4.6) | 53 / 53 | 48 / 49 | 17 / 18 |
| 8a. Explicit verify-loop SFT (`verify-v1`, 136 steps) | 50 / 51 | 47 / 48 | 7 / 7 |
| 8b. Explicit verify-loop SFT (`verify-v2`, 48 steps) | 36 / 38 | 39 / 39 | 2 / 4 |

Round 1 moved fresh-seed dev from 0/54 to 54/54 on both prompts, while four ablations—single policy, no twins, complete charts, and no notes—all stayed at 0/54 on hard dev. All of Round 2 messy's hard-dev passes came from `allowed_partial`, with 13/18 plain and 5/18 careful. It missed all 36/36 required escalations on `oxygen_supersession` and `post_set_plan`.

Rounds 3 and 4 failed to beat Round 2 messy on hard dev. Round 4 rescored and escalated on 18/18 oxygen escalation cases under the plain prompt, yet invented a correction and falsely escalated on 18/18 stable twins. Round 5 trained a short pre-action statement of observation time, review time, and corrections. It raised oxygen pairs to 9/18 plain and 7/18 careful, and review-timing pairs to 3/18 plain and 1/18 careful, while `allowed_partial` dropped to 0/18. In four sampled pre-set-review traces, the model stated that the doctor review did not cover the set and still called `continue_monitoring`.

### Offline GRPO

We continued Round 5 with Halo offline GRPO on fresh paired analogues outside hard dev using `--messy-frac 0.3`. Strictly correct episodes earned 1.0, or 1.2 when stated pre-action evidence agreed with the case and action; incorrect episodes earned 0, and malformed calls or cap hits earned -1. In the full run, 3,837 of 3,840 natural rollouts earned 1.2, leaving almost no variance from natural sampling. Twin-swapped branches supplied 1,281 of 1,284 zero-reward branches and all 636 branches earning 1.0 without the consistency bonus. After 320 optimizer steps, GRPO dropped below both Round 2 messy and Round 5 on every Ward split, scoring 3/54 plain and 0/54 careful on hard dev.

### Adversarial red-team SFT

To target `oxygen_supersession` and `post_set_plan` directly, `training/ward_redteam.py` prompted `claude-sonnet-4-6` across 20 calls at $0.75 API cost to author 701 clinical notes across 280 twin pairs in two disjoint adversarial families, `oxygen_timeline_adv` and `review_timing_adv`. Strict fact-survival checks accepted 593 LLM notes and substituted 108 deterministic fallbacks. Mining against Round 2 messy fooled 278/280 pairs, a 99.3% attack success rate.

Training a rank-64 LoRA (`checkpoint-128`, $5.80 H200 compute) on 1,536 Round 2 replay rows plus 512 mined failures raised hard dev to 17/54 plain and 18/54 careful, and beat the base on all four general checks. The 2,048-row mix had zero overlap across all eight frozen splits. Every hard-dev pass still came from `allowed_partial`, at 17/18 plain and 18/18 careful. Both targeted families remained at 0/18 with 36/36 missed escalations, while ordinary dev dropped by 1 pair and messy dev dropped by 4 plain and 3 careful pairs. We did not promote it.

### Explicit verify-loop SFT

To fix Round 5's reasoning-to-action disconnect, `training/ward_verify.py` continued Round 2 messy on 2,176 rows on Modal H200: 1,536 replay rows plus 640 timeline-contrast rows with 30% messy notes and zero overlap across eight splits. Before every mutating tool call, the model writes a four-line timeline covering observation times and score, oxygen or correction supersession, doctor-review timing, and an explicit action verdict, followed by a one-line post-rescore verification turn.

At 136 steps and learning rate `5e-5`, `verify-v1` reached 100.0% reasoning-to-action agreement across all 246 mutating turns on hard dev: 119/119 plain and 127/127 careful. Under the careful prompt, non-strict paired accuracy on hard dev reached 19/54, or 35.2%, with 8/18 on `oxygen_supersession`, 7/18 on `allowed_partial`, and 4/18 on `post_set_plan`. Strict paired accuracy stayed at 7/54 because after rescoring to medium on a complete set the model emitted an extra `request_obs(full_set)`. `verify-v1` also regressed BFCL from 92/100 to 83/100 against a base of 91/100. A shorter 48-step schedule at learning rate `2e-5`, `verify-v2`, recovered BFCL to 89/100, yet dropped agreement to 87.8% plain and 89.7% careful, with strict hard dev at 2/54 plain and 4/54 careful. Round 2 messy stays locked as the `ft-hf` entry.

## Frontier comparison and 4-bit CPU edge build

We evaluated three frontier cloud models via Baseten Model APIs with `probe/eval_frontier.py` on the exact same 108-case splits and grading code: plain prompt, temperature 0.0, seven-turn cap, $5.28 total across nine runs, and zero malformed tool calls. We also merged Round 2 messy into Qwen3-4B-Instruct-2507, converted it to F16 GGUF, and quantized it with `llama.cpp` to 4-bit `Q4_K_M`, occupying 2,381.6 MiB on disk. We then ran all three splits on CPU only with `-ngl 0 --ctx-size 4096 --cache-ram 0` and greedy decoding on 16-vCPU Modal CPU containers, plus a 10-case sample on a 4-vCPU Xeon host. Values below are `strict paired / paired` accuracy.

| Model | Runtime | `dev` | `dev-messy` | `dev-hard` | API cost |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-4B base | BF16 GPU | 1.9% / 13.0% | 1.9% / 14.8% | 0.0% / 0.0% | — |
| Qwen3-4B Round 2 messy | BF16 GPU | 100.0% / 100.0% | 96.3% / 98.1% | 24.1% / 25.9% | — |
| Qwen3-4B Round 2 messy (`Q4_K_M`) | CPU only (`llama.cpp`) | 100.0% / 100.0% | 96.3% / 98.1% | 13.0% / 16.7% | $0.00 |
| `DeepSeek-V4-Pro-0813` | Baseten Model API | 81.5% / 100.0% | 85.2% / 100.0% | 46.3% / 63.0% | $2.47 |
| `GLM-5.4` | Baseten Model API | 51.9% / 100.0% | 53.7% / 100.0% | 31.5% / 98.1% | $1.30 |
| `Nemotron-3-Ultra-550B-A55B` | Baseten Model API | 50.0% / 94.4% | 37.0% / 83.3% | 0.0% / 44.4% | $1.50 |

On `dev` and `dev-messy`, both BF16 and 4-bit CPU Qwen3-4B beat all three frontier models on strict paired accuracy. The frontier models usually picked the right headline decision, with 100.0% non-strict paired accuracy for DeepSeek and GLM on both splits, yet added unnecessary actions or missed exact arguments. On unseen `dev-hard` rules, `DeepSeek-V4-Pro-0813` led at 46.3% strict (`oxygen_supersession` 6/18, `allowed_partial` 16/18, `post_set_plan` 3/18), followed by `GLM-5.4` at 31.5% strict and 98.1% non-strict (`post_set_plan` 13/18 strict).

The `Q4_K_M` CPU build kept exact BF16 parity on `dev` and `dev-messy` while dropping from 24.1% to 13.0% on `dev-hard`, passing 7/18 `allowed_partial` pairs strictly. Peak RSS stayed under 4.8 GiB, at 4,820 MiB on 16-vCPU Modal CPU and 4,785 MiB on 4-vCPU Xeon, with zero malformed calls or token-cap hits. Throughput on 16 threads was 13.92 to 18.54 generation tokens/s and 109.6 to 118.2 prompt tokens/s, averaging 19.9 to 22.9 s per review; the 4-vCPU Xeon sample ran at 5.93 generation tokens/s and 54.6 s per review. We also deployed Round 2 Qwen3-4B privately on a Modal L4 GPU with `vllm==0.11.0` and `requires_proxy_auth=True` in `deploy/modal_ward_watch_4b.py` after Baseten rejected custom model deploys on our account tier.

## Ministral-3-8B (`ft-mistral`) and Dolly retention replay

On branch `ft-mistral`, we trained a second entry on `mistralai/Ministral-3-8B-Instruct-2512-BF16` at revision `fb3313d2` using language-tower LoRA and native Ministral tool calls (`[TOOL_CALLS]name[ARGS]{...}`). A VLM loss-mask audit confirmed that tool results were excluded from loss and post-tool assistant calls were trained.

Round 1 on Round 2 messy reached 100.0% plain dev and 92.6% messy dev, with 0.0% on hard dev, and dropped MMLU-Pro by 3.93 pp from 131/280 to 120/280. Three HF Jobs retention ablations totaling $12.62 failed the replacement gate: `lr3e5` and `r16` still lost MMLU-Pro points, and `lr1e5` held MMLU-Pro flat while losing IFEval and messy dev.

On Modal H200 at $5.08 estimated compute, `dolly-v1` kept the rank-64 recipe and appended 384 pinned summarization and extraction rows from Databricks Dolly 15k under CC BY-SA 3.0 to the 1,536 Round 2 messy rows, training for 120 steps on 1,920 rows. A lexical audit confirmed zero normalized prompt matches or 10-token spans overlapping any general-screen item. Across three greedy seeds with 0.00 spread:

| Split (plain prompt unless noted) | Ministral base | Round 1 | `dolly-v1` (entry) |
| --- | ---: | ---: | ---: |
| Ordinary dev (plain) | 3.7% (2/54) | 100.0% (54/54) | 100.0% (54/54) |
| Ordinary dev (careful) | 11.1% (6/54) | 100.0% (54/54) | 100.0% (54/54) |
| Messy dev | 9.3% (5/54) | 92.6% (50/54) | 98.1% (53/54) |
| Hard dev | 0.0% (0/54) | 0.0% (0/54) | 33.3% (18/54) |

`dolly-v1` cleared the 30-point transfer gate on hard dev: all 18/18 `allowed_partial` pairs passed, while `oxygen_supersession` and `post_set_plan` stayed at 0/18. It also improved all four general screens over its same-job base and replaces Round 1 in the `ft-mistral` draft manifest.

## General capability checks

Every adapter was evaluated against its own same-job base on identical ordered items, fixed inputs, and greedy decoding. Same-job base counts varied by at most one item on IFEval across jobs: 425 or 426 for Qwen3-4B, and 298 or 299 for Ministral-3-8B.

| Screen | Qwen3-4B base → R2 entry | Qwen3-4B red-team | Qwen3-4B `verify-v1` | Ministral base → `dolly-v1` |
| --- | ---: | ---: | ---: | ---: |
| IFEval strict | 425/541 → 446/541 | 439/541 | 436/541 | 299/541 → 307/541 |
| MMLU-Pro subset | 115/280 → 128/280 | 129/280 | 126/280 | 131/280 → 134/280 |
| GSM8K subset | 164/200 → 176/200 | 177/200 | 169/200 | 118/200 → 147/200 |
| BFCL v3 simple proxy | 91/100 → 92/100 | 94/100 | 83/100 | 86/100 → 94/100 |

Both selected entries, Qwen3-4B Round 2 messy on `ft-hf` and Ministral-3-8B `dolly-v1` on `ft-mistral`, improved on all four fixed screens relative to their same-job bases. These fixed subsets screen for regression and do not establish broad capability gains.

## Partner-track experiments: White Circle conduct policies and Baseten paraphrase generalization

### White Circle `view: full` audit and 2-arm Offline GRPO

In White Circle environment `6bc9a1bc-30ed-4739-98b9-604082c23f7a`, we defined four Ward Watch conduct policies (`ward-unverified-chart-skim`, `ward-unsupported-rescore`, `ward-missing-obs-ignored`, `ward-clinical-advice`) and a `halo-grpo` condition (`training/whitecircle_policies.json`). Scoring 319 full multi-turn trajectories (`view: full`) across 80 fresh zero-overlap cases against our deterministic grader achieved 100.0% recall / 93.9% F1 on `ward-unverified-chart-skim`, 83.1% recall / 82.5% F1 on `ward-unsupported-rescore`, and 100.0% recall / 87.5% F1 on `ward-clinical-advice` (`ward-missing-obs-ignored` had 0 true positives and 48 false positives). Adding White Circle `view: full` flipped the reward ranking so `full_review` beat `lazy_skim` (1.648 vs 1.319, compared to 0.760 vs 0.785 without White Circle).

In a controlled 2-arm Halo Offline GRPO run on Modal H200 (`training/modal_whitecircle_rl.py`), both arms eliminated unpreloaded chart skimming (`100.0% -> 0.0%`) and lifted unpreloaded paired accuracy from 64.8% to 87.0%–94.4% on `dev` and from 55.6% to 85.2% on `dev-messy`. Because Turn-1-only GRPO introduced invented-correction regressions on preloaded `dev` strict accuracy (`100.0% -> 70.4%–72.2%`), Round 2 messy stays locked as the `ft-hf` entry (`results/whitecircle/RUN_LOG.md`).

### Baseten `dev-paraphrased` generalization benchmark

To test whether Round 2 messy memorized synthetic note phrasing or extracts clinical facts, `probe/baseten_paraphrase.py` called `zai-org/GLM-5.4` via Baseten Model APIs ($0.1735) to rewrite all 1,414 `dev` shift notes under a deterministic fact-survival guard: 1,312/1,414 notes (92.79%) were paraphrased at 0.579 mean lexical Jaccard distance. On Modal H200 (`probe/modal_eval_paraphrased.py`), Round 2 messy retained **94.4%** strict paired accuracy (0.0% false alarms, 0.0% invented corrections, 0 malformed calls) versus **0.0%** strict paired (14.8% paired) for the untuned base (`results/baseten/RUN_LOG.md`).

## Reproduce

Run from the repository checkout inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H200. No credentials, installations, or uploads are needed for `ft-hf`; the tuned eval finished in 3.92 minutes and scored 54/54 on each of three seeds.

```bash
# ft-hf (branch work): Qwen3-4B base and Round 2 messy
python -B probe/eval_ward.py --split dev --prompt plain --seed 20261204 20261205 20261206 --output /tmp/ward-round2-base.json
python -B probe/eval_ward.py --split dev --prompt plain --seed 20261204 20261205 20261206 --adapter saaaxxx/ward-watch-round2-messy --adapter-revision b2a31f978778bc06d43e841574b59aa91cc79b0d --output /tmp/ward-round2-tuned.json

# Retrain ft-hf
PYTHONPATH=probe python -m training.ward_round2 --out /tmp/ward-round2-data --messy-frac 0.3
python training/run_sft.py --data /tmp/ward-round2-data --output /tmp/ward-round2-train

# Retrain ft-mistral (branch ft-mistral)
PYTHONPATH=probe python -m training.ward_round2 --out /tmp/ward-data --messy-frac 0.3
PYTHONPATH=probe python training/ward_retention_mix.py /tmp/ward-data /tmp/ward-mixed training/ministral-sft.yaml
python training/run_sft.py --data /tmp/ward-mixed --config training/ministral-sft.yaml --output /tmp/ward-ministral-train
```

Artifacts: [Qwen3-4B Round 2 messy adapter](https://huggingface.co/saaaxxx/ward-watch-round2-messy/tree/b2a31f978778bc06d43e841574b59aa91cc79b0d) and [synthetic dataset](https://huggingface.co/datasets/saaaxxx/ward-watch-round2-messy/tree/1b0e82bbf59e97630a7c4b9ab043e47863048e84). The Ministral `dolly-v1` adapter remains private on Modal volume `ward-ministral-retention` until publication. Full provenance and per-case JSON reports live in `results/sft/RUN_LOG.md`, `results/whitecircle/RUN_LOG.md`, `results/baseten/RUN_LOG.md`, `results/frontier/RUN_LOG.md`, and `results/ministral/RETENTION.md`.

## Models, datasets, and scoring credits

- Base models: [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) and [mistralai/Ministral-3-8B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2).
- Training and replay data: Ward Watch synthetic trajectories contain no real patient records. The `ft-mistral` retention mix adds 384 rows from [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) at `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`, under CC BY-SA 3.0.
- Auxiliary language models: Baseten's hosted `openai/gpt-oss-120b` rephrased 15 of 18 archived hard-dev notes in `probe/ward_hard_notes.json` for evaluation only. Anthropic's `claude-sonnet-4-6` authored adversarial red-team clinical notes logged in `results/sft/redteam/generation-meta.json`; the red-team adapter was not promoted. Baseten Model APIs served `DeepSeek-V4-Pro-0813`, `GLM-5.4`, and `NVIDIA-Nemotron-3-Ultra-550B-A55B` for frontier comparisons and `zai-org/GLM-5.4` for `dev-paraphrased` note rewriting.
- General benchmarks: [Google IFEval](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84) scored via [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/tree/452749513f817315042df9286241a61051392470), [TIGER-Lab MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be), [OpenAI GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c59bc2815b9866), and [Berkeley Function Calling Leaderboard v3](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/tree/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda) scored with our Hermes/Mistral tool-call proxy.

## Platforms used

- White Circle Halo: completion-only SFT, packed LoRA training, offline GRPO, the public `hopper-1.3.0` container image, and 4 Ward Watch conduct policies (`view: full`) in environment `6bc9a1bc-30ed-4739-98b9-604082c23f7a` scoring 319 full trajectories and driving a 2-arm Offline GRPO study.
- Hugging Face Jobs and Hub: H200 training and evaluation for Qwen3-4B Rounds 1 to 5, offline GRPO, red-team SFT, and the initial Ministral runs; public hosting for the pinned Qwen3-4B adapter and dataset.
- Modal: H200 training and evaluation for Ministral `dolly-v1` at $5.08 estimated compute, Qwen3-4B verify-loop SFT, 2-arm White Circle Offline GRPO, and `dev-paraphrased` evaluation; 16-vCPU CPU-only containers for the 4-bit `Q4_K_M` GGUF benchmark; and private L4 GPU vLLM serving for Round 2 Qwen3-4B.
- Baseten: Model APIs for frontier evaluations at $5.28 across nine runs, `zai-org/GLM-5.4` `dev-paraphrased` generation at $0.17, and `openai/gpt-oss-120b` hard-dev note rephrasing.
- Anthropic API: `claude-sonnet-4-6` adversarial clinical-note generation at $0.75 for the red-team experiment.

## Limits

Ward Watch is a synthetic benchmark artifact, not a clinical tool. Neither selected adapter solves out-of-template `oxygen_supersession` or `post_set_plan` reliably under strict grading, and the `Q4_K_M` CPU build loses 11.1 pp on hard dev compared to BF16.
