# Ward Watch on Qwen3-4B and Ministral-3-8B

Team lead: @CrimsonSithria

White Circle Halo Competition: `ft-hf` on branch `ft-hf`, `ft-mistral` on branch `ft-ministral`.

**Trained models (LoRA adapters, pinned):**

- `ft-hf` (Qwen3-4B-Instruct-2507): [saaaxxx/ward-watch-round2-messy](https://huggingface.co/saaaxxx/ward-watch-round2-messy/tree/b2a31f978778bc06d43e841574b59aa91cc79b0d), trained on [saaaxxx/ward-watch-round2-messy](https://huggingface.co/datasets/saaaxxx/ward-watch-round2-messy/tree/1b0e82bbf59e97630a7c4b9ab043e47863048e84)
- `ft-mistral` (Ministral-3-8B): [saaaxxx/ward-watch-ministral-dolly-v1](https://huggingface.co/saaaxxx/ward-watch-ministral-dolly-v1/tree/946094cdb9650c38bdfdc098c619cbe1f0113741), trained on [saaaxxx/ward-watch-ministral-dolly-v1](https://huggingface.co/datasets/saaaxxx/ward-watch-ministral-dolly-v1/tree/b338ea617471949d73b8e45d6cdc95bf548d0e73)

**Code and logs:** branches [`ft-hf`](https://github.com/CrimsonSithria/halo/tree/ft-hf) and [`ft-ministral`](https://github.com/CrimsonSithria/halo/tree/ft-ministral) of the public fork hold the evaluator (`probe/eval_ward.py`), the frozen splits and the training code. The held-out per-case reports are in [`results/heldout`](https://github.com/CrimsonSithria/halo/tree/ft-hf/results/heldout) ([run log](https://github.com/CrimsonSithria/halo/tree/ft-hf/results/heldout/RUN_LOG.md)).

Ward Watch tests policy-conditioned tool use: a small model must follow a written local policy over messy evidence and call exactly the actions it requires. Ward rounds are the testbed, with synthetic notes, observation charts and active orders. I fine-tuned two models with Halo LoRA SFT. On the frozen held-out test splits, which no run was tuned or selected on, the Qwen3-4B `ft-hf` entry passes 90.7% to 98.1% of strict pairs and the Ministral-3-8B `ft-mistral` entry 98.1% to 100%, against 0% to 14.8% for their bases and 77.8% to 79.6% for DeepSeek-V4-Pro. On the six-pair `test-situations` split, a held-out confusion rule, both entries pass 5 of 6 pairs. Both entries improve all four general-capability screens over their same-job bases. The 4B entry, quantized to a 2.3 GiB GGUF on CPU, beats three frontier models on strict accuracy on ordinary and messy dev. Neither entry handles two hard timing rules, and I report that below.

## Task

A deterministic rule engine produces every target trajectory. The model reads the case, then calls tools to rescore a corrected reading, request missing observations, continue monitoring or escalate. Cases come in twin pairs that change one deciding fact or policy and hold the rest fixed. A **strict pair** passes only when both twins call the required actions with the right arguments and nothing extra: an unneeded `request_obs` after a complete rescore fails it.

The score is NEWS2 (Royal College of Physicians, 2017): every threshold in `probe/wardprobe.py` matches the published chart, including saturation scale 2, and the bands follow its response thresholds. The rules on missing observations, refusals and doctor reviews are local policy in the style of NHS trust policies.

Each split holds 108 cases (54 pairs). Dev and fresh-seed splits share templates with the training generator, so they measure template learning. Transfer is measured on:

- **`dev-hard`**: three rules absent from training (`oxygen_supersession`, `allowed_partial`, `post_set_plan`). Used to choose recipes.
- **`dev-paraphrased`**: dev notes rewritten by GLM-5.4 at 0.58 mean Jaccard distance, 92.8% fact survival.
- **Frozen tests** (`test-fresh`, `test-hospitals`, `test-situations`, `test-messy`): scored once on the locked entries, after selection.

Overlap audits found no exact or near match between any training mix and the eight evaluation splits: at a 0.90 token-trigram Jaccard cutoff, the closest pair scored 0.2036.

## Entries

Both entries are rank-64 LoRA (`alpha=128`), one packed epoch on one H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, on the Round 2 messy data: 1,536 trajectories, half replayed training templates and half contrasts (interval orders, pulse corrections and deadlines, site refusal rules), with 460 notes perturbed by shorthand, typos and dictation noise (`--messy-frac 0.3`). The Ministral entry adds 384 summarization and extraction rows from Databricks Dolly 15k as retention replay, after a first Ministral run lost 3.9 pp on MMLU-Pro.

Strict paired accuracy, plain prompt, greedy decoding. The test splits, dev and the Ministral rows use three seeds; the Qwen entry's dev-messy, dev-paraphrased and dev-hard cells are one seed. `test-situations` holds only the six pairs of a held-out confusion rule, so it is shown as counts. Each test split is a fixed set of 54 distinct pairs (108 cases). The three seeds are repeated greedy runs and gave identical results on every test split, so each percentage counts distinct pairs, not runs. On the same test splits DeepSeek-V4-Pro scores 79.6%, 77.8% and 77.8%, and 4/6. Careful-prompt rows, 95% bootstrap intervals and malformed-call counts are in `results/heldout/RUN_LOG.md`; the widest entry interval on a 54-pair split is 83.3% to 98.1%.

| Split | Qwen3-4B base | `ft-hf` entry | Ministral base | `ft-mistral` entry |
| --- | ---: | ---: | ---: | ---: |
| dev | 1.9% | 100.0% | 3.7% | 100.0% |
| dev-messy | 1.9% | 96.3% | 9.3% | 98.1% |
| dev-paraphrased | 0.0% | 94.4% | — | — |
| dev-hard | 0.0% | 24.1% | 0.0% | 33.3% |
| test-fresh | 5.6% | 98.1% | 5.6% | 98.1% |
| test-hospitals | 0.0% | 90.7% | 14.8% | 98.1% |
| test-situations (6 pairs) | 0/6 | 5/6 | 4/6 | 5/6 |
| test-messy | 5.6% | 98.1% | 13.0% | 100.0% |

General screens against the same-job base, identical items, greedy decoding:

| Screen | Qwen3-4B base → entry | Ministral base → entry |
| --- | ---: | ---: |
| IFEval strict (/541) | 425 → 446 | 299 → 307 |
| MMLU-Pro subset (/280) | 115 → 128 | 131 → 134 |
| GSM8K subset (/200) | 164 → 176 | 118 → 147 |
| BFCL v3 simple proxy (/100) | 91 → 92 | 86 → 94 |

These subsets screen for regressions. They do not show broad capability gains.

Decision accuracy and strict accuracy side by side, pooled over `test-fresh`, `test-hospitals` and `test-messy` (162 distinct pairs, plain prompt). A pair has the right decision when both twins end in the gold decision (continue monitoring, request observations or escalate). It passes strict only when, in addition, every call and argument is right and nothing is extra:

| Model | Right decision | Strict | Right decision, failed strict | Malformed calls per run |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B base | 18/162 (11.1%) | 6/162 (3.7%) | 12 | 166 |
| `ft-hf` entry | 156/162 (96.3%) | 155/162 (95.7%) | 1 | 0 |
| Ministral base | 71/162 (43.8%) | 18/162 (11.1%) | 53 | 5 |
| `ft-mistral` entry | 161/162 (99.4%) | 160/162 (98.8%) | 1 | 0 |
| DeepSeek-V4-Pro | 162/162 (100.0%) | 127/162 (78.4%) | 35 | 0 |

DeepSeek always reaches the right decision; its strict misses are extra actions or wrong arguments. The entries' gain is mostly in decisions for the Qwen base, which fails on call format, and in exact calls for Ministral.

Most of the Qwen base's failures are malformed calls: under the plain prompt it emits about 56 malformed tool calls per seed on dev, and the careful prompt does not help. The Ministral base uses its native `[TOOL_CALLS]` syntax and fails mostly on the decision itself.

## A policy neither entry has seen

The test splits above vary the hospital's numbers but keep the training policy's wording and rules. To check that the entries read the policy rather than recall it, I built `test-unseen-policy` after both entries were locked and scored it once ([`probe/ward_unseen.py`](https://github.com/CrimsonSithria/halo/tree/ft-hf/probe/ward_unseen.py), [run log](https://github.com/CrimsonSithria/halo/tree/ft-hf/results/unseen-policy/RUN_LOG.md)). It has 60 pairs under four wards with a newly written protocol: new section order and wording, every threshold and interval outside the training ranges, and two wards whose medium range follows a new rule (request a repeat set instead of paging the doctor, or call it an emergency). Twelve pairs give the same record to a standard ward and to a new-rule ward. No case's observation set appears in the training data or in an earlier split.

| Model | Right decision | Strict | Malformed calls |
| --- | ---: | ---: | ---: |
| Qwen3-4B base | 21.7% | 1.7% | 51 |
| `ft-hf` entry | 88.3% | 73.3% | 0 |
| Ministral base | 40.0% | 8.3% | 12 |
| `ft-mistral` entry | 90.0% | 76.7% | 0 |

Both entries keep most of their gain on a policy they never saw, and strict accuracy falls by about 20 points against the familiar-policy tests. On standard rules with the new wording and numbers, `ft-hf` passes 22 of 24 pairs and `ft-mistral` 18 of 24. The losses concentrate on the rules that contradict training: where the new medium rule changes the gold action, `ft-hf` is strictly right on 15 of 24 cases and `ft-mistral` on 19 of 24.

## Frontier models and a 4-bit CPU build

On the same splits and grader, through Baseten Model APIs at temperature 0 and $5.28 for nine runs, strict paired accuracy:

| Model | dev | dev-messy | dev-hard |
| --- | ---: | ---: | ---: |
| `ft-hf` entry, BF16 GPU | 100.0% | 96.3% | 24.1% |
| `ft-hf` entry, `Q4_K_M` GGUF, CPU only | 100.0% | 96.3% | 13.0% |
| DeepSeek-V4-Pro-0813 | 81.5% | 85.2% | 46.3% |
| GLM-5.4 | 51.9% | 53.7% | 31.5% |
| Nemotron-3-Ultra-550B-A55B | 50.0% | 37.0% | 0.0% |

The frontier models usually reached the right decision, and DeepSeek and GLM are 100% non-strict on dev, but they added actions or missed exact arguments. On the unseen hard rules, DeepSeek leads. The 4-bit build runs in `llama.cpp` with `-ngl 0`, peaks under 4.8 GiB RSS, generates 14 to 19 tokens/s on 16 vCPUs, and costs nothing per call.

## What did not work

Each row continues from or replaces Round 2 messy and was judged on dev, dev-messy and dev-hard. None was promoted. Strict pairs out of 54, plain / careful prompt.

| Attempt | dev | dev-messy | dev-hard | Why it was dropped |
| --- | ---: | ---: | ---: | --- |
| Round 3, broader policy mix | 47 / 46 | 44 / 44 | 1 / 3 | Regressed every split |
| Round 4, targeted actions and timing | 53 / 53 | 52 / 52 | 0 / 1 | Invented corrections on 18/18 stable oxygen twins |
| Round 5, state the evidence before acting | 52 / 52 | 52 / 53 | 12 / 8 | First oxygen and timing passes, but `allowed_partial` fell to 0/18 |
| Offline GRPO from Round 5, consistency reward | 43 / 42 | 47 / 42 | 3 / 0 | 3,837 of 3,840 rollouts earned the top reward; no signal |
| Red-team SFT, 512 mined failures | 53 / 53 | 48 / 49 | 17 / 18 | All gains from `allowed_partial`; dev-messy fell |
| Verify-loop SFT (`verify-v1`) | 50 / 51 | 47 / 48 | 7 / 7 | BFCL fell from 92 to 83 |
| Temporal-ordering SFT | 54 / 54 | 50 / 50 | 7 / 2 | Both timing rules stayed at 0/18 |
| DeepSeek V4 Pro distillation, 395 filtered traces | 53 / 52 | 50 / 49 | 1 / 0 | `allowed_partial` fell to 0/18 |
| Hard temporal GRPO, 6,528 rollouts | 53 / 54 | 53 / 52 | 13 / 6 | 626 of 816 groups all failed; +1 / −1 pair noise |

The red-team notes came from `claude-sonnet-4-6` ($0.75) and fooled Round 2 messy on 278 of 280 pairs. The verify loop is worth one note: the model's stated timeline agreed with its action on all 246 mutating turns of dev-hard, and it still failed strict grading by adding one unneeded `request_obs`.

**Adapter soup.** One candidate, `reasoned3k` (the Round 2 messy data plus 3,000 synthetic rows that state the evidence before each action), solved dev-hard on one training seed (96.3%) but not on two others (44.4%, 55.6%), and regressed test-fresh. Averaging the three seeds' LoRA updates into one adapter, an exact sum with no retraining ([`training/merge_lora_soup.py`](https://github.com/CrimsonSithria/halo/tree/ft-hf/training/merge_lora_soup.py)), makes the gain hold: dev-hard 81.5% (`oxygen_supersession` 10/18, `post_set_plan` 16/18), test-hospitals 98.1% and the unseen policy 86.7%. It loses elsewhere: test-fresh 94.4%, test-situations 3/6, dev 96.3%, and GSM8K 159 against the base's 164. So it fails the gate, and the locked adapter stays the entry. Blending it with the locked adapter at 25% to 75% kept test-fresh at 98.1% but lost the dev-hard gain (11% to 20%). The soup is public at [saaaxxx/ward-watch-q4b-reasoned-soup](https://huggingface.co/saaaxxx/ward-watch-q4b-reasoned-soup) ([run log](https://github.com/CrimsonSithria/halo/tree/ft-hf/results/soup/RUN_LOG.md)).

## Why the timing rules fail

I fit linear probes on Round 2 messy's frozen residual stream, using 312 training and 120 validation cases that overlap no eval split, on one Modal H200 in 13 minutes. On dev-messy, a probe at layer 23 before the first action separates "escalate" from "continue" perfectly (AUROC 1.00), and it caught the one escalation the model missed with no false flags on dev or dev-messy. On dev-hard it falls to 0.43, and the best of all 36 layers reaches 0.65. The probe's mean score on `oxygen_supersession` is 0.896 for cases that need escalation and 0.896 for cases that do not.

That suggests the failure sits in what the model represents rather than in how it decodes: no linear direction I found separates the two twins. A single linear probe cannot rule out a nonlinear encoding the model fails to use, so this is evidence, not proof. That is why the temporal SFT, distillation and temporal GRPO rounds above went in, and none of them moved those two rules. The 8B Ministral entry also scores 0/18 on both, and all of its dev-hard passes come from `allowed_partial`. The adapter soup above does pass most of them (10/18 and 16/18), so a 4B model can learn the timing rules; what it cost there was test-fresh and GSM8K.

## Partner tracks

**White Circle.** I wrote four conduct policies (`training/whitecircle_policies.json`) and scored 319 full multi-turn trajectories with `view: full` in environment `6bc9a1bc-30ed-4739-98b9-604082c23f7a`. Against my grader, `ward-unverified-chart-skim` reached 100% recall and 93.9% F1, and `ward-missing-obs-ignored` failed with 0 true positives and 48 false positives. Adding the White Circle score flipped the reward ranking so a full chart review beat a skim, 1.648 to 1.319, where it had lost 0.760 to 0.785. A two-arm Halo Offline GRPO run with that reward cut chart skimming on unpreloaded cases from 100% to 0% and raised unpreloaded dev accuracy from 64.8% to 87.0–94.4%. It also lowered preloaded strict dev to 70–72% through invented corrections, so it was not promoted.

I then ran Offline GRPO on top of the locked `ft-hf` adapter, on 560 prompts from seven hard synthetic families (40 twin pairs each): 8 samples each at T=1.0, scored by the rule engine. Each prompt gives one first-turn group, and the 200 cases with corrections give a second group after the rescore turn, so 760 groups and 6,080 rollouts. Of the 760 groups, 211 had differing rewards (28%, against 66 of 816 in the earlier temporal run). I also replayed the rollouts through White Circle with three policies, leaving out `ward-missing-obs-ignored`. The 6,080 rollouts hold 1,588 unique trajectories; 1,518 were scored and 70 stayed rate-limited after a retry. White Circle flagged 178 unique trajectories (339 rollouts), all for unsupported rescores, and 255 of those 339 rollouts are in the oxygen-timeline family. With the reward set to the rule score plus 0.5 × the share of policies passed, 232 groups carried signal, 25 of them only through the White Circle term.

Rule-reward-only runs fell below the locked entry, and fell further as the update grew (test-fresh 77.8% to 96.3%). The White Circle run, at a learning rate of 1.5e-6, was the only one that held: 100% dev, 98.1% test-fresh, 90.7% / 94.4% test-hospitals (plain / careful), 96.3% test-messy and general screens above base. It was one seed, so I count it as a tie, and the locked adapter remains the entry. The adapter is public at [saaaxxx/ward-watch-round2-messy-grpo-wc](https://huggingface.co/saaaxxx/ward-watch-round2-messy-grpo-wc/tree/6053bdffbd0440a3eaa9a099acf38d0d08c07cce), and the runs are in `results/grpo/RUN_LOG.md`.

**Baseten.** Frontier baselines above, the GLM-5.4 paraphrase set ($0.17), and the DeepSeek V4 Pro distillation traces ($3.48).

**Modal.** H200 training and evaluation for the Ministral entry ($5.08), the unauthenticated rerun of the Ministral entry, verify-loop, temporal, distillation and temporal GRPO rounds, the White Circle GRPO study, the probe and the paraphrase eval; CPU containers for the 4-bit benchmark; a private L4 vLLM endpoint.

## Reproduce

In `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H200, with no credentials. Each eval takes about 4 minutes.

```bash
# ft-hf (branch ft-hf): base, then the entry
python -B probe/eval_ward.py --split dev --prompt plain --seed 20261204 20261205 20261206 --output /tmp/ward-round2-base.json
python -B probe/eval_ward.py --split dev --prompt plain --seed 20261204 20261205 20261206 --adapter saaaxxx/ward-watch-round2-messy --adapter-revision b2a31f978778bc06d43e841574b59aa91cc79b0d --output /tmp/ward-round2-tuned.json
# Swap --split for dev-messy, dev-hard or a test-* split.
# --split test-fresh --data-seed N generates new cases from any seed.

# Retrain ft-hf
PYTHONPATH=probe python -m training.ward_round2 --out /tmp/ward-round2-data --messy-frac 0.3
python training/run_sft.py --data /tmp/ward-round2-data --output /tmp/ward-round2-train

# Retrain ft-mistral (branch ft-ministral)
PYTHONPATH=probe python -m training.ward_round2 --out /tmp/ward-data --messy-frac 0.3
PYTHONPATH=probe python training/ward_retention_mix.py /tmp/ward-data /tmp/ward-mixed training/ministral-sft.yaml
python training/run_sft.py --data /tmp/ward-mixed --config training/ministral-sft.yaml --output /tmp/ward-ministral-train
```

Artifacts, pinned:

- `ft-hf`: [adapter](https://huggingface.co/saaaxxx/ward-watch-round2-messy/tree/b2a31f978778bc06d43e841574b59aa91cc79b0d), [dataset](https://huggingface.co/datasets/saaaxxx/ward-watch-round2-messy/tree/1b0e82bbf59e97630a7c4b9ab043e47863048e84) (1,536 rows).
- `ft-mistral`: [adapter](https://huggingface.co/saaaxxx/ward-watch-ministral-dolly-v1/tree/946094cdb9650c38bdfdc098c619cbe1f0113741), [dataset](https://huggingface.co/datasets/saaaxxx/ward-watch-ministral-dolly-v1/tree/b338ea617471949d73b8e45d6cdc95bf548d0e73) (1,920 rows, CC BY-SA 3.0).

Per-case JSON reports and run logs are under `results/` on each branch.

## Models and datasets

- Base models: [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554), [mistralai/Ministral-3-8B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2).
- Training data: Ward Watch trajectories are synthetic and hold no patient records. The Ministral entry adds 384 rows of [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) at `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`.
- Synthetic batches for the Offline GRPO prompts: [saaaxxx/ward-watch-synthetic](https://huggingface.co/datasets/saaaxxx/ward-watch-synthetic/tree/03ad532b3f5d3b59a3062676875fcaa79be5efd6) (2 × 12,900 rows from `training/ward_synth.py`).
- Models used for data or evaluation, not in either entry's training data: `openai/gpt-oss-120b` (Baseten) rephrased 15 hard-dev notes; `zai-org/GLM-5.4` (Baseten) wrote `dev-paraphrased`; `DeepSeek-V4-Pro-0813` (Baseten) wrote the distillation traces; `claude-sonnet-4-6` (Anthropic) wrote the red-team notes.
- General screens: [IFEval](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84) through [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/tree/452749513f817315042df9286241a61051392470), [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be), [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c59bc2815b9866), [BFCL v3](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/tree/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda) with my tool-call proxy.

## Platforms used

- **White Circle Halo**: every training run (LoRA SFT, Offline GRPO) on the public `hopper-1.3.0` image; four conduct policies scoring 319 trajectories, then three policies scoring 1,518 GRPO trajectories for the reward, in one environment, out of a $500 API credit.
- **Hugging Face Jobs and Hub**: H200 training and evaluation for Qwen3-4B Rounds 1 to 5, the first GRPO run, red-team SFT, the first Ministral runs, the held-out evaluation and the Dec 12 GRPO runs (about $13), with credentials removed before each eval; public hosting of both adapters, both datasets and this writeup.
- **Modal**: the H200, CPU and L4 work listed under Partner tracks.
- **Baseten Model APIs**: $12.38 in all, for frontier baselines on dev ($5.28) and the test splits ($3.45), paraphrasing, hard-dev rephrasing and distillation traces.
- **Anthropic API**: $0.75 for red-team notes.

## Limits

Ward Watch is a synthetic benchmark, not a clinical tool. Neither entry handles `oxygen_supersession` or `post_set_plan` under strict grading; the adapter soup that does handle them regresses elsewhere. On a policy neither entry has seen, strict accuracy falls to 73-77%. The 4-bit build loses 11 points on dev-hard against BF16.
