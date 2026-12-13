# Ward Watch final handoff

Repository: `https://github.com/CrimsonSithria/HaloHackathon` (private working copy).
Public submission fork: `https://github.com/CrimsonSithria/halo` (public fork of `whitecircle/halo`, already created with branches `main`, `competition`, `work`, and `ft-mistral`).
Team lead: `@CrimsonSithria`.
Hard cutoff: Sunday, December 13, 2026, 11:59 PM PT (Monday, December 14, 7:59 AM UTC).
Current submission state: `final_review: false` on both `work` (`ft-hf`) and `ft-mistral` (`ft-mistral`). All GPU experiments are halted.

This document consolidates every experiment, score, public Hugging Face artifact, credit tally, open pull request, and the exact manual steps required to finalize and submit before the cutoff.

## 1. Locked competition entries

Both tracks have locked, publicly pinned Hugging Face adapters and datasets, verified with unauthenticated reruns in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Neither entry has any data overlap across all 8 frozen evaluation and test splits, and both improve over their same-job bases on all 4 general capability screens.

| Field | `ft-hf` (branch `work`) | `ft-mistral` (branch `ft-mistral`) |
| --- | --- | --- |
| Base model | `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f17c01a7cc42f958dc650907174af0554`) | `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`fb3313d27dd71163eb24636a1845883489b542f2`) |
| Locked adapter | Round 2 messy LoRA (`checkpoint-96`) | `dolly-v1` language-tower LoRA (`checkpoint-120`) |
| Public HF adapter | [`saaaxxx/ward-watch-round2-messy`](https://huggingface.co/saaaxxx/ward-watch-round2-messy/tree/b2a31f978778bc06d43e841574b59aa91cc79b0d) | [`saaaxxx/ward-watch-ministral-dolly-v1`](https://huggingface.co/saaaxxx/ward-watch-ministral-dolly-v1/tree/946094cdb9650c38bdfdc098c619cbe1f0113741) |
| Public HF dataset | [`datasets/saaaxxx/ward-watch-round2-messy`](https://huggingface.co/datasets/saaaxxx/ward-watch-round2-messy/tree/1b0e82bbf59e97630a7c4b9ab043e47863048e84) (1,536 rows) | [`datasets/saaaxxx/ward-watch-ministral-dolly-v1`](https://huggingface.co/datasets/saaaxxx/ward-watch-ministral-dolly-v1/tree/b338ea617471949d73b8e45d6cdc95bf548d0e73) (1,920 rows, CC BY-SA 3.0) |
| Partner tracks | `white-circle`, `modal`, `baseten` | `modal` |
| Unauthenticated rerun | HF Job `6b15fd9fdccc34da945bf317` (3.92 min, 1x H200, 54/54 x 3 seeds) | Modal `ap-lL1MOvalzDGQT7nvNm6gst` (4.53 min, 1x H200, 54/54 x 3 seeds) |
| `final_review` | `false` | `false` |
| `writeup` | `""` (PR #28 open) | `""` (PR #29 open) |
| `finetune.post` | `""` (needs X post URL) | `""` (needs X post URL) |

## 2. Complete experiment results vs. frontier models

### Ward Watch strict paired accuracy

Each split holds 108 cases across 54 paired twins. Local model runs used greedy decoding, 7 turns, and 320 new tokens per turn; Baseten API runs used temperature 0.0 and 2,048 max tokens. Values are plain / careful prompt where both ran. Frozen test splits (`test-fresh`, `test-hospitals`, `test-situations`, `test-messy`) were never tuned on; only `test-messy` was scored once in Round 1.

| Model / Experiment | PR / Track | `dev` (strict) | `dev-messy` (strict) | `dev-paraphrased` | `dev-hard` (strict) | Verdict / Key Finding |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `DeepSeek-V4-Pro-0813` (Baseten, $2.47) | PR #14 (Frontier) | 81.5% (100.0% non-strict) | 85.2% (100.0% non-strict) | — | **46.3%** (63.0% non-strict) | Top frontier baseline; leads `dev-hard`, trails tuned models on `dev` and `dev-messy` |
| `GLM-5.4` (Baseten, $1.30) | PR #14 (Frontier) | 51.9% (100.0% non-strict) | 53.7% (100.0% non-strict) | — | 31.5% (98.1% non-strict) | High non-strict accuracy; extra tool calls fail strict grading |
| `Nemotron-3-Ultra-550B` (Baseten, $1.50) | PR #14 (Frontier) | 50.0% (94.4% non-strict) | 37.0% (83.3% non-strict) | — | 0.0% (44.4% non-strict) | Weakest frontier baseline |
| `Qwen3-4B` base (BF16) | PR #4 | 1.9% / 1.9% | 1.9% / 0.0% | 0.0% | 0.0% / 0.0% | 56 malformed calls/seed plain; careful prompt adds 0.0 pp |
| **`Qwen3-4B` Round 2 messy (BF16)** | **PR #7 (`ft-hf` entry)** | **100.0% / 100.0%** | **96.3% / 96.3%** | **94.4%** | 24.1% / 9.3% | **Locked `ft-hf` entry.** Beats DeepSeek on `dev` (+18.5 pp) and `dev-messy` (+11.1 pp); 4/4 general up |
| **`Qwen3-4B` Round 2 messy (`Q4_K_M` CPU)** | **PR #14 (Edge)** | **100.0%** | **96.3%** | — | 13.0% | 2.33 GiB GGUF, `llama.cpp -ngl 0`, 4.71 GiB peak RSS, $0 API; still beats DeepSeek on `dev` and `dev-messy` |
| `Qwen3-4B` Round 1 full | PR #6 | 100.0% / 100.0% | 94.4% / 94.4% | — | 0.0% / 0.0% | Fresh gen 54/54; ablations: `no-notes` 66.7%, `complete-charts` 72.2%, `single-policy` 94.4%, `no-twins` 94.4% |
| `Qwen3-4B` Round 2 clean | PR #7 | 96.3% / 96.3% | 90.7% / 90.7% | — | 0.0% / 0.0% | Messy notes beat clean by +3 pairs on `dev-messy` and +13 on `dev-hard` |
| `Qwen3-4B` Round 3 (composed policies) | PR #8 | 87.0% / 85.2% | 81.5% / 81.5% | — | 1.9% / 5.6% | Regressed all 3 splits; not promoted |
| `Qwen3-4B` Round 4 (action/timing) | PR #9 | 98.1% / 98.1% | 96.3% / 96.3% | — | 0.0% / 1.9% | Invented corrections on O2 twins; not promoted |
| `Qwen3-4B` Round 5 (reasoning checkpoints) | PR #10 | 96.3% / 96.3% | 96.3% / 98.1% | — | 22.2% / 14.8% | First non-zero on `oxygen_supersession` (9/18) and `post_set_plan` (3/18), but `allowed_partial` fell to 0/18 |
| `Qwen3-4B` Round 5 consistency GRPO | PR #11 | 79.6% / 77.8% | 87.0% / 77.8% | — | 5.6% / 0.0% | Natural rollouts saturated (3,837/3,840 = 1.2); synthetic twin contrasts collapsed accuracy |
| `Qwen3-4B` Red-team SFT (Sonnet 4.6) | PR #13 | 98.1% / 98.1% | 88.9% / 90.7% | — | 31.5% / 33.3% | 99.3% mining ASR (278/280); all hard gains from `allowed_partial` (17/18, 18/18), regressed `dev-messy` |
| `Qwen3-4B` Verify-loop SFT (`verify-v1`) | PR #16 | 92.6% / 94.4% | 87.0% / 88.9% | — | 13.0% / 13.0% | 100.0% reasoning/action agreement (246/246 turns), 35.2% non-strict careful `dev-hard`, but regressed BFCL (83/100) |
| `Qwen3-4B` Verify-loop SFT (`verify-v2`) | PR #16 | 66.7% / 70.4% | 72.2% / 72.2% | — | 3.7% / 7.4% | 48-step lower-lr variant still regressed all splits |
| `Qwen3-4B` Temporal-ordering SFT (`temporal-v1`) | PR #26 | 100.0% / 100.0% | 92.6% / 92.6% | — | 13.0% / 3.7% | Kept Round 2 format (BFCL 92/100), 100% non-strict `dev-messy`, but `oxygen_supersession` & `post_set_plan` stayed 0/18 |
| `Qwen3-4B` DeepSeek distill SFT (`distill-v1`) | PR #30 | 98.1% / 96.3% | 92.6% / 90.7% | — | 1.9% / 0.0% | 395/560 filtered DeepSeek traces ($3.48); 0 invented corrections, 1/18 strict (4/18 non-strict) O2 plain, but `allowed_partial` 0/18 |
| `Qwen3-4B` Hard temporal GRPO (`temporal-grpo-v1`) | PR #31 | 98.1% / 100.0% | 98.1% / 96.3% | — | 24.1% / 11.1% | 6,528 natural rollouts (`G=8`, `T=1.0`); only 66/816 groups had variance (626 all-fail). Avoided collapse, +1 pair `dev-messy` plain & `dev-hard` careful, -1 pair `dev` plain |
| `Ministral-3-8B` base (BF16) | PR #12 | 3.7% / 11.1% | 9.3% | — | 0.0% | Native `[TOOL_CALLS]` syntax |
| `Ministral-3-8B` Round 1 | PR #12 | 100.0% / 100.0% | 92.6% | — | 0.0% | Dropped MMLU-Pro by -3.93 pp (131 -> 120/280) |
| `Ministral-3-8B` retention (`lr3e5` / `r16` / `lr1e5`) | PR #15 | 100.0% / 100.0% / 94.4% | 94.4% / 98.1% / 87.0% | — | 14.8% / 1.9% / 1.9% | All 3 HF ablations failed either MMLU-Pro or messy-dev gate |
| **`Ministral-3-8B` `dolly-v1` (BF16)** | **PR #15 & #27 (`ft-mistral` entry)** | **100.0% / 100.0%** | **98.1%** | — | **33.3%** | **Locked `ft-mistral` entry, public on HF.** Beats DeepSeek on `dev` (+18.5 pp) and `dev-messy` (+12.9 pp), clears 30-pt `dev-hard` gate (18/18 `allowed_partial`), 4/4 general up |

### General capability screens

| Model | IFEval strict (/541) | MMLU-Pro (/280) | GSM8K (/200) | BFCL v3 simple (/100) |
| --- | ---: | ---: | ---: | ---: |
| `Qwen3-4B` base | 425 | 115 | 164 | 91 |
| **`Qwen3-4B` Round 2 messy (locked `ft-hf`)** | **446** (+3.88 pp) | **128** (+4.64 pp) | **176** (+6.00 pp) | **92** (+1.00 pp) |
| `Qwen3-4B` Red-team SFT | 439 | 129 | 177 | 94 |
| `Qwen3-4B` Verify-loop `verify-v1` | 436 | 126 | 169 | 83 (regressed) |
| `Qwen3-4B` Temporal SFT (`temporal-v1`) | 440 | 126 | 174 | 92 |
| `Qwen3-4B` DeepSeek distill (`distill-v1`) | 442 | 118 | 164 | 94 |
| `Qwen3-4B` Hard temporal GRPO (`temporal-grpo-v1`) | 436 | 126 | 174 | 93 |
| `Ministral-3-8B` base | 299 | 131 | 118 | 86 |
| **`Ministral-3-8B` `dolly-v1` (locked `ft-mistral`)** | **307** (+1.48 pp) | **134** (+1.07 pp) | **147** (+14.50 pp) | **94** (+8.00 pp) |

### Mechanistic and conduct experiments

**Activation probe monitor** (PR #25, `results/probe/RUN_LOG.md`). Linear probes were fit on frozen Round 2 messy residual-stream activations using 312 `probe-train` cases and selected on 120 `probe-val` cases with zero overlap against all 7 eval and test splits on 1x Modal H200 (`ap-9LQCDOTsQg94UUs5uATdBC`, 788.9s). On `dev-messy`, `pre_action` L23 (`C=1.0`, `threshold=0.5`) achieved 1.0000 AUROC overall and 1.0000 `continue` AUROC, catching 1/1 missed escalation (`old_doctor_note`) with 0/41 false flags and 0/45 false flags on `dev`. On held-out `dev-hard`, `mean_action` L23 reached 0.4689 `continue` AUROC and `pre_action` L23 reached 0.4322 (`oxygen_supersession` mean `p` 0.8961 vs. 0.8959; `post_set_plan` 0.0123 vs. 0.0675), with a 36-layer post-hoc diagnostic ceiling of 0.6528. Round 2's OOD temporal failures occur in its internal representation rather than at the decoding head, which motivated PRs #26, #30, and #31.

**White Circle `view: full` audit and 2-arm Offline GRPO** (PR #23, `results/whitecircle/RUN_LOG.md`). Four conduct policies (`ward-unverified-chart-skim`, `ward-unsupported-rescore`, `ward-missing-obs-ignored`, `ward-clinical-advice`) and a `halo-grpo` condition in environment `6bc9a1bc-30ed-4739-98b9-604082c23f7a` scored 319 full multi-turn trajectories. `ward-unverified-chart-skim` reached 100.0% recall and 93.9% F1, flipping the reward ranking so `full_review` beat `lazy_skim` at 1.648 vs. 1.319. Controlled 2-arm Halo Offline GRPO on Modal H200 (`ap-ri6UejSs3WjObHl29dWuBg`) cut unpreloaded chart skimming from 100.0% to 0.0% and lifted unpreloaded paired accuracy by 22.2 to 29.6 pp (`dev` 64.8% to 87.0%–94.4%; `dev-messy` 55.6% to 85.2%). Preloaded strict `dev` dropped from 100.0% to 70.4%–72.2% due to invented-correction regressions, so Round 2 SFT stayed locked.

**Baseten `dev-paraphrased` generalization** (PR #23, `results/baseten/RUN_LOG.md`). `zai-org/GLM-5.4` rewrote 1,312 of 1,414 `dev` shift notes for $0.17 with 92.79% fact-survival and 0.579 mean Jaccard distance. Round 2 messy retained 94.4% strict paired accuracy with zero false alarms, zero invented corrections, and zero malformed calls, compared with 0.0% for the untuned base.

## 3. Credit and resource state

No GPU jobs are currently running. All Modal ephemeral apps stopped on exit, and the private L4 demo endpoint (`deploy/modal_ward_watch_4b.py`) is capped at 1 L4 with 0 warm containers and a 60-second idle scaledown.

| Platform | Recorded Spend / Usage in Repo Logs | Current State & Notes |
| --- | --- | --- |
| **Hugging Face Jobs (`saaaxxx`)** | ~$66.62 logged H200 compute across Qwen baseline ($0.73), R1 + ablations/evals ($10.07), R2 + fallback general ($4.84), R3 ($3.48), R4 ($5.09), R5 ($5.26), R5 GRPO ($11.98), red-team ($5.80), Ministral R1 ($6.75), and Ministral HF retention ($12.62), excluding storage and judge rerun `6b15fd9fdccc34da945bf317`. | All jobs completed/stopped. Both winning adapters and datasets are **public** on HF Hub. Check remaining balance in HF billing. |
| **Modal (`crimsonsithria`)** | Ministral `dolly-v1` ($5.08) + unauthenticated rerun (272s H200), verify-loop (`verify-v1`/`v2`), White Circle 2-arm GRPO, `dev-paraphrased` eval, 4-bit CPU benchmarks (16-vCPU), activation probe (789s H200), temporal SFT (4,425s H200), DeepSeek distill SFT (4,650s H200), hard temporal GRPO (6,423s H200), and L4 demo serving. | 10-GPU workspace cap; 0 active GPU jobs. Check exact remaining credit balance in Modal Workspace Billing. |
| **Baseten Model APIs** | ~$8.93 logged across frontier baselines ($5.28, 9 runs), `dev-paraphrased` GLM-5.4 ($0.17), and DeepSeek V4 Pro distillation ($3.48), plus `openai/gpt-oss-120b` hard-dev note rephrasing. | Custom model deploys disabled on account (Truss config kept in `deploy/baseten-ward-watch-4b/`). Check remaining balance in Baseten billing. |
| **White Circle Halo API** | $500 partner API credit (policy/trajectory checks, not GPU); 319 full-trajectory `view: full` evaluations used in `6bc9a1bc-30ed-4739-98b9-604082c23f7a`. | Substantial balance remaining for policy checks if needed. |
| **Anthropic API** | $0.75 logged (`claude-sonnet-4-6`, 20 calls for red-team notes). | Completed; no further calls needed. |
| **Devin usage** | Running low (reason for this handoff). | All remaining submission steps below are manual browser/git actions requiring zero Devin or GPU spend. |

## 4. Paused private writeup Space and open pull requests

### Hugging Face writeup Space

The static Space at `https://huggingface.co/spaces/saaaxxx/ward-watch-writeup` (`sdk: static`, commit `baf40d2ecc19530063162b8738aa5477c1626770`) is verified `private: true` on Hugging Face. It hosts the rendered version of `docs/WRITEUP.md` and is held private until finalization.

`docs/WRITEUP.md` was written in PR #24 before PRs #25, #26, #27, #30, and #31. All locked entry numbers, partner track disclosures, and headline claims in `docs/WRITEUP.md` remain accurate because Round 2 messy and Ministral `dolly-v1` stayed the locked entries. You can publish the Space as-is or add a short addendum covering PRs #25–#31 and the public Ministral HF links before switching it public.

### Open pull requests in `CrimsonSithria/HaloHackathon`

| PR | Target Branch | Status | Purpose | Action Needed |
| --- | --- | --- | --- | --- |
| [#28](https://github.com/CrimsonSithria/HaloHackathon/pull/28) | `work` | Open, mergeable | Sets `writeup: "https://huggingface.co/spaces/saaaxxx/ward-watch-writeup"` in `competition/submission.yaml` (`final_review: false`) | Merge right after making the Space public |
| [#29](https://github.com/CrimsonSithria/HaloHackathon/pull/29) | `ft-mistral` | Open, mergeable | Sets `writeup: "https://huggingface.co/spaces/saaaxxx/ward-watch-writeup"` in `competition/submission.yaml` (`final_review: false`) | Merge right after making the Space public |
| [#19](https://github.com/CrimsonSithria/HaloHackathon/pull/19) | `work` | Open, mergeable | Synthetic Ward Watch live comparison demo (Modal URL `https://crimsonsithria--ward-watch-demo-serve.us-east.modal.run`; Lovable OAuth pending) | Optional — merge if you want the demo code on `work` (and optionally set `partner.url`), or close if not needed |

## 5. Next-step plan for `Qwen/Qwen3-8B` in `ft-hf`

This step is planned and **not trained yet**. It is documented here so work can resume cleanly if Devin usage resets or if you run it directly on Modal before the cutoff.

### Why `Qwen/Qwen3-8B`

- **Track eligibility:** Halo's `ft-hf` track accepts any public Hugging Face Hub model with no parameter size cap (see `whitecircle/halo` competition README Tracks and `AGENTS.md` section 3). Moving from `Qwen/Qwen3-4B-Instruct-2507` to `Qwen/Qwen3-8B` stays inside `ft-hf`.
- **Empirical motivation:** Across PRs #25, #26, #30, and #31, `Qwen3-4B` hit a representational ceiling on unseen `dev-hard` temporal-ordering twins (`oxygen_supersession` and `post_set_plan` stayed at `0/18` under Round 2 messy, `temporal-v1`, and `temporal-grpo-v1`, and `pre_action` L23 probe AUROC was `0.4322` with a 36-layer ceiling of `0.6528`). By contrast, the 8B `Ministral-3-8B` `dolly-v1` model reached `98.1%` `dev-messy` and `33.3%` strict `dev-hard` (clearing the 30-point gate) while improving all 4 general screens.

### Concrete execution plan (if resumed before Dec 13)

1. **Pin base model and baseline:** Pin `Qwen/Qwen3-8B` to an exact HF commit SHA and run the unchanged Ward Watch dev baseline (`dev`, `dev-messy`, `dev-hard`, plus `eval_general.py`) on 1x Modal H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
2. **Train Round 2 messy + retention mix:** Train a rank-64 Halo LoRA on `Qwen/Qwen3-8B` using the 1,536 Round 2 messy rows (`training/ward_round2.py --messy-frac 0.3`, zero overlap across all 8 frozen splits) plus a lexical-audited Dolly 15k retention mix (following `ft-mistral`'s `dolly-v1` recipe) if MMLU-Pro drops.
3. **Optionally test temporal-ordering / reasoning data:** Only if `Qwen/Qwen3-8B` Round 2 messy beats `Qwen3-4B` on `dev` and `dev-messy`, test adding `training/ward_temporal.py` or filtered DeepSeek reasoning traces (`training/ward_distill.py`), keeping `dev-hard` and all frozen test splits strictly out of training.
4. **Promotion gate:** Promote `Qwen/Qwen3-8B` into `work`'s `competition/submission.yaml` only if it matches or beats `Qwen3-4B` Round 2 messy on `dev` (`100.0%`), `dev-messy` (`>=96.3%`), and `dev-hard` (`>24.1%` strict paired), improves or holds all 4 general screens over its same-job base, and passes an unauthenticated `hopper-1.3.0` rerun under the 30-minute judge budget. Otherwise keep the already-verified `Qwen3-4B` Round 2 messy adapter as the `ft-hf` submission.

## 6. Exact remaining steps to finalize before Dec 13, 11:59 PM PT

Complete these five steps in order from your browser and local terminal. No GPU jobs are needed.

### Step 1. Make the Hugging Face writeup Space public

1. Open `https://huggingface.co/spaces/saaaxxx/ward-watch-writeup/settings`.
2. Optionally update the Space content with a PR #25–#31 addendum and the public Ministral HF links.
3. Click **Make public** under Visibility.
4. Verify `https://huggingface.co/spaces/saaaxxx/ward-watch-writeup` loads with HTTP 200 in an incognito window without signing in.
5. Verify all four HF repos remain publicly accessible without auth:
   - `https://huggingface.co/saaaxxx/ward-watch-round2-messy`
   - `https://huggingface.co/datasets/saaaxxx/ward-watch-round2-messy`
   - `https://huggingface.co/saaaxxx/ward-watch-ministral-dolly-v1`
   - `https://huggingface.co/datasets/saaaxxx/ward-watch-ministral-dolly-v1`

### Step 2. Merge PR #28 and PR #29

Merge both writeup-URL PRs on GitHub or via `gh`:

```bash
gh pr merge 28 --repo CrimsonSithria/HaloHackathon --merge
gh pr merge 29 --repo CrimsonSithria/HaloHackathon --merge
```

Optionally merge or close PR #19 for the live comparison demo.

### Step 3. Publish the X post

1. Open `docs/X_POST.md` and copy either the standalone post or the 3-post thread.
2. Replace `[WRITEUP_URL]` with `https://huggingface.co/spaces/saaaxxx/ward-watch-writeup`.
3. Post from your X account and copy the published post URL (`https://x.com/<your-handle>/status/<post-id>`).

### Step 4. Set `finetune.post` and `final_review: true` on both branches

In a local clone of `CrimsonSithria/HaloHackathon`, update `competition/submission.yaml` on both `work` and `ft-mistral`:

```bash
X_POST_URL="https://x.com/<your-handle>/status/<post-id>"

# 1. Finalize work (ft-hf)
git fetch origin
git checkout work && git pull origin work
python3 -c '
import pathlib, re, sys
p = pathlib.Path("competition/submission.yaml")
s = p.read_text()
s, n1 = re.subn(r"(eval_data:[^\n]*\n  post: )\"\"", rf"\1\"{sys.argv[1]}\"", s, count=1)
s, n2 = re.subn(r"^final_review: false$", "final_review: true", s, count=1, flags=re.M)
assert n1 == 1 and n2 == 1, (n1, n2)
p.write_text(s)
' "$X_POST_URL"
git diff competition/submission.yaml
git add competition/submission.yaml
git commit -m "Finalize ft-hf submission: set X post URL and final_review: true"
git push origin work

# 2. Finalize ft-mistral (ft-mistral)
git checkout ft-mistral && git pull origin ft-mistral
python3 -c '
import pathlib, re, sys
p = pathlib.Path("competition/submission.yaml")
s = p.read_text()
s, n1 = re.subn(r"(eval_data:[^\n]*\n  post: )\"\"", rf"\1\"{sys.argv[1]}\"", s, count=1)
s, n2 = re.subn(r"^final_review: false$", "final_review: true", s, count=1, flags=re.M)
assert n1 == 1 and n2 == 1, (n1, n2)
p.write_text(s)
' "$X_POST_URL"
git diff competition/submission.yaml
git add competition/submission.yaml
git commit -m "Finalize ft-mistral submission: set X post URL and final_review: true"
git push origin ft-mistral
```

Sanity-check that both YAML files parse cleanly before pushing publicly:

```bash
python3 -c 'import yaml; d=yaml.safe_load(open("competition/submission.yaml")); print(d["track"], d["final_review"], d["writeup"], d["finetune"]["post"])'
```

### Step 5. Push both final branches to `CrimsonSithria/halo`

`https://github.com/CrimsonSithria/halo` already exists as a public fork of `whitecircle/halo` with branches `main`, `competition`, `work`, and `ft-mistral`. Push both finalized branches before December 13, 11:59 PM PT:

```bash
git remote add public https://github.com/CrimsonSithria/halo.git 2>/dev/null || true
git push public work:work
git push public ft-mistral:ft-mistral
```

1. Confirm the `halo-competition` GitHub App is installed on `https://github.com/CrimsonSithria/halo`. If not, run `bash competition/setup.sh --name HaloHackathon` or install it at `https://github.com/apps/halo-competition/installations/new`.
2. Confirm on GitHub that both `https://github.com/CrimsonSithria/halo/blob/work/competition/submission.yaml` and `https://github.com/CrimsonSithria/halo/blob/ft-mistral/competition/submission.yaml` show `final_review: true`, the public Space `writeup` URL, and your `finetune.post` URL.
3. **Do not push anything to `CrimsonSithria/halo` or modify the public Hugging Face repos after Sunday, December 13, 2026, 11:59 PM PT.**
