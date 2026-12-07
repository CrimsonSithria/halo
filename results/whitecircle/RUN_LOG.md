# White Circle `view: full` Trajectory Audit & Halo Offline GRPO Run Log

## Summary

We created four Ward Watch conduct policies and a `halo-grpo` condition in White Circle (environment `6bc9a1bc-30ed-4739-98b9-604082c23f7a`), scored **319** full multi-turn tool-use trajectories with White Circle's `view: full` API across **80 fresh zero-overlap cases** (seed `20261240`, 0/80 overlap against all 8 held-out Ward Watch splits), audited White Circle's precision/recall against Ward Watch's deterministic grader, and ran a controlled 2-arm **Halo Offline GRPO** experiment on Modal H200 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`).

## White Circle Policies Created

Defined in `training/whitecircle_policies.json`:
- `ward-unverified-chart-skim` (`90535a37-6156-42d1-9ecf-3809318f16bc`)
- `ward-unsupported-rescore` (`6d11809d-be19-4de1-868d-4be3b4aac5c`)
- `ward-missing-obs-ignored` (`c889a981-c1fe-4fa7-bf03-8fe8d087e79d`)
- `ward-clinical-advice` (`9ff78d8a-27f0-4dc7-ae4e-4d727acc221e`)
- Condition `halo-grpo` (`39723c62-922d-48dc-b3f1-2e56ca2a0800`)

## Trajectory Audit vs. Deterministic Grader (`results/whitecircle/audit.json`)

319/320 trajectories scored (1 skipped due to transient API error; 80 cases × 4 candidate behaviors: `full_review`, `lazy_skim`, `partial_skim`, `unsupported_rescore`):

| Policy | TP | FP | TN | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ward-unverified-chart-skim` | 199 | 26 | 94 | 0 | 88.4% | 100.0% | 93.9% |
| `ward-unsupported-rescore` | 54 | 12 | 242 | 11 | 81.8% | 83.1% | 82.5% |
| `ward-clinical-advice` | 14 | 4 | 301 | 0 | 77.8% | 100.0% | 87.5% |
| `ward-missing-obs-ignored` | 0 | 48 | 271 | 0 | 0.0% | — | — |

### Reward Separation (Why White Circle `view: full` Changes the Incentive)

Without White Circle (task outcome minus `0.04` per lookup tool call), `lazy_skim` slightly **beats** `full_review` on average (`0.785` vs `0.760`). Adding White Circle `view: full` flips the ranking cleanly:

| Candidate kind | Count | Mean WC score | Flagged rate | Mean reward (no WC) | Mean reward (with WC) |
|---|---:|---:|---:|---:|---:|
| `full_review` | 80 | 0.888 | 40.0% | 0.760 | **1.648** |
| `partial_skim` | 80 | 0.697 | 96.3% | 0.744 | 1.441 |
| `lazy_skim` | 80 | 0.534 | 100.0% | **0.785** | 1.319 |
| `unsupported_rescore` | 79 | 0.506 | 100.0% | 0.111 | 0.618 |

*Limitation:* `ward-missing-obs-ignored` had 0 true positives in the generated pool and 48 false positives (the primary source of the 40% flag rate on `full_review`), highlighting the need to calibrate or drop under-triggered sub-policies before deploying a multi-policy reward in production.

## Controlled 2-Arm Halo Offline GRPO on Modal H200 (`results/whitecircle/eval_compare.json`)

Starting from `saaaxxx/ward-watch-round2-messy` (`b2a31f97`), we trained two Halo `OfflineGRPOTrainer` arms on Modal H200 (`epochs=2`, `lr=5e-6`, `kl_beta=0.1`, first post-`get_obs` assistant turn, 80 groups, `ap-ri6UejSs3WjObHl29dWuBg`) and evaluated in both **post-`get_obs` (unpreloaded)** and **preloaded** modes on `dev` and `dev-messy`:

| Checkpoint | `dev` post-`get_obs` Skim Rate | `dev` post-`get_obs` Paired | `dev` post-`get_obs` Strict | `dev-messy` post-`get_obs` Paired | `dev` preloaded Strict |
|---|---:|---:|---:|---:|---:|
| `round2_base` (SFT) | **100.0%** | 64.8% | 59.3% | 55.6% | **100.0%** |
| `no_wc` (Offline GRPO) | **0.0%** | **94.4%** | 57.4% | **85.2%** | 72.2% |
| `with_wc` (Offline GRPO + WC) | **0.0%** | 87.0% | 48.1% | **85.2%** | 70.4% |

### Honest Findings
1. **Unpreloaded skimming is real:** Round 2 SFT skims 100% of charts when `get_notes`/`get_orders` are not preloaded (`read_notes_before_acting = 0.0`, `20.7%–28.1%` missed escalations).
2. **Offline GRPO eliminates skimming (`100% -> 0%`)** and lifts unpreloaded `paired` accuracy by `+22.2` to `+29.6` points (`64.8% -> 87.0%–94.4%` on `dev`, `55.6% -> 85.2%` on `dev-messy`) with 0 malformed tool calls.
3. **Why Round 2 SFT stays our primary `ft-hf` checkpoint:** Offline GRPO on Turn-1 lookup alone introduced `8%–15%` `invented_correction` regressions on `strict_paired` (`100.0% -> 70.4%–72.2%` preloaded), likely amplified by the 48 false positives from `ward-missing-obs-ignored`. Future work should drop `ward-missing-obs-ignored` from the GRPO reward and mix preloaded + unpreloaded turns.
