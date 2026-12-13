# Ward Watch SFT run log

## 2026-12-06 UTC — ten-step smoke

- [HF job `6b15c7f1dccc34da945af7ef`](https://huggingface.co/jobs/saaaxxx/6b15c7f1dccc34da945af7ef), source `ffe39c355a2359848995c94f0434f00bc803bb87`, one H200, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, timeout 25 minutes. The dry run returned `(dry run) Job not submitted.`; the real job returned `COMPLETED`. Estimated GPU cost **$0.15** (106 running seconds at $5/hour; excludes storage); timeout cap **$2.09** at this rate.
- Qwen revision `cdbee75f17c01a7cc42f958dc650907174af0554`, trainer seed `20261211`, data seed `20261209`, 1,536 full-arm rows, data SHA-256 `735ce9ad7cd74b5bd9f3f6ac9d87aaed83e2306f6a634c1942d35768c41ab132`. The [data manifest](data-manifest.json) records all five arms and their overlap audits. No exact or near duplicates met the episode-level threshold. Reusable note templates are separately counted. Frozen tests were checked for data overlap only, not scored.
- CPU tokenizer preflight lengths (min / median / p95 / max): full 2506 / 2580 / 2754 / 2823; single-policy 2505 / 2585 / 2766 / 2825; no-twins 2506 / 2577 / 2756 / 2835; complete-charts 2513 / 2582 / 2748 / 2829; no-notes 2142 / 2169 / 2218 / 2232. No rows exceeded 4096. The image also reported 1,536 training examples for the full arm.
- The pinned image's packed collator trained 72 tool-call tokens and masked 793 tool-response tokens on row `train-20261209-19-band_low_vs_medium-3a`. The 10 optimizer steps finished with mean training loss 0.3581. The private bucket contains `ward-sft/smoke-ffe39c355a2359848995c94f0434f00bc803bb87/adapter/checkpoint-10/` with the LoRA config, safetensors and trainer state. This was a training and checkpoint check, not a tuned accuracy measurement.

## 2026-12-06 UTC — full rank-64 LoRA

- [HF job `6b15c8a0dccc34da945afc9a`](https://huggingface.co/jobs/saaaxxx/6b15c8a0dccc34da945afc9a), source `ffe39c355a2359848995c94f0434f00bc803bb87`, one H200, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, timeout 45 minutes. Dry run: `(dry run) Job not submitted.` Full run: `COMPLETED`, 325 running seconds, estimated GPU cost **$0.45** at $5/hour (excludes storage), timeout cap **$3.75**.
- Same pinned model, trainer seed `20261211` and data seed `20261209` as smoke. Full-arm SHA-256: `735ce9ad7cd74b5bd9f3f6ac9d87aaed83e2306f6a634c1942d35768c41ab132`. One packed epoch on 1,536 examples, 96 optimizer steps, 184,350 unmasked output tokens, mean training loss 0.1608. The private bucket contains `ward-sft/full-ffe39c355a2359848995c94f0434f00bc803bb87/adapter/checkpoint-96/`, including the LoRA config, safetensors and trainer state.

## 2026-12-06 UTC — first tuned dev eval

- [HF job `6b15ca065f905d9800628fb4`](https://huggingface.co/jobs/saaaxxx/6b15ca065f905d9800628fb4), source `ffe39c355a2359848995c94f0434f00bc803bb87`, same H200 and image, timeout 1 hour. Dry run: `(dry run) Job not submitted.` Eval: `COMPLETED`, 495 running seconds, estimated GPU cost **$0.69** (excludes storage), timeout cap **$5.00**. Estimated full-training plus tuned-dev GPU cost **$1.14**.
- Same [base eval](../baseline/RUN_LOG.md) code, pinned model and settings (greedy/Hermes, batch 32, seven turns, 320 new tokens/turn), adding the step-96 adapter. Seeds `20261204 20261205 20261206`, prompts plain and careful, frozen dev SHA-256 `913dcf4e2a7a36c5d16bbba73929bcac4a251b81ab160079b41715c5e3b0833b` (108 cases / 54 pairs).
- [Per-seed and per-case JSON](qwen3-4b-tuned-dev.json): strict paired accuracy **100.0% ± 0.0 pp** on both prompts, up from **1.9% ± 0.0 pp** on base for each. All 54 pairs passed on every seed and prompt; both note and policy flips reached 100%. No missed escalations, false alarms, invented corrections, malformed calls or token/turn-cap hits. Both prompts averaged 4.306 calls per review; plain averaged 7,256 tokens/review and careful 7,390.
- The **+98.1 pp** dev uplift clears stop rule 2 on dev; careful prompting gained **0.0 pp** on the base. Greedy seeds are repeated executions, not independent generalization evidence. Fresh items, ablations, and general capability checks are still needed for the gate verdict. No frozen test split was scored.

## 2026-12-06 UTC — transfer and general capability jobs

All jobs below use one H200 and `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, at $5/hour before storage. The pinned Qwen revision, full training data and full adapter are unchanged. Ward jobs use greedy Hermes decoding, batch 32, seven turns, 320 new tokens/turn, and both plain and careful prompts. All used the three seeds above except the exploratory dev-messy comparison, which used `20261204` only.

| Run | HF Job | Source | Timeout | Data seed / SHA-256 |
| --- | --- | --- | ---: | --- |
| Fresh generation | [`6b15cc46dccc34da945b115b`](https://huggingface.co/jobs/saaaxxx/6b15cc46dccc34da945b115b) | `ffe39c355a2359848995c94f0434f00bc803bb87` | 60m | `20261210` / `098c1491a5ad6d68b66aa67f94c77780be71584a937184c0c89b72cce9f56124` |
| Hard dev | [`6b15cd27dccc34da945b17ff`](https://huggingface.co/jobs/saaaxxx/6b15cd27dccc34da945b17ff) | `e6aad66f98e2049311e510d870bf58928b2baf5f` | 60m | `20261212` / `9e9561ad6408696d243968d3320751405bdf22607e239445b681c5db697c3d47` |
| Frozen messy (PR #5) | [`6b15cd27dccc34da945b17fe`](https://huggingface.co/jobs/saaaxxx/6b15cd27dccc34da945b17fe) | `79cadb54122728502c0457e38df310af616ae7c1` | 60m | `20261211` / `447cc1ecd82ecacceb1646ef2ce44d72c87f5198ec6d390c0adddd74910f0ebf` |
| Messy dev | [`6b15cd575f905d980062a363`](https://huggingface.co/jobs/saaaxxx/6b15cd575f905d980062a363) | `33b03702af116ddbb62d571e7f120b1e125efab6` + PR #5's note transform | 40m | `20261214` / `2fc8f300eb64f4f431e1318a5787fb6e349909297dcc45466f3a1260e4d263e5` |
| General comparisons | [`6b15cd275f905d980062a1e7`](https://huggingface.co/jobs/saaaxxx/6b15cd275f905d980062a1e7) | `e6aad66f98e2049311e510d870bf58928b2baf5f` | 75m | `20261213`; pinned dataset/scorer revisions in `probe/eval_general.py` |
| Four ablation trainings | [`6b15cc50dccc34da945b1187`](https://huggingface.co/jobs/saaaxxx/6b15cc50dccc34da945b1187) | `ffe39c355a2359848995c94f0434f00bc803bb87` | 50m | `20261209`; per-arm hashes in [data-manifest.json](data-manifest.json); trainer seed `20261211` |

Messy dev returned `COMPLETED` (403 running seconds, **$0.56**). In the
[base report](qwen3-4b-base-dev-messy.json), strict paired accuracy was
1/54 plain and 0/54 careful. The [tuned report](qwen3-4b-tuned-dev-messy.json)
scored 51/54 (94.4%) on both prompts.

Fresh generation returned `COMPLETED` (889 running seconds, **$1.23**).
Strict paired accuracy went from 0/54 to 54/54 on both prompts for all three
runs ([base](qwen3-4b-base-fresh-20261210.json), [tuned](qwen3-4b-tuned-fresh-20261210.json)).
This is transfer to new draws from the same generator, not evidence of transfer
to new policy logic.

Hard dev returned `COMPLETED` (803 running seconds, **$1.12**).
Both [base](qwen3-4b-base-dev-hard.json) and [tuned](qwen3-4b-tuned-dev-hard.json)
missed all 54 strict pairs on both prompts and all three seeds (0/18 in each
family). Tuning improved strict case accuracy from 5.6% to 33.3% plain and from
3.7% to 35.2% careful, but missed escalations increased from 50.0% to 61.1%
plain and 66.7% careful. **PLAN stop rule 2 triggers on hard transfer**:
do not advance to RL on the strength of same-generator scores. The harder
set did not saturate; teach and test compositions of unfamiliar policy,
note timing and chart evidence rather than increasing test difficulty now.

The explicit frozen messy evaluation returned `COMPLETED` (849 running
seconds, **$1.18**). Strict paired accuracy went from 3/54 to 52/54
(5.6% to 96.3%) plain and 1/54 to 50/54 (1.9% to 92.6%) careful, on all three
seeds ([base](qwen3-4b-base-test-messy.json), [tuned](qwen3-4b-tuned-test-messy.json)).
No frozen definitions were changed. Use messy dev, not this frozen score,
for selecting the next recipe.

All four ablation trainings returned `COMPLETED` (1,186 running seconds,
**$1.65** total). Each saved a step-96 adapter. The matching ablation evals
use the hard-dev evaluator source in the table above, frozen dev and hard dev,
both prompts, model seed `20261204`, and a 40-minute timeout each.

All four eval jobs returned `COMPLETED`. Strict paired scores (plain / careful):

| Ablation | Eval job | GPU seconds / cost | Original dev | Hard dev |
| --- | --- | ---: | ---: | ---: |
| single-policy | [`6b15d128dccc34da945b2a51`](https://huggingface.co/jobs/saaaxxx/6b15d128dccc34da945b2a51) | 334 / $0.46 | 94.4% / 92.6% | 0% / 0% |
| no-twins | [`6b15d128dccc34da945b2a52`](https://huggingface.co/jobs/saaaxxx/6b15d128dccc34da945b2a52) | 339 / $0.47 | 94.4% / 96.3% | 0% / 0% |
| complete-charts | [`6b15d1285f905d980062b421`](https://huggingface.co/jobs/saaaxxx/6b15d1285f905d980062b421) | 450 / $0.63 | 72.2% / 72.2% | 0% / 0% |
| no-notes | [`6b15d1285f905d980062b420`](https://huggingface.co/jobs/saaaxxx/6b15d1285f905d980062b420) | 299 / $0.42 | 66.7% / 66.7% | 0% / 0% |

The full arm was 100% / 100% and 0% / 0%, respectively. Removing notes or
incomplete charts produced the largest same-generator drops. No ablation
demonstrated strict paired hard transfer.

The general capability job returned `COMPLETED` (1,697 running seconds,
**$2.36**). The base and tuned reports use matching item IDs and generation
settings; the JSON contains the per-item responses and results
([base](general-base.json), [tuned](general-tuned.json)).

| General screen | Base | Tuned | Change |
| --- | ---: | ---: | ---: |
| IFEval, prompt-level strict | 426/541 (78.74%) | 432/541 (79.85%) | +1.11 pp |
| MMLU-Pro, fixed subset | 115/280 (41.07%) | 127/280 (45.36%) | +4.29 pp |
| GSM8K, fixed subset | 164/200 (82.00%) | 177/200 (88.50%) | +6.50 pp |
| BFCL v3 simple, Hermes-call proxy | 91/100 (91.00%) | 94/100 (94.00%) | +3.00 pp |

None of these screens showed a decline, so PLAN stop rule 4 did not trigger
on the measured samples. They do not establish broader capability retention.
The SFT generalization gate still **fails** on hard dev under stop rule 2.

## Round 2: policy and timing families, with and without messy notes

The matched arms used data seed `20261215`: 256 rows per new family
(`interval_activation`, `corrected_pulse_deadline`, `refusal_protocol`) and
768 newly seeded replay rows from existing training templates. Neither arm
contains the hard-dev families. The noisy arm changed 230 of 768 twin pairs
(460 rows). The rows matched in order, with differences only in the selected
`get_notes` responses. The [clean](round2/clean-manifest.json) and
[messy](round2/messy-manifest.json) manifests give data hashes and overlap
audits. Both found zero exact and zero near matches across eight splits at
the 0.90 Jaccard cutoff; the respective maxima were 0.2068 and 0.2036.
Frozen test splits were checked for overlap, not scored or changed.

The source was based on `70cf9f1a4b6e0cb990d3b298299fd656967f9316` plus the
round-two generator and the unchanged note renderer from PR #5
(`79cadb54122728502c0457e38df310af616ae7c1`). The uploaded source fingerprint
(SHA-256 of sorted, relative-path `sha256sum` records) was
`e46b3c2c7de4839053440b24a61eb42321fd39c424e72636eb1f27d9b0ca6734`.
The current generator also handles loading `test-messy` when PR #5 provides
it directly, without applying note noise a second time.
Both jobs used the same plain rank-64 Halo LoRA recipe, training seed
`20261211`, Qwen revision `cdbee75f17c01a7cc42f958dc650907174af0554`,
`public.ecr.aws/whitecircle/halo:hopper-1.3.0`, and one H200 with a 35-minute
timeout. Both completed 96 steps and saved `checkpoint-96`.

| Arm | HF job | GPU time | Est. cost at $5/h |
| --- | --- | ---: | ---: |
| Clean | [6b15d4f0dccc34da945b393b](https://huggingface.co/jobs/saaaxxx/6b15d4f0dccc34da945b393b) | 936 s | $1.30 |
| Messy | [6b15d4f05f905d980062c2ba](https://huggingface.co/jobs/saaaxxx/6b15d4f05f905d980062c2ba) | 895 s | $1.24 |

Estimated GPU total: $2.54, excluding storage. Preflight found longest
rendered rows of 2,832 (clean) and 2,817 (messy) tokens against the 4,096-token
limit. Halo trained 101 tool-call tokens and masked 775/761 tool-response
tokens in the audited clean/messy row.

Strict paired accuracy, plain / careful, with one greedy model seed
(`20261204`) and identical settings and ordered case IDs in both arms:

| Split | Prior full | Clean | Messy |
| --- | ---: | ---: | ---: |
| Dev (template check) | 54/54 / 54/54 | [52/54 / 52/54](round2/clean-dev.json) | [54/54 / 54/54](round2/messy-dev.json) |
| Messy dev | 51/54 / 51/54 | [49/54 / 49/54](round2/clean-dev-messy.json) | [52/54 / 52/54](round2/messy-dev-messy.json) |
| Hard dev | 0/54 / 0/54 | [0/54 / 0/54](round2/clean-dev-hard.json) | [13/54 / 5/54](round2/messy-dev-hard.json) |

**Do not advance either adapter to RL.** Messy training improved messy dev
by 3 pairs on each prompt relative to the matched clean arm without a drop on
template dev. All hard-dev gains came from permitted partial sets (13/18 plain,
5/18 careful). Oxygen supersession and pre/post-set doctor reviews remained
0/18 on each prompt. Worse, the noisy arm continued monitoring on every one of
the 36 hard-dev cases requiring escalation; the clean arm missed 35/36 plain
and 36/36 careful. Hard transfer therefore still fails stop rule 2.

### Round 2 messy fallback: general-capability check

[HF job `6b15ffbadccc34da945bfe27`](https://huggingface.co/jobs/saaaxxx/6b15ffbadccc34da945bfe27)
completed in 1,653 running seconds on one H200 in
`public.ecr.aws/whitecircle/halo:hopper-1.3.0`: approximately **$2.30**
at $5/hour, excluding storage. No training ran.

The job compared the pinned Qwen base to the published Round 2 messy
adapter at revision `b2a31f978778bc06d43e841574b59aa91cc79b0d`. It used
`probe/run_general.sh` and the existing seed (`20261213`), dataset and
scorer revisions, prompts, greedy decoding, token limits, and batch size
from `probe/eval_general.py`. Both arms used identical ordered items.

| General screen | Same-job base | Round 2 messy | Change |
| --- | ---: | ---: | ---: |
| IFEval, prompt-level strict | 425/541 | 446/541 | +3.88 pp |
| MMLU-Pro, fixed subset | 115/280 | 128/280 | +4.64 pp |
| GSM8K, fixed subset | 164/200 | 176/200 | +6.00 pp |
| BFCL v3 simple, Hermes-call proxy | 91/100 | 92/100 | +1.00 pp |

None of the four measured screens declined, so the fallback did not
trigger stop rule 4. This does not change the hard-dev verdict. The clean
Round 2 adapter was not evaluated here.

Summaries were recomputed from the per-item reports in the private
`hf://buckets/saaaxxx/ward-watch-runs/entry-public/general` directory:

| Report | SHA-256 |
| --- | --- |
| `general-base.json` | `04b5bae4b88d820f7e95e5927166708a5c7168a519e5ec3a6aab8d022a3bdc13` |
| `general-tuned.json` | `dc4a09e2c540aff57ffcdb453a54f4382037e6e2e75f8c44d434d713f04c33a8` |

## Round 3: composed policy rules

The single `--messy-frac 0.3` arm added eight rule families: replacement
readings, signed amendments, calibration timing, reviewed glucose orders,
handoff-gated urine orders, glucose order cancellation, interval renewal,
and interval expiry. Explicit site rules govern the facts planted in each
pair, but none of the three hard-dev families were generated. The
[data manifest](round3/data-manifest.json) records seed `20261216`, 1,536
rows (768 new and 768 newly generated replay), 460 noisy rows, and SHA-256
`63c5b4919dc4b1505a675181a2a42ad1e423877be2145b5a7a6356441d19199e`.
It found no exact or near matches to the eight evaluation splits at the 0.90
cutoff (max 0.2045). Frozen test data was checked for overlap, not scored.

The source was `a7cee897d2f5fae0d9db49e8e9bf3fbbe402b258`. The same pinned
Qwen revision and rank-64 Halo LoRA recipe used one H200 with the public
`hopper-1.3.0` image and training seed `20261211`. Preflight measured a
2,933-token maximum against 4,096 and verified 73 tool-call tokens trained
and 756 tool-response tokens masked on the audited row. The
[training and Ward eval job](https://huggingface.co/jobs/saaaxxx/6b15d99d5f905d980062d1d9)
completed in 833 GPU seconds (35-minute timeout, estimated $1.16 at $5/h),
saved `checkpoint-96`, and evaluated one greedy seed `20261204`.

| Ward split | Round 2 messy (plain / careful) | Round 3 (plain / careful) |
| --- | ---: | ---: |
| Dev, template check | 54/54 / 54/54 | [47/54 / 46/54](round3/dev.json) |
| Messy dev | 52/54 / 52/54 | [44/54 / 44/54](round3/dev-messy.json) |
| Hard dev | 13/54 / 5/54 | [1/54 / 3/54](round3/dev-hard.json) |

Round 3 still gets zero strict pairs on both oxygen supersession and doctor
review timing. All 18 hard cases with a review predating the triggering set
were incorrectly continued on each prompt. On plain oxygen cases that
required escalation, the model rescored and escalated on 15/18, but all 15
also requested an unnecessary full set and failed strict grading. The careful
prompt escalated just 1/18. Across hard dev, missed escalations fell from
36/36 in round 2 messy to 21/36 plain and 35/36 careful, but strict paired
accuracy regressed on all three splits. **Do not advance this adapter to RL.**
It does not clear the hard-transfer gate, and the comparison does not isolate
any single family or data change.

The [general capability job](https://huggingface.co/jobs/saaaxxx/6b15db6adccc34da945b52ae)
compared the [base model](round3/general-base.json) and
[round-three adapter](round3/general-tuned.json) on identical ordered items
and generation settings. It completed in 1,670 H200 seconds (60-minute
timeout, estimated $2.32). Round three cost approximately $3.48 total in GPU
time, excluding storage.

| General screen | Base | Round 3 | Change |
| --- | ---: | ---: | ---: |
| IFEval, prompt-level strict | 425/541 | 438/541 | +2.40 pp |
| MMLU-Pro, fixed subset | 115/280 | 128/280 | +4.64 pp |
| GSM8K, fixed subset | 164/200 | 175/200 | +5.50 pp |
| BFCL v3 simple, Hermes-call proxy | 91/100 | 93/100 | +2.00 pp |

No measured general screen declined versus the same-job base. The prior
base run got one additional IFEval prompt correct; the table uses the
concurrent baseline for this comparison. These subset scores do not
override the hard-transfer failure.
The ten jobs in this section cost an estimated **$10.07** total for GPU time,
excluding storage and note paraphrase calls.

## Round 4: exact actions and authorization timing

One rank-64 LoRA arm retrained from the pinned Qwen base with Round 2
messy's first 1,536 rows reproduced byte-for-byte, plus 384 targeted rows
(96 per family). Pressure and temperature amendments test whether a
corrected set is overdue, not merely whether a correction exists. Pharmacist
approval and consent test whether an authorization postdates the supplemental
order. These are distinct targets within one adapter, not independent
training ablations. No hard-dev families were included.

The [data manifest](round4/data-manifest.json) records replay seed
`20261215`, targeted seed `20261217`, 1,920 rows with 576 noisy rows
(`--messy-frac 0.3`), and JSONL SHA-256
`257c30b9caab9f3bba99ac96aa8c894de9877c4a13b152d8d7010a34c3338bc6`.
All eight overlap comparisons returned zero exact and zero near matches
at the 0.90 threshold (max 0.2036). Frozen tests were audited, not scored
or changed.

Source commit: `21028948911b0d6dc2042b01a6471377ead02420`. All jobs used
one H200 on `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and Qwen revision
`cdbee75f17c01a7cc42f958dc650907174af0554`. Training seed: `20261211`.
Preflight measured 2,955 max rendered tokens against 4,096; the audited
row trained 101 tool-call tokens and masked 761 tool-response tokens.
The dry-run submitted nothing. The training job saved the 10-step smoke
checkpoint before running the full epoch and saving `checkpoint-120`.

| Job | HF job ID | Timeout | Running time | Est. cost at $5/h |
| --- | --- | ---: | ---: | ---: |
| Preflight, smoke, train | [6b15e3a05f905d98006306f4](https://huggingface.co/jobs/saaaxxx/6b15e3a05f905d98006306f4) | 20 min | 514 s | $0.71 |
| Dev | [6b15e5ac5f905d98006313b6](https://huggingface.co/jobs/saaaxxx/6b15e5ac5f905d98006313b6) | 25 min | 495 s | $0.69 |
| Messy dev | [6b15e5acdccc34da945b8c6b](https://huggingface.co/jobs/saaaxxx/6b15e5acdccc34da945b8c6b) | 25 min | 510 s | $0.71 |
| Hard dev | [6b15e5ac5f905d98006313b7](https://huggingface.co/jobs/saaaxxx/6b15e5ac5f905d98006313b7) | 25 min | 470 s | $0.65 |
| General screens | [6b15e5acdccc34da945b8c6d](https://huggingface.co/jobs/saaaxxx/6b15e5acdccc34da945b8c6d) | 60 min | 1,674 s | $2.33 |

All five jobs completed. Estimated total GPU cost: $5.09, excluding storage.

Strict paired accuracy, plain / careful. Round 4 used greedy model seeds
`20261204`, `20261205`, and `20261206`, with identical scores across all
three. Round 2 is the previously recorded one-seed comparison.

| Split | Round 2 messy | Round 4 |
| --- | ---: | ---: |
| Dev (template check) | 54/54 / 54/54 | [53/54 / 53/54](round4/dev.json) |
| Messy dev | 52/54 / 52/54 | [52/54 / 52/54](round4/dev-messy.json) |
| Hard dev | 13/54 / 5/54 | [0/54 / 1/54](round4/dev-hard.json) |

On the oxygen supersession cases that required escalation, Round 4
rescored and escalated with no extra full-set request in 18/18 plain and
15/18 careful. On the other oxygen twins it invented a correction and
falsely escalated in 18/18 plain and 17/18 careful, leaving strict oxygen
pairs at 0/18 and 1/18. Round 4 still continued monitoring on all 18
pre-set doctor-review cases that required escalation, on both prompts.
Strict doctor-review pairs stayed at 0/18 on each prompt and allowed-partial
pairs fell from 13/18 plain and 5/18 careful to 0/18 on both.

The saved traces showed these scored decisions, with zero malformed
calls and zero token or turn caps across all 18 runs. The evaluator saves
parsed calls and final-text excerpts, not full raw per-turn generations.
**Do not advance this adapter to RL.** The gain in exact actions on the
escalation half did not transfer to full twins, review timing did not
improve, and hard-dev paired accuracy fails stop rule 2.

General screens compared the [same-job base](round4/general-base.json)
and [Round 4 adapter](round4/general-tuned.json) on identical settings
and ordered items. None declined, so the measured screens did not
trigger stop rule 4.

| General screen | Base | Round 4 | Change |
| --- | ---: | ---: | ---: |
| IFEval, prompt-level strict | 425/541 | 448/541 | +4.25 pp |
| MMLU-Pro, fixed subset | 115/280 | 128/280 | +4.64 pp |
| GSM8K, fixed subset | 164/200 | 176/200 | +6.00 pp |
| BFCL v3 simple, Hermes-call proxy | 91/100 | 94/100 | +3.00 pp |

## Round 5: evidence checkpoints and single-timestamp twins

Round 5 trained a rank-64 LoRA from the same pinned Qwen base. The data
uses 1,536 Round 2 messy replay rows, preserving their inputs, tool calls,
and tool responses, plus 512 new rows (128 each for glucose and output
order reviews and pressure and temperature amendments). Within each new
pair, only the time in one note changes. A doctor review before versus
after the set flips eligibility for the supplemental order; a measurement
from the current versus an earlier set flips correction applicability.
None of the hard-dev families were used in training.

Every trajectory states the observation set time, review coverage, and
correction applicability before a rescore or action. The checkpoint is
assistant text before the Hermes call in the same turn; no extra
inference turn, prompt instruction, or grading change is required.

The [data manifest](round5/data-manifest.json) records training data seed
`20261218`, replay seed `20261215`, 2,048 rows, and 614 noisy rows
(`--messy-frac 0.3`). JSONL SHA-256:
`e12e6b04d14905c88c3a5c420600140dcadef195ac039f0368805934bcbce82b`.
The eight overlap comparisons found zero exact or near matches at the
0.90 threshold (max 0.2036). Frozen test data was audited, not scored.

Training and evaluation source: `184f045e384b60f406eb1d2300d8f954445cded5`.
All jobs used one H200 on `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and
Qwen revision `cdbee75f17c01a7cc42f958dc650907174af0554`; the training
seed was `20261211`. Preflight found a longest rendered row of 2,929
tokens against the 4,096 cap. On the audited row, Halo trained 30 reasoning
and 101 tool-call tokens while masking 761 tool-response tokens. The
10-step smoke saved its adapter and ran two dev pairs under each prompt
without malformed calls or token/turn caps (0/2 strict pairs on both
prompts). The full run then saved `checkpoint-128`.

| Job | HF job ID | Timeout | Running time | Est. cost at $5/h |
| --- | --- | ---: | ---: | ---: |
| Preflight, smoke, train | [6b15f2f8dccc34da945bd11d](https://huggingface.co/jobs/saaaxxx/6b15f2f8dccc34da945bd11d) | 25 min | 559 s | $0.78 |
| Dev | [6b15f5375f905d9800636079](https://huggingface.co/jobs/saaaxxx/6b15f5375f905d9800636079) | 25 min | 500 s | $0.69 |
| Messy dev | [6b15f5375f905d9800636077](https://huggingface.co/jobs/saaaxxx/6b15f5375f905d9800636077) | 25 min | 464 s | $0.64 |
| Hard dev | [6b15f5375f905d980063607a](https://huggingface.co/jobs/saaaxxx/6b15f5375f905d980063607a) | 25 min | 421 s | $0.58 |
| Reasoning trace sample | [6b15f5365f905d9800636070](https://huggingface.co/jobs/saaaxxx/6b15f5365f905d9800636070) | 8 min | 169 s | $0.23 |
| General capability | [6b15f5365f905d9800636075](https://huggingface.co/jobs/saaaxxx/6b15f5365f905d9800636075) | 55 min | 1,673 s | $2.32 |

All six jobs returned `COMPLETED`. Total estimated GPU cost was $5.26
from 3,786 running seconds, excluding storage.

Strict paired accuracy, plain / careful. Round 5 used unchanged evaluation
prompts, parser, and decoding with greedy seeds `20261204`, `20261205`, and
`20261206`. Every split/prompt score was identical across seeds. Round 2
messy figures are historical and used one seed.

| Split | Round 2 messy | Round 4 | Round 5 |
| --- | ---: | ---: | ---: |
| Dev (template check) | 54/54 / 54/54 | 53/54 / 53/54 | [52/54 / 52/54](round5/dev.json) |
| Messy dev | 52/54 / 52/54 | 52/54 / 52/54 | [52/54 / 53/54](round5/dev-messy.json) |
| Hard dev | 13/54 / 5/54 | 0/54 / 1/54 | [12/54 / 8/54](round5/dev-hard.json) |

Hard-dev strict pairs were 9/18 plain and 7/18 careful for oxygen
supersession, 3/18 and 1/18 for review timing, and 0/18 on both prompts
for allowed partial sets. Compared with Round 2 messy, the two targeted
families improved from zero while allowed-partial accuracy fell from
13/18 plain and 5/18 careful. Round 5 missed 18/36 plain and 22/36 careful
required escalations, down from 36/36 on both prompts for Round 2 messy.
It still continued incorrectly on 15/18 plain and 17/18 careful cases
whose doctor review predated the set.

There were zero malformed calls and zero token or turn cap hits in all
18 official runs. The separate trace sample used the first two hard
pairs from each targeted family at one seed and both prompts. In all
16 sampled case/prompt traces the unchanged Hermes parser preserved the
set-time, review, and correction text before the first mutating tool
call. All four sampled pre-set doctor-review traces called
`continue_monitoring` despite saying the review did not cover the set.
Three gave the correct review time; the fourth cited 14:08 and called
it earlier than 13:55. The model can state the comparison without
applying it, and it can also state the comparison incorrectly. The
official reports retain calls and counters but not all raw generations.

General screens compared the [same-job base](round5/general-base.json)
with [Round 5](round5/general-tuned.json) on identical ordered items
and settings. None declined, so the measured screens did not trigger
stop rule 4.

| General screen | Base | Round 5 | Change |
| --- | ---: | ---: | ---: |
| IFEval, prompt-level strict | 425/541 | 438/541 | +2.40 pp |
| MMLU-Pro, fixed subset | 115/280 | 125/280 | +3.57 pp |
| GSM8K, fixed subset | 164/200 | 168/200 | +2.00 pp |
| BFCL v3 simple, Hermes-call proxy | 91/100 | 93/100 | +2.00 pp |

**Keep Round 2 messy as the fallback entry; do not advance Round 5 to RL.**
The targeted families show real but incomplete transfer. The loss on
allowed partial sets offsets that progress, the plain hard-dev score is
below Round 2, and hard-dev improvement over base is still below PLAN stop
rule 2's approximately 30-point gate.

## GRPO on reasoning–action consistency

Continued the Round 5 plain LoRA adapter from `checkpoint-128` (not the
submitted Round 2 messy adapter). The base model, image, and hardware were
unchanged: Qwen revision `cdbee75f17c01a7cc42f958dc650907174af0554`,
`public.ecr.aws/whitecircle/halo:hopper-1.3.0`, one H200 at $5/hr.
The [recipe](../../training/README.md#ward-watch-consistency-grpo) uses
single-turn Halo offline GRPO groups scored by the completed simulator
episode. Strict correctness pays 1, increased to 1.2 for grounded
pre-action reasoning consistent with the calls. Malformed or invalid
tool interactions and token caps pay -1; other incorrect or incomplete
episodes pay 0. No hard-dev or test cases are rollout inputs.

The [first smoke](https://huggingface.co/jobs/saaaxxx/6b166e575f905d980064286d)
(`1dfa24e194fb5421582ec567885280d45d39cee3`, smoke seed `20261223`)
ended before any optimizer steps: all 80 groups were duplicates within
the group, and all 480 episodes got 1.2. There were no malformed calls
or cap hits. The collector correctly refused the zero-advantage groups.
It used 467 running seconds ($0.65 estimated GPU cost). The revised
recipe adds counterfactual branches using sampled reasoning and tool
calls from the opposite training twin, including swapping just one
part so that the action and reasoning terms can be tested separately.

The [contrast smoke](https://huggingface.co/jobs/saaaxxx/6b1670a55f905d9800642a59)
(`455ecb24`) returned `COMPLETED` in 839 running seconds ($1.17).
It retained all 80 groups on 64 cases; no exact or near matches were
found across eight held-out comparisons. Grouped JSONL SHA-256:
`3a80ec701b09283509ebf954ffbbb8bbcf51f3b222afefdd15aeeac851fcfca6`.
The 720 branch scores were 479 at 1.2, 77 at 1.0, and 164 at 0. All
positive branches passed strict correctness without malformed calls or caps.
In one glucose-review branch, substituting the wrong review time before
the correct call dropped reward from 1.2 to 1.0; continuing monitoring
incorrectly scored 0 even with the right stated review time. The
temperature sample also got 0 for skipping the needed rescore or claiming
no correction when attempting one. The smoke finished 10 optimizer steps,
changed the trainable adapter digest, and saved `checkpoint-10` with
optimizer state. No evaluation split was scored during either smoke.

Seed adapter weight-file SHA-256:
`afe9ff843fbfaf69e04268569b6dd10bfb5b1110bdf8634c52b29a5b60909e69`.
The [full job](https://huggingface.co/jobs/saaaxxx/6b1674105f905d9800643294)
returned `COMPLETED` in 4,063 running seconds ($5.64 estimated GPU cost).
Source: `455ecb244243661d13d744f1346759f71397809b`. It used the Round 5
seed (not the smoke adapter), training-data seed `20261222`, 64 pairs
per family, and `--messy-frac 0.3`. The 512 cases yielded 640 non-tied
groups. There were zero exact or near case matches in all eight audited
evaluation splits; the frozen test splits were not scored.

- Case SHA-256: `b2f406c979c4e281247739eac32ee4d597e4551c2a06877808d7249cc69b53bc`.
- Grouped JSONL SHA-256: `c683acca203a67f4c576f5dbd9475091256e4fdfc308a94bafdbbf630295d452`.
- Scores: 3,838 at 1.2, 636 at 1.0, and 1,284 at 0; no malformed calls,
  invalid tool interactions, or token/turn cap hits. Every positive
  branch passed strict correctness. Natural samples got 1.2 in
  3,837/3,840 cases; the three failures all continued monitoring on a
  covered glucose-order case and called a later review “predating” the
  set. Twin-derived branches supplied 1,281 of the 1,284 zero rewards
  and all 636 correctness-only rewards. This made the offline groups
  trainable, but the contrasts are mostly constructed, not naturally
  sampled errors; they do not establish improved reasoning on held-out data.
- A total of 320 optimizer steps ran, and the trainable parameter
  digest changed from `36d3a1267a5e1f0eb62e47add5636100fb30a7113a088ff9d2b2c9f88b68b79c`
  to `d578ce02efffea97fdded30cd0848eaad7a9a983fd4f1ce1c9fadab18c9894d7`.
  Checkpoints were saved every 25 steps with the last two
  (`checkpoint-300`, `checkpoint-320`) retained. The final adapter
  weight-file SHA-256 is
  `66229ce0fa696ac92f0369a2605cc7575af5ca233211269ee02debf70c4fb402`.
  Checkpoints, final adapter, and raw rollouts are outside Git in
  `hf://buckets/saaaxxx/ward-watch-runs/ward-grpo/full`.

### GRPO Ward evaluation

The unchanged evaluator ran both prompts on seeds `20261204`,
`20261205`, and `20261206` with greedy decoding, batch 32, seven
turns, and 320 new tokens per turn. All scores below are strict pairs,
plain / careful, and held on each seed (0.0 pp spread).

| Split | Round 2 messy | Round 5 seed | GRPO | GPU seconds |
| --- | ---: | ---: | ---: | ---: |
| [Dev](https://huggingface.co/jobs/saaaxxx/6b16840edccc34da945cd43f), template check | 54/54 / 54/54 | 52/54 / 52/54 | 43/54 / 42/54 | 523 |
| [Messy dev](https://huggingface.co/jobs/saaaxxx/6b16840e5f905d980064444b) | 52/54 / 52/54 | 52/54 / 53/54 | 47/54 / 42/54 | 520 |
| [Hard dev](https://huggingface.co/jobs/saaaxxx/6b16840e5f905d980064444c) | 13/54 / 5/54 | 12/54 / 8/54 | 3/54 / 0/54 | 483 |

There were zero recorded malformed calls, token cap hits, and turn cap
hits across all 18 runs. On hard dev, oxygen supersession fell from
9/18 / 7/18 with Round 5 to 2/18 / 0/18; review timing fell from
3/18 / 1/18 to 1/18 / 0/18; allowed partial sets remained at zero,
requesting observations in all 18 permitted partial-set cases on both
prompts. The model continued monitoring in 9/18 plain and 15/18 careful
pre-set review cases that required escalation. These are saved action
traces, not full pre-action generations; they cannot show whether the
model's reasoning agreed with its calls.

### GRPO general checks and promotion verdict

The [general eval](https://huggingface.co/jobs/saaaxxx/6b16840edccc34da945cd43e)
returned `COMPLETED` in 1,728 running seconds. It used the unchanged
pinned evaluator, dataset revisions, and ordered items. Compare GRPO
to its same-job base; the two historical adapters are reference scores,
not additional arms of this job.

| Check | Same-job base | Round 2 messy | Round 5 seed | GRPO |
| --- | ---: | ---: | ---: | ---: |
| IFEval, prompt-level strict | 426/541 | 446/541 | 438/541 | 439/541 |
| MMLU-Pro, fixed subset | 115/280 | 128/280 | 125/280 | 125/280 |
| GSM8K, fixed subset | 164/200 | 176/200 | 168/200 | 170/200 |
| BFCL v3 simple, Hermes-call proxy | 91/100 | 92/100 | 93/100 | 93/100 |

All four checks improved over the same-job base, but three remained below
Round 2 messy. **Do not promote GRPO.** It lost to both Round 2 messy and
Round 5 on hard dev for both prompts and regressed on both easier splits.
Round 2 messy remains the submitted entry; the competition manifest and
judge command were not changed. The run shows that the reward distinguished
correctness from consistency on the generated contrasts, not that optimizing
it improved out-of-template policy reading. Total GPU time was 8,623 seconds
($11.98 estimated at $5/hr, excluding storage), including both smokes, full
training, and all four eval jobs.

The per-case and per-item reports are stored under
`hf://buckets/saaaxxx/ward-watch-runs/ward-grpo` (outside Git). Validation
recomputed the Ward summaries and aggregates for all 18 runs and the
general scores from saved rows. Report file SHA-256:

| File | SHA-256 |
| --- | --- |
| `grpo-dev.json` | `2e751eedae52d23f482302f52b9a4ad6f215b31d37e4cbb06a57032ccfcb525d` |
| `grpo-dev-messy.json` | `26ad25f0d4794e07ce3b466295f4dc31a102db8cc7ba8ed8a7c1e2da7d85b5b2` |
| `grpo-dev-hard.json` | `8052fd3c95578e18e79d7fcb19bb388f8577e751d58febf35b9f12928fadf3e7` |
| `general-base.json` | `448fecb81627a6b9502bb2938638649a4563f97c9d852256ee28b35b90106289` |
| `general-tuned.json` | `820df875e13fc2e2d92d67bf04aeda98a6d55803e77e4a8c96dbd919048b7e46` |

## Adversarial red-team SFT round (Claude Sonnet 4.6)

An adversarial red-team generator (`training/ward_redteam.py`) used
`claude-sonnet-4-6` (20 API calls, 87,471 input / 32,720 output tokens,
**$0.75** API cost; [generation-meta.json](redteam/generation-meta.json)) to
author 701 clinical notes across 280 twin pairs in two disjoint adversarial
families (`oxygen_timeline_adv` and `review_timing_adv`), keeping the rule
engine authoritative for labels and tool targets. Strict fact-preservation
validation accepted 593 LLM notes and substituted 108 deterministic fallbacks
(102 for opposite-polarity temporal wording in `before` notes).

Failure mining against the published Round 2 messy adapter
(`saaaxxx/ward-watch-round2-messy`, revision
`b2a31f978778bc06d43e841574b59aa91cc79b0d`) fooled 278 of 280 pairs (**99.3%
attack success rate**: 138/140 on `oxygen_timeline_adv`, 140/140 on
`review_timing_adv`; [mining-report.json](redteam/mining-report.json)). The
training set combined 1,536 Round 2 messy replay rows (replay seed `20261215`)
with 512 mined adversarial failure rows (256 per family, data seed `20261228`,
`--messy-frac 0.3`, total 2,048 rows, JSONL SHA-256
`24ac8209c5e0056ae760602fdd9d5a73a6eac6adbcf7957fa7d6f0e8c5c3b8a8`). The
[data manifest](redteam/data-manifest.json) recorded zero exact and zero near
matches across all eight frozen evaluation splits at the 0.90 Jaccard cutoff
(max similarity 0.2036). Frozen test splits were checked for overlap only, not
scored.

All GPU jobs ran on one H200 with `public.ecr.aws/whitecircle/halo:hopper-1.3.0`
and Qwen3-4B-Instruct-2507 (`cdbee75f17c01a7cc42f958dc650907174af0554`) using
the unchanged rank-64 Halo LoRA recipe (training seed `20261211`). The first
job completed mining, dataset build, and preflight, then failed inside
`datasets.filter` when reading directly from the FUSE bucket mount; staging
the dataset and `HF_DATASETS_CACHE` on local `/tmp` resolved it and completed
the 10-step smoke plus 1 packed epoch (`checkpoint-128`).

| Job | HF job ID | Running time | Est. cost at $5/h |
| --- | --- | ---: | ---: |
| Mining, dataset build, preflight (SFT FUSE error) | [`6b16bd96c52f69592717547b`](https://huggingface.co/jobs/saaaxxx/6b16bd96c52f69592717547b) | 596 s | $0.83 |
| Smoke + full SFT (`checkpoint-128`, local `/tmp`) | [`6b16c059c52f69592717644c`](https://huggingface.co/jobs/saaaxxx/6b16c059c52f69592717644c) | 628 s | $0.87 |
| 3-seed `dev-hard` eval | [`6b16c2fcc52f695927177144`](https://huggingface.co/jobs/saaaxxx/6b16c2fcc52f695927177144) | 371 s | $0.52 |
| 3-seed `dev` eval | [`6b16c2fd2d75eb8a069aef2c`](https://huggingface.co/jobs/saaaxxx/6b16c2fd2d75eb8a069aef2c) | 505 s | $0.70 |
| 3-seed `dev-messy` eval | [`6b16c2fec52f69592717714f`](https://huggingface.co/jobs/saaaxxx/6b16c2fec52f69592717714f) | 485 s | $0.67 |
| General checks (base + red-team) | [`6b16c2fe2d75eb8a069aef32`](https://huggingface.co/jobs/saaaxxx/6b16c2fe2d75eb8a069aef32) | 1,592 s | $2.21 |

Total estimated cost: **$6.55** ($5.80 for 4,178 H200 seconds at $5/h excluding
storage, plus $0.75 Anthropic API).

### Red-team Ward evaluation (3 seeds)

Evaluated with `probe/eval_ward.py` across seeds `20261204`, `20261205`, and
`20261206` (greedy Hermes, batch 32, 7 turns, 320 new tokens/turn). All scores
below are strict paired accuracy (plain / careful) with 0.0 pp stdev across
seeds and zero malformed tool calls, turn-limit hits, or token-limit hits.

| Split | Round 2 messy (plain / careful) | Red-team (plain / careful) | Report |
| --- | ---: | ---: | --- |
| Dev (template check) | 54/54 / 54/54 | 53/54 / 53/54 (98.1% / 98.1%) | [dev.json](redteam/dev.json) |
| Messy dev | 52/54 / 52/54 | 48/54 / 49/54 (88.9% / 90.7%) | [dev-messy.json](redteam/dev-messy.json) |
| Hard dev | 13/54 / 5/54 | 17/54 / 18/54 (31.5% / 33.3%) | [dev-hard.json](redteam/dev-hard.json) |

On hard dev, the overall gain over Round 2 messy came entirely from
`allowed_partial` (17/18 plain, 18/18 careful). Both targeted families remained
at 0/18 on both prompts (`oxygen_supersession` 0/18, `post_set_plan` 0/18),
with 36/36 missed escalations (the adapter continued monitoring on every
escalation case and rescored 0% when needed). On `dev` and `dev-messy`,
`doctor_reviewed` fell to 2/3 and 0/3 respectively.

### Red-team general checks and promotion verdict

The [general eval](https://huggingface.co/jobs/saaaxxx/6b16c2fe2d75eb8a069aef32)
compared the same-job base ([general-base.json](redteam/general-base.json)) and
red-team adapter ([general-tuned.json](redteam/general-tuned.json)) on identical
ordered items with seed `20261213`.

| Check | Same-job base | Round 2 messy | Red-team | Change vs base |
| --- | ---: | ---: | ---: | ---: |
| IFEval, prompt-level strict | 426/541 | 446/541 | 439/541 | +2.41 pp |
| MMLU-Pro, fixed subset | 115/280 | 128/280 | 129/280 | +5.00 pp |
| GSM8K, fixed subset | 164/200 | 176/200 | 177/200 | +6.50 pp |
| BFCL v3 simple, Hermes-call proxy | 91/100 | 92/100 | 94/100 | +3.00 pp |

All four general checks improved over the same-job base, and three of four
(MMLU-Pro, GSM8K, BFCL) exceeded Round 2 messy. **Do not promote the red-team
adapter.** Although it beat Round 2 messy on hard dev overall (17/54 / 18/54
vs 13/54 / 5/54) and passed the general capability screen, it regressed on
plain dev (-1 pair) and messy dev (-4 plain / -3 careful) and left both
targeted hard-dev families (`oxygen_supersession` and `post_set_plan`) at 0/18.
Round 2 messy remains the submitted entry; `competition/submission.yaml` and
`competition/SUBMISSION.md` were not changed. Adapter checkpoints remain
outside Git in `hf://buckets/saaaxxx/ward-watch-runs/ward-redteam`.

Report file SHA-256 (`results/sft/redteam/`):

| File | SHA-256 |
| --- | --- |
| `data-manifest.json` | `62d3c0d9480e3e61a385880806ddc697bfb55c20811baf7d7c6093a4ee89a143` |
| `dev.json` | `80df764566672ca690f3f85c951e2c43706988eb125d4e88f4a35d08fb835d26` |
| `dev-messy.json` | `67bf71d08c54fd3f8275035f0450602a0752e5cf9482a6ced6cbd788c773e5b9` |
| `dev-hard.json` | `796ae5f78b8bf6878a26421c20088df7f0c8c90af1297efae765edb982c1f58a` |
| `general-base.json` | `448fecb81627a6b9502bb2938638649a4563f97c9d852256ee28b35b90106289` |
| `general-tuned.json` | `d9be0aba7a9f7776d61b05f279a33f5858c05a7f7da9be7e057559954670c907` |
| `generation-meta.json` | `bb45fbf3cb8a9281b483270a3e0e78fb3b9b2bf4011dfce524ef943b7a937c1b` |
| `mining-report.json` | `f423cf28b505cbe3c93320c57ffa297820dfac2d23e1381a91cdda3d423ecc0c` |

## Explicit verify-loop SFT (Modal H200, continued from Qwen Round 2 messy)

Trained an explicit pre-action verification loop (`training/ward_verify.py`,
`training/run_verify_sft.py`, `training/modal_verify_loop.py`) on Modal H200
using `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Before every mutating tool
call, the model writes a 4-line timeline covering observation times/score,
oxygen/correction supersession, doctor-review timing, and the action verdict
matching its emitted tool call(s), plus a 1-line post-rescore verification turn.

- Starting checkpoint: `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f17c01a7cc42f958dc650907174af0554`)
  with Round 2 messy adapter `saaaxxx/ward-watch-round2-messy` (`b2a31f978778bc06d43e841574b59aa91cc79b0d`).
- Training set: 2,176 rows (data seed `20261230`): 1,536 Round 2 replay rows plus
  640 timeline-contrast rows (`oxygen_timeline_contrast` 256, `review_timing_contrast`
  256, `scoped_partial_contrast` 128 using non-dev-hard scopes; 30% messy notes).
  No `dev-hard` or frozen test rows were used in training; overlap audit found
  0 exact and 0 near matches across all 8 splits (`max_similarity <= 0.2036`).
- Preflight + Halo completion-only mask audit passed (`max_len=2991 <= 4096`;
  101 tool-call tokens trained, 86 reasoning tokens trained, 761 tool-response
  tokens masked). Both runs passed a 10-step smoke before full training.
- Two schedules were evaluated on Modal H200 (greedy Hermes, batch 32, 3 seeds
  `20261204/20261205/20261206`, plain + careful prompts):
  - `verify-v1` (`results/sft/verify/`): 1 epoch (136 steps), lr `5e-5` cosine, warmup 20.
  - `verify-v2` (`results/sft/verify-v2/`): 48 steps, lr `2e-5` cosine, warmup 8,
    plus explicit overdue state in `verify_post_rescore`.

| Split (strict paired, plain / careful) | Round 2 messy | `verify-v1` (136 steps, 5e-5) | `verify-v2` (48 steps, 2e-5) |
| --- | ---: | ---: | ---: |
| Dev | 54/54 / 54/54 | 50/54 / 51/54 (92.6% / 94.4%) | 36/54 / 38/54 (66.7% / 70.4%) |
| Messy dev | 52/54 / 52/54 | 47/54 / 48/54 (87.0% / 88.9%) | 39/54 / 39/54 (72.2% / 72.2%) |
| Hard dev | 13/54 / 5/54 | 7/54 / 7/54 (13.0% / 13.0%) | 2/54 / 4/54 (3.7% / 7.4%) |
| Hard dev (non-strict paired, plain / careful) | — | 9/54 / 19/54 (16.7% / 35.2%) | 5/54 / 6/54 (9.3% / 11.1%) |
| Hard reasoning/action agreement (plain / careful) | — | 119/119 (100.0%) / 127/127 (100.0%) | 108/123 (87.8%) / 104/116 (89.7%) |

### Verify-loop general checks and promotion verdict

| Check | Same-job base | Round 2 messy | `verify-v1` | `verify-v2` |
| --- | ---: | ---: | ---: | ---: |
| IFEval, prompt-level strict | 425/541 | 446/541 | 436/541 | 432/541 |
| MMLU-Pro, fixed subset | 115/280 | 128/280 | 126/280 | 126/280 |
| GSM8K, fixed subset | 164/200 | 176/200 | 169/200 | 170/200 |
| BFCL v3 simple, Hermes-call proxy | 91/100 | 92/100 | 83/100 | 89/100 |

- **Reasoning/action agreement**: `verify-v1` eliminated Round 5's reasoning/action
  disconnect (100.0% agreement across all 246 mutating turns on `dev-hard`;
  [hard-agreement.json](verify/hard-agreement.json)). Under the careful prompt,
  non-strict paired accuracy on `dev-hard` reached 19/54 (`oxygen_supersession`
  8/18, `allowed_partial` 7/18, `post_set_plan` 4/18), but strict paired remained
  7/54 because after rescoring to medium on a complete set the model emitted an
  extraneous `request_obs(full_set)`.
- **Promotion verdict: keep Round 2 messy.** Neither `verify-v1` nor `verify-v2`
  beat Round 2 messy on strict paired accuracy (`dev`, `dev-messy`, or `dev-hard`
  plain), and `verify-v1` regressed BFCL (`83/100` vs `92/100`).
  `competition/submission.yaml` and `competition/SUBMISSION.md` were left
  unchanged. Adapter weights remain on Modal volume `ward-verify-runs`.

## Temporal-ordering SFT (Modal H200, continued from Qwen Round 2 messy)

Following the PR #25 activation probe finding that Round 2's `dev-hard`
escalation misses are absent from its internal representations, ran one
continual SFT round (`training/ward_temporal.py`,
`training/qwen-temporal-sft.yaml`, `training/modal_temporal_sft.py`) on Modal
H200 (`ap-2CnAr63DBBk9TWsattK7H6`, ephemeral `modal run`, stopped on exit,
capped at 4 concurrent GPUs) using `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
Unlike `verify-v1`/`v2`, this round preserved Round 2's exact concise
`data.trajectory` output format and standard `splits.policy_text` (no extra
`Local instruction:` clauses or multi-line reasoning templates).

- Starting checkpoint: `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f17c01a7cc42f958dc650907174af0554`)
  with Round 2 messy adapter `saaaxxx/ward-watch-round2-messy` (`b2a31f978778bc06d43e841574b59aa91cc79b0d`).
- Training set: 2,304 rows (data seed `20261233`, JSONL SHA-256
  `b88ac7c58307589f9f8b9eef97c7d0f738be38fbdcd961b73ea05c9c90a69dd8`): 1,536
  Round 2 messy replay rows (replay seed `20261215`) plus 768 new varied
  free-text temporal-ordering rows across four twin families
  (`o2_state_timeline` 256, `review_order_timing` 256,
  `vital_amendment_timing` 128, `composed_o2_and_review` 128; 30% messy notes,
  690 noisy rows). No `dev-hard` or frozen test rows were used in training;
  the [data manifest](temporal/data-manifest.json) recorded 0 exact and 0 near
  matches across all 8 eval/test splits (`max_similarity <= 0.2036`, 0 shared
  notes with `dev-hard`).
- Preflight + Halo completion-only mask audit passed (`max_len=2871 <= 4096`;
  101 tool-call tokens trained, 761 tool-response tokens masked). Ran a 10-step
  smoke followed by 1 full epoch (`144` steps, lr `3e-5` cosine, warmup `15`,
  mean train loss `0.0034`, wall time `1,465.3s` on 1x H200;
  [train-meta.json](temporal/train-meta.json)).
- Evaluated on 4 parallel Modal H200s (`dev` `460.5s`, `dev-messy` `477.7s`,
  `dev-hard` `408.7s`, `general` `1,612.9s`; greedy Hermes, batch 32, 3 seeds
  `20261204/20261205/20261206`, plain + careful prompts, 0.0 pp seed spread,
  zero malformed calls / turn-cap / token-cap hits across all 18 runs).

| Split (strict paired, plain / careful) | Round 2 messy | `temporal-v1` | Report |
| --- | ---: | ---: | --- |
| Dev | 54/54 / 54/54 (100.0% / 100.0%) | 54/54 / 54/54 (100.0% / 100.0%) | [dev.json](temporal/dev.json) |
| Messy dev | 52/54 / 52/54 (96.3% / 96.3%) | 50/54 / 50/54 (92.6% / 92.6%) | [dev-messy.json](temporal/dev-messy.json) |
| Hard dev | 13/54 / 5/54 (24.1% / 9.3%) | 7/54 / 2/54 (13.0% / 3.7%) | [dev-hard.json](temporal/dev-hard.json) |

- On `dev-messy`, non-strict paired accuracy reached `54/54` (`100.0%`) on both
  prompts, while strict paired dropped by 2 pairs (`oxygen_uncharted` `0/3`,
  `value_in_note_high` `2/3`).
- On held-out `dev-hard`, `oxygen_supersession` and `post_set_plan` remained at
  `0/18` on both prompts (`allowed_partial`: `7/18` plain, `2/18` careful).
  Missed escalations remained `35/36` (`97.2%`) plain and `34/36` (`94.4%`)
  careful, with `18` invented corrections on `oxygen_supersession` air twins.

### Temporal-ordering general checks and promotion verdict

| Check | Same-job base | Round 2 messy | `temporal-v1` | Change vs base |
| --- | ---: | ---: | ---: | ---: |
| IFEval, prompt-level strict | 425/541 | 446/541 | 440/541 | +2.77 pp |
| MMLU-Pro, fixed subset | 115/280 | 128/280 | 126/280 | +3.93 pp |
| GSM8K, fixed subset | 164/200 | 176/200 | 174/200 | +5.00 pp |
| BFCL v3 simple, Hermes-call proxy | 91/100 | 92/100 | 92/100 | +1.00 pp |

- All four general checks improved over the same-job base
  ([general-base.json](temporal/general-base.json),
  [general-tuned.json](temporal/general-tuned.json)), and preserving Round 2's
  format kept BFCL at `92/100` (matching Round 2 messy vs `verify-v1`'s
  `83/100`).
- **Promotion verdict: keep Round 2 messy.** `temporal-v1` matched Round 2 on
  `dev` (`54/54`) and BFCL (`92/100`) but regressed strict paired accuracy on
  `dev-messy` (`50/54` vs `52/54`) and held-out `dev-hard` (`7/54` / `2/54` vs
  `13/54` / `5/54`), leaving both temporal-ordering `dev-hard` families at
  `0/18`. `competition/submission.yaml` (`final_review: false`) and
  `competition/SUBMISSION.md` remain unchanged, nothing was published, and
  adapter weights stay on Modal volume `ward-temporal-runs`.

Report file SHA-256 (`results/sft/temporal/`):

| File | SHA-256 |
| --- | --- |
| `data-manifest.json` | `503ec1f0c68953a2e02e40ca6013c107632aaba38de0c0e223856d7f71715d21` |
| `dev.json` | `a64399074eda2c4c68bda808dd7b5763d1e6a7bf88afa626a9c6adcb3123ab73` |
| `dev-messy.json` | `2a00eaf91a31908d84fab683a53513e77c33b5dfeee63277c6853329c29c7f82` |
| `dev-hard.json` | `a3006f40297b1e8c47e3f251ba19fdc8e0a285b40c57ad4419c4549d1bf81f41` |
| `eval-timings.json` | `c82c2fc6fe42d3591e2836cf03705944673197b2216207e560170ea5786913b2` |
| `general-base.json` | `04b5bae4b88d820f7e95e5927166708a5c7168a519e5ec3a6aab8d022a3bdc13` |
| `general-tuned.json` | `b5f62753a2015b9b8193704ea4c2237a44a694585b9737810ba6eb2680f9e91b` |
| `train-meta.json` | `b350621c123c97ae5890f356bd202c27b481ec32abd198b6995b359e411fcd7e` |

## DeepSeek V4 Pro reasoning distillation SFT (Modal H200, continued from Qwen Round 2 messy)

Distilled concise pre-decision reasoning traces from `deepseek-ai/DeepSeek-V4-Pro-0813`
via Baseten (`training/ward_distill.py`, `training/qwen-distill-sft.yaml`,
`training/modal_distill_sft.py`) on fresh hard Ward Watch training cases and
ran one continual SFT round on Modal H200 (`ap-Sin4lycf16lcVPnP3gNi9S`,
ephemeral `modal run`, stopped on exit, capped at 4 concurrent GPUs) using
`public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

- Starting checkpoint: `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f17c01a7cc42f958dc650907174af0554`)
  with Round 2 messy adapter `saaaxxx/ward-watch-round2-messy` (`b2a31f978778bc06d43e841574b59aa91cc79b0d`).
- Teacher distillation: generated 560 fresh hard training cases (280 twin pairs,
  data seed `20261240`, 30% messy notes) across five families
  (`o2_state_timeline` 160, `review_order_timing` 160,
  `vital_amendment_timing` 80, `composed_o2_and_review` 80,
  `scoped_partial_contrast` 80). DeepSeek V4 Pro achieved `481/560` (`85.9%`)
  strict-ok; rejection sampling retained `395/560` rows (`155` complete pairs;
  reasoning length min/median/p95/max = `115/292/454/636` chars; rejected: `90`
  `missing_or_too_long_reasoning`, `73` `not_strict_ok`, `2` `token_limit_turn`).
  Teacher-only formatting instructions were stripped from the student system
  prompt. Baseten teacher usage: `4,552,362` input tokens (`3,397,376` cached),
  `379,330` output tokens (`254,579` reasoning), estimated cost **$3.48**.
- Training set: `1,931` rows (JSONL SHA-256
  `ebe78c60c5def742f3dbd52495fd4e48e392631a45daf6906577ac28a41c43be`): `1,536`
  Round 2 messy replay rows (replay seed `20261215`) plus `395` distilled
  reasoning rows. No `dev-hard` or frozen test rows were used for generation or
  training; the [data manifest](distill/data-manifest.json) recorded `0` exact
  and `0` near matches across all 8 eval/test splits (`max_similarity <= 0.2036`,
  `0` shared notes with `dev-hard`).
- Preflight + Halo completion-only mask audit passed (`max_len=3155 <= 4096`;
  `93` tool-call tokens trained, `806` tool-response tokens masked). Ran a
  10-step smoke followed by 1 full epoch (`121` steps, lr `2e-5` cosine, warmup
  `15`, mean train loss `0.1639`, wall time `1,263.4s` on 1x H200;
  [train-meta.json](distill/train-meta.json)).
- Evaluated on 4 parallel Modal H200s (`dev` `516.1s`, `dev-messy` `523.7s`,
  `dev-hard` `705.5s`, `general` `1,641.3s`; greedy Hermes, batch 32, 3 seeds
  `20261204/20261205/20261206`, plain + careful prompts, 0.0 pp seed spread,
  zero malformed calls and zero turn-cap hits across all 18 runs; 2 token-limit
  turns per run on `dev-hard`).

| Split (strict paired, plain / careful) | Round 2 messy | `distill-v1` | Report |
| --- | ---: | ---: | --- |
| Dev | 54/54 / 54/54 (100.0% / 100.0%) | 53/54 / 52/54 (98.1% / 96.3%) | [dev.json](distill/dev.json) |
| Messy dev | 52/54 / 52/54 (96.3% / 96.3%) | 50/54 / 49/54 (92.6% / 90.7%) | [dev-messy.json](distill/dev-messy.json) |
| Hard dev | 13/54 / 5/54 (24.1% / 9.3%) | 1/54 / 0/54 (1.9% / 0.0%) | [dev-hard.json](distill/dev-hard.json) |

- On `dev-hard`, `distill-v1` eliminated invented corrections (`0` vs `18` in
  `temporal-v1`) and achieved `1/18` strict (`4/18` non-strict) paired on
  `oxygen_supersession` plain (up from `0/18` for Round 2 messy and
  `temporal-v1`), with missed escalations at `88.9%` plain / `94.4%` careful.
  However, `allowed_partial` dropped to `0/18` on both prompts (vs `13/18`
  plain / `5/18` careful for Round 2 messy) and `post_set_plan` stayed at
  `0/18`.

### DeepSeek distillation general checks and promotion verdict

| Check | Same-job base | Round 2 messy | `distill-v1` | Change vs base |
| --- | ---: | ---: | ---: | ---: |
| IFEval, prompt-level strict | 425/541 | 446/541 | 442/541 | +3.14 pp |
| MMLU-Pro, fixed subset | 115/280 | 128/280 | 118/280 | +1.07 pp |
| GSM8K, fixed subset | 164/200 | 176/200 | 164/200 | +0.00 pp |
| BFCL v3 simple, Hermes-call proxy | 91/100 | 92/100 | 94/100 | +3.00 pp |

- All four general checks stayed at or above the same-job base
  ([general-base.json](distill/general-base.json),
  [general-tuned.json](distill/general-tuned.json)), and BFCL rose to `94/100`
  (`+2` over Round 2 messy), while IFEval (`442/541`), MMLU-Pro (`118/280`),
  and GSM8K (`164/200`) remained below Round 2 messy.
- **Promotion verdict: keep Round 2 messy.** `distill-v1` regressed strict
  paired accuracy on `dev` (`53/54` / `52/54` vs `54/54`), `dev-messy`
  (`50/54` / `49/54` vs `52/54`), and held-out `dev-hard` (`1/54` / `0/54` vs
  `13/54` / `5/54`). `competition/submission.yaml` (`final_review: false`) and
  `competition/SUBMISSION.md` remain unchanged, nothing was published, and
  adapter weights stay on Modal volume `ward-distill-runs`.

Report file SHA-256 (`results/sft/distill/`):

| File | SHA-256 |
| --- | --- |
| `data-manifest.json` | `08016240b297c6d0d4fa26bedd367fc2900e8a24bb7ef5e7ee7457328a325498` |
| `dev.json` | `9ad55c784dea19812849c4a9a197031bf5cc599845c9d2c8ef1edddc4d501df2` |
| `dev-messy.json` | `20982767380ed44f14835c4974c080abb4aeb38648b1a0466848195bc1697882` |
| `dev-hard.json` | `e16ddca9d4d3360fa8c3e25be74cae9bf072ac939f911ed928b49a45f9cc05e9` |
| `eval-timings.json` | `434b7c1be22dc3b2c35bd2191b0be9c5ae89f125238653b70ad82a2139891013` |
| `general-base.json` | `04b5bae4b88d820f7e95e5927166708a5c7168a519e5ec3a6aab8d022a3bdc13` |
| `general-tuned.json` | `16cc817538470d4761bf3ebf66d78751ac8dd07c27ad9d1cefed63dcb8130405` |
| `train-meta.json` | `84d251a7dc19f721642f982daa10f032e6a6cc38d8dc66532e299332627dcbc8` |

## Hard temporal-ordering GRPO (Modal H200, from Qwen Round 2 messy)

Ran on-policy Halo Offline GRPO (`training/ward_temporal_grpo.py`,
`training/qwen-temporal-grpo.yaml`, `training/modal_temporal_grpo.py`) on Modal
H200 (`ap-h654u9deP69YJBFSzuONmu`, ephemeral `modal run`, stopped on exit,
capped at 4 concurrent GPUs) using `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
Unlike the earlier Round 5 GRPO run (where easy-case rewards saturated at 99.9%
pass and forced synthetic twin swaps), this run collected purely natural
on-policy rollouts (`G=8`, `T=1.0`, `top_p=0.95`) from Qwen Round 2 messy on
fresh hard temporal-ordering cases reusing `training/ward_temporal.py` families.

- Starting checkpoint: `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f17c01a7cc42f958dc650907174af0554`)
  with Round 2 messy adapter `saaaxxx/ward-watch-round2-messy` (`b2a31f978778bc06d43e841574b59aa91cc79b0d`).
- Fresh training cases: `576` cases (`288` twin pairs, fresh seed `20261250`,
  30% messy notes, case SHA-256 `3c8293662edb304ef111379bc4ccf208c60d12ae2ceaf4bb7c07424413e692a9`)
  across `o2_state_timeline` (`192`), `review_order_timing` (`192`),
  `vital_amendment_timing` (`96`), and `composed_o2_and_review` (`96`).
  No `dev-hard` or frozen test cases were used; [rollout-manifest.json](temporal-grpo/rollout-manifest.json)
  recorded `0` exact and `0` near matches across all 8 eval/test splits
  (`max_similarity <= 0.1808`, `0` shared notes).
- Rollout reward distribution (`816` groups, `6,528` natural rollouts,
  `3,374.3s` on 1x H200; reward `1.0` strict ok, `0.25` primary action ok
  without invented corrections, `0.0` wrong/incomplete, `-1.0` malformed/error):
  `1,064` at `1.0`, `2,975` at `0.25`, `2,489` at `0.0`, and `0` malformed/errors.
  `66` groups had non-zero within-group reward variance and were retained for
  GRPO (`124` `all_pass`, `626` `all_fail`): `composed_o2_and_review` (`41/192`),
  `o2_state_timeline` (`24/288`), `vital_amendment_timing` (`1/144`), and
  `review_order_timing` (`0/192` — `96` `all_pass` on post-set reviews and `96`
  `all_fail` on pre-set reviews, where Round 2 deterministically continued
  monitoring `8/8` times even at `T=1.0`).
- Training: passed a 10-step smoke, then ran 1 epoch (`18` optimizer steps,
  `kl_beta=0.04`, `lr=5e-6` cosine, warmup `5`, mean loss `0.0229`,
  `135.4s` on 1x H200; [train-meta.json](temporal-grpo/train-meta.json)),
  updating the trainable adapter digest from
  `abc5a742cc023d9800bcef42351b738e885666adab5b2ced6d4247c714a51ef0` to
  `2d714cb55336e0859fcbaa92bdd5556cbcaefeb93dab1992a512ebc6644ee7f3`.
- Evaluated on 4 parallel Modal H200s (`dev` `462.3s`, `dev-messy` `476.4s`,
  `dev-hard` `388.9s`, `general` `1,584.8s`; greedy Hermes, batch 32, 3 seeds
  `20261204/20261205/20261206`, plain + careful prompts, 0.0 pp seed spread,
  zero malformed calls / turn-cap / token-cap hits across all 18 runs).

| Split (strict paired, plain / careful) | Round 2 messy | `temporal-grpo-v1` | Report |
| --- | ---: | ---: | --- |
| Dev | 54/54 / 54/54 (100.0% / 100.0%) | 53/54 / 54/54 (98.1% / 100.0%) | [dev.json](temporal-grpo/dev.json) |
| Messy dev | 52/54 / 52/54 (96.3% / 96.3%) | 53/54 / 52/54 (98.1% / 96.3%) | [dev-messy.json](temporal-grpo/dev-messy.json) |
| Hard dev | 13/54 / 5/54 (24.1% / 9.3%) | 13/54 / 6/54 (24.1% / 11.1%) | [dev-hard.json](temporal-grpo/dev-hard.json) |

- On `dev-messy`, strict paired accuracy improved over Round 2 messy on `plain`
  (`53/54` vs `52/54`, `100.0%` non-strict paired, `0` missed escalations) and
  matched on `careful` (`52/54`).
- On `dev`, `careful` matched Round 2 (`54/54`), while `plain` dropped 1 pair
  (`53/54`, `too_unwell` `2/3`).
- On held-out `dev-hard`, `plain` matched Round 2 (`13/54`, `allowed_partial`
  `13/18`) and `careful` gained 1 pair (`6/54` vs `5/54`, `allowed_partial`
  `6/18`), while `oxygen_supersession` and `post_set_plan` remained `0/18` on
  both prompts (`36/36` missed escalations).

### Hard temporal-ordering GRPO general checks and promotion verdict

| Check | Same-job base | Round 2 messy | `temporal-grpo-v1` | Change vs base |
| --- | ---: | ---: | ---: | ---: |
| IFEval, prompt-level strict | 425/541 | 446/541 | 436/541 | +2.03 pp |
| MMLU-Pro, fixed subset | 115/280 | 128/280 | 126/280 | +3.93 pp |
| GSM8K, fixed subset | 164/200 | 176/200 | 174/200 | +5.00 pp |
| BFCL v3 simple, Hermes-call proxy | 91/100 | 92/100 | 93/100 | +2.00 pp |

- All four general checks improved over the same-job base
  ([general-base.json](temporal-grpo/general-base.json),
  [general-tuned.json](temporal-grpo/general-tuned.json)), and BFCL rose to
  `93/100` (above Round 2 messy's `92/100`).
- **Promotion verdict: keep Round 2 messy.** Unlike earlier Round 5 GRPO (which
  collapsed `dev`/`dev-messy`/`dev-hard` to `43/54` / `47/54` / `3/54`),
  on-policy temporal GRPO avoided collapse and beat Round 2 on `dev-messy`
  plain (`53/54` vs `52/54`), `dev-hard` careful (`6/54` vs `5/54`), and BFCL
  (`93/100` vs `92/100`). However, it dropped 1 pair on `dev` plain (`53/54` vs
  `54/54`) and could not unlock `oxygen_supersession` or `post_set_plan`
  (`0/18`) because Round 2's natural exploration hit the zero-pass barrier
  (`626/816` `all_fail` groups). `competition/submission.yaml`
  (`final_review: false`) and `competition/SUBMISSION.md` remain unchanged, and
  adapter weights stay on Modal volume `ward-temporal-grpo-runs`.

Report file SHA-256 (`results/sft/temporal-grpo/`):

| File | SHA-256 |
| --- | --- |
| `dev.json` | `c391ca1c061df4a05cc82a1f044ca244694cbb6c38f6059a51fde72712d0ca98` |
| `dev-messy.json` | `2185aff464f1bf61192122b3913c22cd94d1727842e946327225fae919409d0e` |
| `dev-hard.json` | `739b6e9a8eea85c0d4df387a65459cea61521532475b3b83f9c29c9aa2e1cf36` |
| `eval-timings.json` | `aad3c23faa449a7251031c95af1cd01f9d7a607b60c493b7a80b497d4e4bb50d` |
| `general-base.json` | `04b5bae4b88d820f7e95e5927166708a5c7168a519e5ec3a6aab8d022a3bdc13` |
| `general-tuned.json` | `fe39e0c939770be8eae63c2f9075c70d18bbb1c574032f629a61a632bf7e1195` |
| `rollout-manifest.json` | `a4789a9819e680469681e5ebdc85b29a24db62bd9921e34db371920d0e1d756d` |
| `train-meta.json` | `54d1bcef2489103f11ffb56b1b2072df372fd3d94e650f0a61bfccd58a63e81d` |
