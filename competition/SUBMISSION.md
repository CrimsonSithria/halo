# Ward Watch: policy-conditioned observation review with Ministral

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` at `fb3313d2`
- Best-use tracks: `modal`
- Team lead: @CrimsonSithria
- Branch of the public fork that holds the final code: `ft-ministral`

## Method

Ward Watch tests policy-conditioned tool use: the model follows a written
local policy over messy ward notes, charts and orders, and calls exactly the
observation and escalation actions it requires.
This entry applies language-tower LoRA with Halo SFT to the 1,536 Round 2
messy rule-engine trajectories, plus 384 context-grounded summarization and
extraction examples from Databricks Dolly 15k. Deterministic note noise
preserves the gold actions. Ward Watch renders and scores native Ministral
tool calls, and the Halo collator audit verified that tool results are masked
and post-tool assistant calls are trained.

## Results

Strict paired accuracy requires both twins to pass exact tool-action grading.
On the frozen test splits, scored once after the entry was locked (plain
prompt, three seeds):

| Split | Base | `dolly-v1` |
| --- | ---: | ---: |
| test-fresh | 5.6% | 98.1% |
| test-hospitals | 14.8% | 98.1% |
| test-situations (6 pairs) | 4/6 | 5/6 |
| test-messy | 13.0% | 100.0% |

DeepSeek-V4-Pro scores 79.6%, 77.8%, 4/6 and 77.8% on the same splits. The
runs, 95% intervals and careful-prompt rows are in `results/heldout/RUN_LOG.md`
on this branch. Dev shares templates with the training generator and
measures template learning.
Across three greedy dev repeats with 0.00 spread, the `dolly-v1` adapter
improved plain dev from 3.7% to 100.0% (careful 11.1% to 100.0%), messy dev
from 9.3% to 98.1% (53/54 pairs), and hard dev from 0.0% to 33.3% (18/54
pairs), clearing the 30-point transfer gate. All 18 hard-dev passes came from
`allowed_partial` (18/18), while `oxygen_supersession` and `post_set_plan`
remained at 0/18.

Round 1 dropped MMLU-Pro by 3.93 pp (131/280 to 120/280), and three HF Jobs
retention ablations (`lr3e5`, `r16`, `lr1e5`) failed to recover all four
screens while keeping messy dev above 90%. Adding the 384 pinned Dolly rows
with zero lexical overlap against the general screens improved every check
over the same-job base: IFEval strict 299/541 to 307/541, MMLU-Pro subset
131/280 to 134/280, GSM8K subset 118/200 to 147/200, and BFCL v3 simple proxy
86/100 to 94/100.

Compared with my companion `ft-hf` entry on branch `ft-hf` (Qwen3-4B Round 2
messy at 100.0% dev, 96.3% messy dev, 24.1% hard dev BF16 and 13.0% hard dev
in 4-bit `Q4_K_M` CPU) and three frontier cloud models scored via Baseten
Model APIs (`DeepSeek-V4-Pro-0813` 81.5% / 85.2% / 46.3%, `GLM-5.4` 51.9% /
53.7% / 31.5%, and `Nemotron-3-Ultra-550B` 50.0% / 37.0% / 0.0% strict),
Ministral `dolly-v1` leads on messy dev and trails only `DeepSeek-V4-Pro-0813`
on strict hard dev. See the
[retention run log](../results/ministral/RETENTION.md) for settings, dev
results, general screens, costs, and evidence.

## Reproduce

```bash
python -B probe/eval_ward.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --revision fb3313d27dd71163eb24636a1845883489b542f2 --split dev --prompt plain \
  --seed 20261204 20261205 20261206 \
  --adapter saaaxxx/ward-watch-ministral-dolly-v1 \
  --adapter-revision 946094cdb9650c38bdfdc098c619cbe1f0113741 \
  --output /tmp/ward-ministral-tuned.json
```

Run on one H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` without Hub
credentials (4.53 minutes wall time, 54/54 strict paired accuracy across all
three seeds in `ap-lL1MOvalzDGQT7nvNm6gst`). Omit `--adapter` and
`--adapter-revision` for the base model run. The manifest's training command
generates Round 2 messy, adds the pinned Dolly rows, and trains the adapter.
The public adapter is at
[`saaaxxx/ward-watch-ministral-dolly-v1`](https://huggingface.co/saaaxxx/ward-watch-ministral-dolly-v1/tree/946094cdb9650c38bdfdc098c619cbe1f0113741)
and the 1,920-row mixed training dataset is at
[`datasets/saaaxxx/ward-watch-ministral-dolly-v1`](https://huggingface.co/datasets/saaaxxx/ward-watch-ministral-dolly-v1/tree/b338ea617471949d73b8e45d6cdc95bf548d0e73).
The mix ran on Modal using one H200 ($5.08 estimated); the earlier adapter and
retention comparisons used HF Jobs.

## What it builds on

Halo's SFT runner, the pinned Ministral base, and the team's Ward Watch
generator, data recipe, and evaluator. The mix uses
[Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
at `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`, under CC BY-SA 3.0.

## Platforms used

- **Modal**: 1x H200 GPU running `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`ap-qIEkljgXC6iHFZ161qb76q`) with private volume `ward-ministral-retention` for the winning Ministral-3-8B + Databricks Dolly 15k retention SFT run and Ward Watch / general-capability evaluations, plus an unauthenticated public-Hub rerun check (`ap-lL1MOvalzDGQT7nvNm6gst`, 272.1s / 4.53 min).
- **Hugging Face Jobs**: 1x H200 GPU runs for the initial Ministral-3-8B SFT baseline and earlier learning-rate/rank retention sweeps (details and costs in `results/ministral/RETENTION.md`), and the held-out test-split evaluation with credentials removed.

## Limits

This is a synthetic benchmark artifact, not for clinical use. Plain dev
measures template learning, and `dolly-v1` still misses `oxygen_supersession`
and `post_set_plan` under strict grading. The BFCL result is a simple
tool-call proxy.

## Acknowledgment

- Rules read and accepted by: @CrimsonSithria, 2026-12-07
