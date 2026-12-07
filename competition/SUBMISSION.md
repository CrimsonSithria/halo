# Ward Watch: policy-conditioned observation review with Ministral

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` at `fb3313d2`
- Best-use tracks: `modal`
- Team lead: @CrimsonSithria
- Intended public fork branch: `ft-mistral` (draft; not published)

## Method

Ward Watch tests whether a model can read synthetic notes, charts and local
policies and take exactly the required observation and escalation actions.
This entry applies language-tower LoRA with Halo SFT to the existing Round 2
messy rule-engine trajectories, plus context-grounded summarization and
extraction examples from Databricks Dolly 15k. Deterministic note noise
preserves the gold actions. Ward Watch renders and scores native Ministral tool calls. The Halo
collator audit verified that tool results are masked and assistant calls
after tool results are trained.

## Results

Strict paired accuracy requires both twins to pass exact tool-action grading.
Across three greedy dev repeats, plain dev improved from 3.7% to 100% and
messy dev from 9.3% to 98.1%. Hard dev improved from 0% to 33.3%.
See the [retention run log](../results/ministral/RETENTION.md) for settings,
dev results, general screens, costs, and evidence.

## Reproduce

```bash
python -B probe/eval_ward.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --revision fb3313d27dd71163eb24636a1845883489b542f2 --split dev --prompt plain \
  --seed 20261204 20261205 20261206 --output /tmp/ward-ministral-base.json
```

Run on one H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. For the
tuned run, add `--adapter` pointing at the checkpoint and change the output
path. The manifest's training command generates Round 2 messy, adds the
pinned Dolly rows, and trains the adapter. The mix ran on Modal using
one H200; the earlier adapter and retention comparisons used HF Jobs.
This draft does not publish the adapter or the mixed dataset.

## What it builds on

Halo's SFT runner, the pinned Ministral base, and the team's Ward Watch
generator, data recipe, and evaluator. The mix uses
[Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
at `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`, under CC BY-SA 3.0.
Final third-party credits await
confirmation from the team lead.

## Platforms used

- **Modal**: 1x H200 GPU running `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`ap-qIEkljgXC6iHFZ161qb76q`) with private volume `ward-ministral-retention` for the winning Ministral-3-8B + Databricks Dolly 15k retention SFT run and Ward Watch / general-capability evaluations.
- **Hugging Face Jobs**: 1x H200 GPU runs for the initial Ministral-3-8B SFT baseline and earlier learning-rate/rank retention sweeps (details and costs in `results/ministral/RETENTION.md`).

## Limits

This is a synthetic benchmark artifact, not for clinical use. Plain dev
measures template learning; it does not establish transfer to new policies
or clinical settings. The BFCL result is a simple tool-call proxy.

## Acknowledgment

- Rules read and accepted by: @CrimsonSithria, 2026-12-07
