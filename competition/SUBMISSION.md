# Ward Watch: policy-conditioned observation review with Ministral

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` at `fb3313d2`
- Best-use tracks: none
- Team lead: @CrimsonSithria
- Intended public fork branch: `ft-mistral` (draft; not published)

## Method

Ward Watch tests whether a model can read synthetic notes, charts and local
policies and take exactly the required observation and escalation actions.
This entry applies language-tower LoRA with Halo SFT to the existing Round 2
messy rule-engine trajectories: replay from the original generator plus new
policy and timing variants. Deterministic note noise preserves the gold
actions. Ward Watch renders and scores native Ministral tool calls. The Halo
collator audit verified that tool results are masked and assistant calls
after tool results are trained.

## Results

Strict paired accuracy requires both twins to pass exact tool-action grading.
Across three greedy dev repeats, plain dev improved from 3.7% to 100% and
messy dev from 9.3% to 92.6%. Both arms scored 0% on hard dev. This is
evidence of template learning, not robust transfer.
See the [Ministral run log](../results/ministral/RUN_LOG.md) for settings,
dev results, general screens, costs, and evidence.

## Reproduce

```bash
python -B probe/eval_ward.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --revision fb3313d27dd71163eb24636a1845883489b542f2 --split dev --prompt plain \
  --seed 20261204 20261205 20261206 --output /tmp/ward-ministral-base.json
```

Run on one H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. For the
tuned run, add `--adapter` pointing at the checkpoint and change the output
path. To retrain, regenerate the Round 2 messy mix with
`PYTHONPATH=probe python -m training.ward_round2 --out /tmp/ward-data --messy-frac 0.3`
and run the manifest's training command. This draft does not publish the adapter.

## What it builds on

Halo's SFT runner, the pinned Ministral base, and the team's Ward Watch
generator, data recipe, and evaluator. Final third-party credits await
confirmation from the team lead.

## Limits

This is a synthetic benchmark artifact, not for clinical use. Plain dev
measures template learning; it does not establish transfer to new policies
or clinical settings. The BFCL result is a simple tool-call proxy.

## Acknowledgment

- Rules read and accepted by: @CrimsonSithria, 2026-12-07
