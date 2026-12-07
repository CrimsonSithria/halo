# Ward Watch: policy-conditioned observation review

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Best-use tracks: none
- Team lead: @CrimsonSithria
- Intended public fork branch: `work` (not yet published)

## Method

Ward Watch tests whether a model can read synthetic notes, charts and local
policies and take exactly the required observation and escalation actions.
We trained a LoRA adapter with Halo SFT on paired rule-engine trajectories:
replay from the original generator plus new policy and timing variants.
Deterministic note perturbations add shorthand, typos and dictation noise
without changing gold actions. Training and eval splits were audited for overlap.

## Results

Strict paired accuracy requires both twins to pass exact tool-action grading.
In the [public-image judge check](https://huggingface.co/jobs/saaaxxx/6b15fd9fdccc34da945bf317),
the base passed 1/54 and the adapter passed 54/54 on each of three plain dev
repeats. Ordinary dev measures template learning, not generalization. Round 2 messy
passed 52/54 messy-dev pairs under either prompt, but hard dev was only 13/54
plain and 5/54 careful. Rounds 3 and 4 scored lower on both hard-dev prompts.
Round 5 improved correction and timing pairs but lost the partial-set gains:
it scored 12/54 plain and 8/54 careful. Round 2 messy remains the fallback.
The [fallback's general check](https://huggingface.co/jobs/saaaxxx/6b15ffbadccc34da945bfe27)
improved on the same-job base for IFEval strict (425/541 → 446/541),
MMLU-Pro subset (115/280 → 128/280), GSM8K subset (164/200 → 176/200), and
the BFCL simple tool-call proxy (91/100 → 92/100). The
[run log](../results/sft/RUN_LOG.md) records settings and evidence.

## Reproduce

```bash
python -B probe/eval_ward.py --split dev --prompt plain --seed 20261204 20261205 20261206 --adapter saaaxxx/ward-watch-round2-messy --adapter-revision b2a31f978778bc06d43e841574b59aa91cc79b0d --output /tmp/ward-round2-tuned.json
```

Run on one H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; measured
tuned runtime was 3.92 minutes. No credentials, installation, or uploads are needed.
For the base, run the same evaluator without the adapter flags. For retraining,
regenerate the Round 2 messy mix at `/tmp/ward-round2-data` with
`PYTHONPATH=probe python -m training.ward_round2 --out /tmp/ward-round2-data --messy-frac 0.3`
and run the manifest's training command.

## What it builds on

Halo's SFT runner and the pinned Qwen base. Final third-party credits await
confirmation from the team lead.

## Limits

The adapter still misses superseding readings and reviews that predate the
triggering observation set. It is a synthetic benchmark artifact, not for
clinical use.

## Acknowledgment

- Rules read and accepted by: @CrimsonSithria, 2026-12-07
