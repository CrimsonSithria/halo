# Ward Watch: policy-conditioned observation review

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Best-use tracks: `white-circle`, `modal`, `baseten` (Lovable showcase spec prepared at `demo/lovable/`; not yet published)
- Team lead: @CrimsonSithria
- Branch of the public fork that holds the final code: `ft-hf`

## Method

Ward Watch tests policy-conditioned tool use: the model follows a written local policy over messy ward notes, charts and orders, and calls exactly the observation and escalation actions it requires. Cases come in twin pairs that differ in one deciding fact, and a strict pair passes only when both twins get every action and argument right with nothing extra.

I trained a rank-64 LoRA with Halo SFT on 1,536 rule-engine trajectories: replay from the training generator plus policy and timing contrasts, with shorthand, typo and dictation noise on 460 notes. No training row is an exact or near match for any of the eight evaluation splits.

## Results

Strict paired accuracy, plain prompt, greedy decoding; the test splits and dev use three seeds, the other dev splits one:

| Split | Base | Round 2 messy |
| --- | ---: | ---: |
| test-fresh (frozen) | 5.6% | 98.1% |
| test-hospitals (frozen) | 0.0% | 90.7% |
| test-situations (frozen, 6 pairs) | 0/6 | 5/6 |
| test-messy (frozen) | 5.6% | 98.1% |
| dev | 1.9% | 100.0% |
| dev-messy | 1.9% | 96.3% |
| dev-paraphrased (GLM-5.4 rewrites) | 0.0% | 94.4% |
| dev-hard (three unseen rules) | 0.0% | 24.1% |

The frozen test splits were scored once, after the entry was locked, in Hugging Face Jobs with credentials removed. DeepSeek-V4-Pro scores 79.6%, 77.8%, 4/6 and 77.8% on them. Intervals and careful-prompt rows are in `results/heldout/RUN_LOG.md`. Dev shares templates with the training generator and measures template learning. Most of the base's failures are malformed tool calls. All dev-hard passes come from `allowed_partial`; `oxygen_supersession` and `post_set_plan` stay at 0/18.

The [unauthenticated public-image rerun](https://huggingface.co/jobs/saaaxxx/6b15fd9fdccc34da945bf317) scored the base 1/54 and the adapter 54/54 on each dev seed in 3.92 minutes. Against the same-job base, the [general check](https://huggingface.co/jobs/saaaxxx/6b15ffbadccc34da945bfe27) improved all four screens: IFEval strict 425 to 446 of 541, MMLU-Pro subset 115 to 128 of 280, GSM8K subset 164 to 176 of 200, BFCL simple proxy 91 to 92 of 100.

On dev and dev-messy the adapter beats three frontier models on strict accuracy, and so does its 2.3 GiB `Q4_K_M` GGUF on CPU alone: DeepSeek-V4-Pro-0813 scores 81.5% and 85.2%, GLM-5.4 51.9% and 53.7%, Nemotron-3-Ultra-550B 50.0% and 37.0%. On dev-hard DeepSeek leads at 46.3%.

Nine later rounds (more policy mixes, timing-targeted SFT, red-team SFT, verify-loop SFT, distillation and two GRPO runs) failed to beat this adapter and are tabled in the writeup. A linear probe on its activations explains why the timing rules fail: the model's internal state barely separates the twins on them. The companion `ft-mistral` entry is on branch `ft-ministral`.

## Reproduce

On one H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, with no credentials:

```bash
python -B probe/eval_ward.py --split dev --prompt plain --seed 20261204 20261205 20261206 --adapter saaaxxx/ward-watch-round2-messy --adapter-revision b2a31f978778bc06d43e841574b59aa91cc79b0d --output /tmp/ward-round2-tuned.json
```

Drop the adapter flags for the base. Swap `--split` for any split above; `--split test-fresh --data-seed N` generates new cases from any seed. The manifest's `finetune.command` regenerates the data and retrains.

## Platforms used

- **White Circle**: four conduct policies and a `halo-grpo` condition in environment `6bc9a1bc-30ed-4739-98b9-604082c23f7a`, scoring 319 full multi-turn trajectories with `view: full`, and a two-arm Halo Offline GRPO study on that reward (`results/whitecircle/RUN_LOG.md`).
- **Modal**: H200 runs for the verify-loop, temporal, distillation and GRPO rounds, the activation probe and the paraphrase eval; CPU containers for the 4-bit benchmark; a private L4 vLLM endpoint.
- **Baseten**: Model APIs for the frontier baselines on dev ($5.28) and the test splits ($3.45), the paraphrased split ($0.17) and distillation traces ($3.48).
- **Hugging Face Jobs**: H200 runs for the entry's training, the public-image rerun, the general check and the held-out evaluation.

## What it builds on

Halo's SFT runner and the pinned Qwen base. Third-party models used for evaluation or for rounds that were not promoted are listed in the writeup.

## Limits

The adapter misses superseding readings and doctor reviews that predate the triggering observations, and the 4-bit build loses 11 points on dev-hard. Ward Watch is a synthetic benchmark, not a clinical tool.

## Acknowledgment

- Rules read and accepted by: @CrimsonSithria, 2026-12-07
