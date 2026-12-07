# Ward Watch: policy-conditioned observation review

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Best-use tracks: `white-circle`, `modal`, `baseten` (Lovable showcase spec prepared at `demo/lovable/`; not yet published)
- Team lead: @CrimsonSithria
- Branch of the public fork that holds the final code: `work`

## Method

Ward Watch tests whether a model can read synthetic notes, charts and local
policies and take exactly the required observation and escalation actions.
We trained a rank-64 LoRA adapter with Halo SFT on 1,536 paired rule-engine
trajectories: replay from the original generator plus policy and timing
variants. Deterministic note perturbations add shorthand, typos and dictation
noise on 460 rows without changing gold actions. Training and eval splits were
audited for overlap, with zero exact or near matches across eight splits.

## Results

Strict paired accuracy requires both twins to pass exact tool-action grading.
In the [public-image judge check](https://huggingface.co/jobs/saaaxxx/6b15fd9fdccc34da945bf317),
the base passed 1/54 and the Round 2 messy adapter passed 54/54 on each of
three plain dev repeats. Ordinary dev measures template learning rather than
generalization. Round 2 messy passed 52/54 messy-dev pairs under either prompt,
and 13/54 plain and 5/54 careful on hard dev, all from `allowed_partial`.

Later Qwen3-4B experiments did not beat Round 2 messy overall:

- Rounds 3, 4 and 5 scored 1/54, 0/54 and 12/54 plain on hard dev, and offline
  GRPO from Round 5 dropped to 3/54 plain and 0/54 careful.
- Adversarial red-team SFT using `claude-sonnet-4-6` on 2,048 rows (99.3%
  mining ASR) raised hard dev to 17/54 plain and 18/54 careful, all from
  `allowed_partial`, while leaving both targeted families at 0/18 and
  regressing ordinary dev to 53/54 and messy dev to 48/54 plain and 49/54
  careful.
- Explicit verify-loop SFT on Modal H200 reached 100.0% reasoning-to-action
  agreement across 246 hard-dev turns in `verify-v1` (136 steps) and 19/54
  non-strict paired accuracy under the careful prompt (`oxygen_supersession`
  8/18, `allowed_partial` 7/18, `post_set_plan` 4/18). Strict paired accuracy
  stayed at 7/54 because of extra `request_obs(full_set)` calls, and BFCL
  dropped to 83/100; the 48-step `verify-v2` run scored lower on Ward and
  89/100 on BFCL.

Round 2 messy remains the locked `ft-hf` entry. Its
[general check](https://huggingface.co/jobs/saaaxxx/6b15ffbadccc34da945bfe27)
improved over the same-job base on all four fixed screens: IFEval strict
425/541 to 446/541, MMLU-Pro subset 115/280 to 128/280, GSM8K subset 164/200
to 176/200, and the BFCL simple tool-call proxy 91/100 to 92/100.

Quantized to 4-bit `Q4_K_M` GGUF at 2,381.6 MiB on disk and 4.71 GiB peak RSS
(13.92 to 18.54 tok/s on 16 CPU threads with `llama.cpp -ngl 0`), Round 2 messy
kept 100.0% strict paired on `dev` and 96.3% on `dev-messy`, and scored 13.0%
on `dev-hard`. On `dev` and `dev-messy`, both BF16 and 4-bit CPU Qwen3-4B beat
three frontier cloud models scored via Baseten Model APIs at $5.28 total:
`DeepSeek-V4-Pro-0813` at 81.5% / 85.2% / 46.3% strict across `dev` /
`dev-messy` / `dev-hard`, `GLM-5.4` at 51.9% / 53.7% / 31.5%, and
`Nemotron-3-Ultra-550B` at 50.0% / 37.0% / 0.0%. A private Modal L4 vLLM
endpoint serves the adapter for demo testing.

Our companion `ft-mistral` entry on branch `ft-mistral` trained
`Ministral-3-8B-Instruct-2512-BF16` with 384 Databricks Dolly 15k rows on Modal
H200, reaching 100.0% plain dev, 98.1% messy dev, and 33.3% strict hard dev
(18/54, all `allowed_partial`), while improving all four general screens. Full
provenance lives in [results/sft/RUN_LOG.md](../results/sft/RUN_LOG.md) and
[results/frontier/RUN_LOG.md](../results/frontier/RUN_LOG.md).

## Reproduce

```bash
python -B probe/eval_ward.py --split dev --prompt plain --seed 20261204 20261205 20261206 --adapter saaaxxx/ward-watch-round2-messy --adapter-revision b2a31f978778bc06d43e841574b59aa91cc79b0d --output /tmp/ward-round2-tuned.json
```

Run on one H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; measured
tuned runtime was 3.92 minutes. No credentials, installation, or uploads are
needed. For the base, run the same evaluator without the adapter flags. For
retraining, run the manifest's `finetune.command`, which generates the Round 2
messy mix at `/tmp/ward-round2-data` and launches Halo SFT.

## Platforms used

- **White Circle**: 4 Ward Watch conduct policies (`ward-unverified-chart-skim`, `ward-unsupported-rescore`, `ward-missing-obs-ignored`, `ward-clinical-advice`) and `halo-grpo` condition in environment `6bc9a1bc-30ed-4739-98b9-604082c23f7a`. Scored 319 full multi-turn tool-use trajectories (`view: full`) across 80 fresh zero-overlap cases for a deterministic precision/recall audit (`100%` recall / `93.9%` F1 on chart skimming) and a controlled 2-arm Halo Offline GRPO experiment on Modal H200 (`results/whitecircle/RUN_LOG.md`).
- **Modal**: 1x H200 GPU (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) for verify-loop SFT ablations, 2-arm White Circle Offline GRPO (`training/modal_whitecircle_rl.py`), and `dev-paraphrased` evaluation (`probe/modal_eval_paraphrased.py`); 16-vCPU containers for 4-bit `Q4_K_M` `llama.cpp` edge benchmarks (`results/edge/`); and a private L4 vLLM demo endpoint (`deploy/modal_ward_watch_4b.py`).
- **Baseten**: Model API frontier baseline evaluations (`DeepSeek-V4-Pro-0813`, `GLM-5.4`, `Nemotron-3-Ultra-550B` across 972 cases, `$5.28` total; `results/frontier/RUN_LOG.md`) plus generating the fact-verified `dev-paraphrased` generalization split (`zai-org/GLM-5.4`, 1,312/1,414 notes paraphrased at `0.579` mean Jaccard distance, `$0.17`; Round 2 SFT retained `94.4%` strict paired vs `0.0%` base, `results/baseten/RUN_LOG.md`).
- **Hugging Face Jobs**: 1x H200 GPU runs for the locked Round 2 messy training, public-image judge check (`6b15fd9fdccc34da945bf317`), and general-capability evaluation (`6b15ffbadccc34da945bfe27`).

## What it builds on

Halo's SFT runner, the pinned Qwen base, White Circle `view: full` policy APIs, Baseten Model APIs for frontier and paraphrase evaluations, Modal for verify-loop/GRPO training, CPU benchmarking and private demo serving, and Anthropic's `claude-sonnet-4-6` for the unpromoted red-team round.
Final third-party credits await confirmation from the team lead.

## Limits

The adapter still misses superseding readings and reviews that predate the
triggering observation set, and `Q4_K_M` quantization loses 11.1 pp on hard dev
relative to BF16. It is a synthetic benchmark artifact, not for clinical use.

## Acknowledgment

- Rules read and accepted by: @CrimsonSithria, 2026-12-07
