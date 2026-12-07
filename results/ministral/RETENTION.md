# Ministral: capability retention after Ward Watch SFT

The [first Ministral run](RUN_LOG.md) improved plain and messy dev but
lost 11 correct answers on the 280-item MMLU-Pro subset. These experiments
retrain from the same frozen base, not from the first adapter. They introduce
no new training data and make no decisions from frozen Ward test splits.

## Recipe and comparison

- Base model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` at
  `fb3313d27dd71163eb24636a1845883489b542f2`.
- Source: the original [run's](RUN_LOG.md#cpu-gates-and-launch) private
  `35605763/source.tar.gz`, SHA-256
  `32c4e0ff39de33378cf664d83957d0e66ee00b69b509726077f22b757a262ceb`.
  Branch base: `9b486edaf206060df295f111f782b700a79d56a6`.
- Training data: [Round 2 messy](data-manifest.json), generated with
  `PYTHONPATH=probe python -m training.ward_round2 --out /tmp/ward-data --messy-frac 0.3`.
  The data seed, recipe, training seed, tool template, batch settings
  and 96 optimizer steps are unchanged.
- `lr3e5`: lower peak learning rate from `1e-4` to `3e-5`.
- `r16`: lower LoRA rank from 64 to 16; change alpha from 128 to 32 to
  keep alpha/rank at 2. Peak learning rate remains `1e-4`.
- Select a replacement only if every general check is at least as high
  as its base count and both plain and messy strict paired accuracy stay
  high (at least 90%). Hard dev is reported separately; it is not a test split.

Training used `python training/run_sft.py --data /tmp/ward-data --config
"$root/variant.yaml" --output "$root/full"` with the indicated override(s)
applied to `training/ministral-sft.yaml`. The job image is
`public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H200 at $5/hour;
adapters and resolved configs stay in the private bucket under
`ward-ministral/retention-9b486eda/`.

Each candidate runs the [original Ward eval settings](RUN_LOG.md#ward-dev-comparisons)
with its own step-96 adapter; the original Ward base scores are reused.
Each general job reruns both base and candidate with the
[original harness](RUN_LOG.md#general-capability-screens).

## Paused for artifact cleanup

Only the two training jobs were submitted:

| Variant | HF job |
| --- | --- |
| `lr3e5` | [6b16b8be6189de81a1f467b8](https://huggingface.co/jobs/saaaxxx/6b16b8be6189de81a1f467b8) |
| `r16` | [6b16b8be544e98e3afe7e922](https://huggingface.co/jobs/saaaxxx/6b16b8be544e98e3afe7e922) |

Queued local evaluation launchers were stopped before submitting any eval
jobs. Training jobs were left to finish. No candidate scores are available.
