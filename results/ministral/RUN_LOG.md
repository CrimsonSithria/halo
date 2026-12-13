# Ward Watch: Ministral-3-8B Round 2 messy

## Inputs

- Base: `mistralai/Ministral-3-8B-Instruct-2512-BF16` at
  `fb3313d27dd71163eb24636a1845883489b542f2`. Halo base commit:
  `4a6c0a60420262c1da8de11b32277a0d1bc1581b`.
- Training: `training/ministral-sft.yaml`, seed `20261211`, rank 64 /
  alpha 128, seven language-tower projections only, one epoch, batch
  4 × 4 accumulation, LR 1e-4, un-packed 4,096-token limit.
- Data: `PYTHONPATH=probe python -m training.ward_round2 --out /tmp/ward-data --messy-frac 0.3`.
  Data seed `20261215` gives 1,536 rows, including 460 with note noise.
  The resulting SHA-256 is
  `3229aa66ad524c9916406ae2d0adee9ec923e21a67a630818f88b6c0d496f4f9`,
  identical to the [Qwen Round 2 messy input](../sft/round2/messy-manifest.json).
  The [saved manifest](data-manifest.json) from the full job has SHA-256
  `919243ccd9e70f3295fceb9b98091147f4f49209e47c0d881e15cbe9d99603cf`.
  Its overlap audit found zero exact or near matches. No Ward test split was scored.

## CPU gates and launch

`python -m unittest discover -s probe`: 30 passed; Ward oracle and parser
self-checks passed. With the pinned tokenizer on Transformers 5.24.1, all
three dev splits passed the oracle/template test: 465, 462, and 450 native
tool calls read back on plain, messy, and hard dev, respectively. Training
render lengths were 2,410 / 2,487 / 2,640 / 2,704 tokens (min/median/p95/max),
so no trajectory exceeded 4,096. Transformers emitted its generic Mistral
regex warning; comparing the shipped pre-tokenizer with
`fix_mistral_regex=True` showed identical pre-tokenizer configurations.

Job code is a `git archive` of `probe/` and `training/` from
`356057632502cc8912476f10cca22a6e754e2a3b`, SHA-256
`32c4e0ff39de33378cf664d83957d0e66ee00b69b509726077f22b757a262ceb`.
The archive and outputs live under the private bucket
`hf://buckets/saaaxxx/ward-watch-runs/ward-ministral/35605763/`.
All jobs use one H200 at $5.00/hour on
`public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Cost estimates use
reported running seconds and exclude storage or transfer fees.

```bash
hf jobs run --dry-run --name ward-ministral-round2-smoke --flavor h200 \
  --timeout 25m --scheduling-timeout 15m --secrets HF_TOKEN \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e PYTHONDONTWRITEBYTECODE=1 \
  -v hf://buckets/saaaxxx/ward-watch-runs:/outputs \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 bash -c '
    set -euo pipefail
    root=/outputs/ward-ministral/35605763
    mkdir -p /tmp/ward-src
    tar xzf "$root/source.tar.gz" -C /tmp/ward-src
    cd /tmp/ward-src
    export PYTHONPATH=probe
    python -m training.ward_round2 --out /tmp/ward-data --messy-frac 0.3
    python training/ward_preflight.py --data /tmp/ward-data --config training/ministral-sft.yaml
    python training/run_sft.py --data /tmp/ward-data --config training/ministral-sft.yaml --output "$root/smoke" --smoke'
```

The dry run printed `(dry run) Job not submitted.` The real launch used
`--detach` instead of `--dry-run`.

[Smoke job](https://huggingface.co/jobs/saaaxxx/6b16a80f6189de81a1f4426a):
the image's VLM collator audited real row
`train-transfer-20261215-refusal_protocol-31a`. All five tool calls
(58 tokens) were trained, including the post-tool assistant turn (64
assistant tokens); all five tool results (771 tokens) were masked. The
template uses the same `[/INST]` marker after a group of tool results at
training and during Ward inference. The tokenizer check independently
rendered the five tool results verbatim with the same 771 tokens.

The smoke completed 10 steps and saved `checkpoint-10`. HF reported 149
running seconds, about $0.21; the trainer reported 55.85 seconds and loss
0.5488.

[Full training job](https://huggingface.co/jobs/saaaxxx/6b16a8d5544e98e3afe7c61e)
used the same launch command with name `ward-ministral-round2-full`,
a 30-minute timeout, and the following body after data generation:

```bash
python training/run_sft.py --data /tmp/ward-data --config training/ministral-sft.yaml --output "$root/full"
sha256sum "$root"/full/adapter/checkpoint-96/adapter_model.safetensors
cp /tmp/ward-data/manifest.json "$root/full/data-manifest.json"
```

The full job completed 96 steps (one epoch) with 113,887 unmasked output
tokens and mean training loss 0.3658. Trainer runtime was 521.4 seconds;
HF reported 613 running seconds ($0.85).
The private adapter is at `full/adapter/checkpoint-96/` under the bucket
path above. SHA-256 of `adapter_model.safetensors`:
`673c71b637382856deda1bfdc58b784640cc50b0250a1e0459417a48b242ec37`.

## Ward dev comparisons

Each job runs the pinned base and the step-96 adapter on the same cases
with greedy decoding, batch size 32, 7 turns, 320 new tokens per turn,
and model seeds `20261204 20261205 20261206`. The jobs save assistant
replies and parsed tool calls for the first pair on the first seed.

| Split | Prompt | HF job | Running seconds | Cost |
| --- | --- | --- | ---: | ---: |
| dev | plain, careful | [6b16ab446189de81a1f444e8](https://huggingface.co/jobs/saaaxxx/6b16ab446189de81a1f444e8) | 1,270 | $1.76 |
| dev-messy | plain | [6b16ab446189de81a1f444eb](https://huggingface.co/jobs/saaaxxx/6b16ab446189de81a1f444eb) | 632 | $0.88 |
| dev-hard | plain | [6b16ab446189de81a1f444ea](https://huggingface.co/jobs/saaaxxx/6b16ab446189de81a1f444ea) | 518 | $0.72 |

```bash
python -B probe/eval_ward.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --revision fb3313d27dd71163eb24636a1845883489b542f2 --split "$split" \
  --prompt "${prompts[@]}" --seed 20261204 20261205 20261206 --trace-pairs 1 \
  --output "$root/eval-$split/base.json"
```

For the tuned arm, add `--adapter "$root/full/adapter/checkpoint-96"`
and write `tuned.json` beside the base result.

### Strict paired accuracy

Both members of a pair must pass exact tool-action grading. Mean ± population
SD across the three repeats; the seeds give identical results with greedy
decoding. This spread is not a confidence interval.

| Split / prompt | Base | Tuned | Change |
| --- | ---: | ---: | ---: |
| dev / plain | 3.70% ± 0.00 (2/54) | 100.00% ± 0.00 (54/54) | +96.30 pp |
| dev / careful | 11.11% ± 0.00 (6/54) | 100.00% ± 0.00 (54/54) | +88.89 pp |
| dev-messy / plain | 9.26% ± 0.00 (5/54) | 92.59% ± 0.00 (50/54) | +83.33 pp |
| dev-hard / plain | 0.00% ± 0.00 (0/54) | 0.00% ± 0.00 (0/54) | 0.00 pp |

The evaluated case SHA-256 values are
`913dcf4e2a7a36c5d16bbba73929bcac4a251b81ab160079b41715c5e3b0833b` (dev),
`2fc8f300eb64f4f431e1318a5787fb6e349909297dcc45466f3a1260e4d263e5` (dev-messy),
and `9e9561ad6408696d243968d3320751405bdf22607e239445b681c5db697c3d47` (dev-hard).

[PLAN](../../docs/PLAN.md#11-risks-and-stop-rules) rule 1 does not
trigger (plain base is below 60%). Rule 2 does not trigger on plain or
messy dev; on plain dev, the careful base prompt closes 4/52 (7.7%) of
the gap. Hard dev gains zero, below the 30-point threshold: rethink the
transfer claim before spending on RL. Rule 3 is not applicable to SFT.

### Evidence

| Artifact | SHA-256 |
| --- | --- |
| [Plain dev base](dev/base.json) | `2cdcd1db8e9a76f3a538b9c043ebac1a71b1fa9d193c0d92dfa96a20f6be32a9` |
| [Plain dev tuned](dev/tuned.json) | `fd2666d90235556f20c4afd88bca01968f8975cddcd5866939f58f04fae44a23` |
| [Messy dev base](dev-messy/base.json) | `ba12809c57ffd6b22d32b4b8aa811c142abb4990a181d477cdc1853aff3a1044` |
| [Messy dev tuned](dev-messy/tuned.json) | `50066ea31c514ce243449190efc4c30311cd9600d878333c70b699f843e5ce48` |
| [Hard dev base](dev-hard/base.json) | `eefcc51e7dfbde464c9af3e56e8712fe15142d2288a6a6d715ac322902206eec` |
| [Hard dev tuned](dev-hard/tuned.json) | `909f40d1a4ab5fd0e3c13bf1b017c138b261d73ef93df1c4c186e94bec56c145` |

### Transcript review

- Plain dev, `oxygen_uncharted-0`: both arms get the pair right with the
  plain prompt. With the careful prompt, base reads the evidence but
  issues no decision on twin B; tuned rescores and continues correctly.
- Messy dev, `oxygen_uncharted-0`: both arms read notes, charts and orders
  and correctly separate the two twins. They rescore, escalate, and request
  observations only on the escalation twin.
- Hard dev, `oxygen_supersession-0`: base reads the chart and orders but
  skips notes and continues on both twins, missing the escalation. Tuned
  reads notes and emits well-formed native calls, but applies the same
  oxygen correction and urgent escalation to both twins. It gets the
  escalation twin right and incorrectly escalates the continuation twin.

## General capability screens

[Same-job base and tuned comparison](https://huggingface.co/jobs/saaaxxx/6b16b04d6189de81a1f44da3)
uses the existing fixed items and scoring criteria, with the Ministral
template and native BFCL parser. Seed: `20261213`. No Ward test split was
scored; the general benchmark items were used only for evaluation.

```bash
bash probe/run_general.sh "$root/general" "$root/full/adapter/checkpoint-96" \
  --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --revision fb3313d27dd71163eb24636a1845883489b542f2
```

| Check | Base | Tuned | Change |
| --- | ---: | ---: | ---: |
| IFEval prompt strict | 298/541 (55.08%) | 301/541 (55.64%) | +0.55 pp |
| MMLU-Pro subset | 131/280 (46.79%) | 120/280 (42.86%) | −3.93 pp |
| GSM8K subset | 118/200 (59.00%) | 143/200 (71.50%) | +12.50 pp |
| BFCL v3 simple proxy | 86/100 (86.00%) | 89/100 (89.00%) | +3.00 pp |

The two arms used identical ordered item IDs. SHA-256:
[base](general/base.json) `1791fd4c2384ab7850bd2809e4c96806735b20d18046ff735be0119a883a2611`;
[tuned](general/tuned.json) `65b6944306952a0cd26fa0113b103bc8729aef89e1fe5e83f758c3f9990ec217`.

**Stop-rule verdict: do not advance this adapter to RL as-is.** The hard
dev comparison shows no strict-pair transfer (rule 2). Rule 4 flags a
knowledge regression on the fixed MMLU-Pro subset; the other headline
screens improve, so this is not evidence of a broad general decline.
If proceeding, consider lower rank or mixing in general data, and recheck
the development splits and general screens before advancing.

## Cost

General screens: 1,678 running seconds ($2.33). Across smoke, full SFT,
the three Ward jobs and the general screens: **4,860 H200 running seconds,
$6.75** at $5/hour, excluding storage and transfer. Total is computed
before rounding individual job costs.
