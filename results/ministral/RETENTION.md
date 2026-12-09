# Ministral: capability retention after Ward Watch SFT

The [first Ministral run](RUN_LOG.md) improved plain and messy dev but
lost 11 correct answers on the 280-item MMLU-Pro subset. These experiments
retrain from the same frozen base, not from the first adapter. No decisions
use frozen Ward test splits.

## Recipe and comparison

- Base model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` at
  `fb3313d27dd71163eb24636a1845883489b542f2`.
- Source: the original [run's](RUN_LOG.md#cpu-gates-and-launch) private
  `35605763/source.tar.gz`, SHA-256
  `32c4e0ff39de33378cf664d83957d0e66ee00b69b509726077f22b757a262ceb`.
  Branch base: `9b486edaf206060df295f111f782b700a79d56a6`.
- Training data: [Round 2 messy](data-manifest.json), generated with
  `PYTHONPATH=probe python -m training.ward_round2 --out /tmp/ward-data --messy-frac 0.3`.
  The first three variants retain the original data, training seed, tool
  template, batch settings and 96 optimizer steps.
- `lr3e5`: lower peak learning rate from `1e-4` to `3e-5`.
- `r16`: lower LoRA rank from 64 to 16; change alpha from 128 to 32 to
  keep alpha/rank at 2. Peak learning rate remains `1e-4`.
- `lr1e5`: lower peak learning rate to `1e-5`, with the original rank
  and scaling.
- `dolly-v1`: keep the original recipe and append 384 context-grounded
  summarization and extraction rows from
  [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
  (CC BY-SA 3.0, `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`).
  The [mix script](../../training/ward_retention_mix.py) uses seed
  `20261217`, excludes overlength rows, and aborts if any selected
  training prompt matches a general-screen prompt after normalization
  or shares a contiguous ten-token span with one. This is a lexical audit,
  not a guarantee against semantic overlap. With an unchanged one-epoch
  schedule, adding rows also increases the number of optimizer steps.
- Select a replacement only if every general check is at least as high
  as its base count and both plain and messy strict paired accuracy stay
  high (at least 90%). Hard dev is reported separately; it is not a test split.

HF training used `python training/run_sft.py --data /tmp/ward-data --config
"$root/variant.yaml" --output "$root/full"` with the indicated override(s)
applied to `training/ministral-sft.yaml`. The job image is
`public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H200 at $5/hour;
HF adapters and resolved configs stay in the private bucket under
`ward-ministral/retention-9b486eda/`.

The Dolly experiment uses the same Halo image and H200 GPU on
[Modal](https://modal.com/apps/crimsonsithria/main/ap-qIEkljgXC6iHFZ161qb76q),
with a private `ward-ministral-retention` volume. After generating the
original Round 2 messy data, it runs:

```bash
PYTHONPATH=probe python training/ward_retention_mix.py /tmp/ward-data /tmp/mixed training/ministral-sft.yaml
python training/run_sft.py --data /tmp/mixed --config training/ministral-sft.yaml --output "$root/full"
```

Each general job reruns both base and candidate. Ward eval reuses the
original Ward base and compares the same case hashes, prompt conditions,
seeds and evaluator settings, using each candidate's final adapter.

```bash
model=mistralai/Ministral-3-8B-Instruct-2512-BF16
revision=fb3313d27dd71163eb24636a1845883489b542f2
adapter="$root/full/adapter/checkpoint-96" # checkpoint-120 for dolly-v1
mkdir -p "$root/ward" "$root/general"
for split in dev dev-messy dev-hard; do
  prompts=(plain)
  if [[ $split == dev ]]; then prompts+=(careful); fi
  python -B probe/eval_ward.py --model "$model" --revision "$revision" \
    --split "$split" --prompt "${prompts[@]}" --seed 20261204 20261205 20261206 \
    --trace-pairs 1 --adapter "$adapter" --output "$root/ward/$split.json"
done
bash probe/run_general.sh "$root/general" "$adapter" --model "$model" --revision "$revision"
```

## HF job provenance

All three training jobs completed 96 steps. Each reproduced the original
training JSONL SHA-256
`3229aa66ad524c9916406ae2d0adee9ec923e21a67a630818f88b6c0d496f4f9`.

| Variant | Phase | HF job | H200 seconds | Compute |
| --- | --- | --- | ---: | ---: |
| `lr3e5` | Train | [6b16b8be6189de81a1f467b8](https://huggingface.co/jobs/saaaxxx/6b16b8be6189de81a1f467b8) | 621 | $0.86 |
| `lr3e5` | Ward | [6b16bb34c52f6959271747d3](https://huggingface.co/jobs/saaaxxx/6b16bb34c52f6959271747d3) | 912 | $1.27 |
| `lr3e5` | General | [6b16bb342d75eb8a069ac6a0](https://huggingface.co/jobs/saaaxxx/6b16bb342d75eb8a069ac6a0) | 1487 | $2.07 |
| `r16` | Train | [6b16b8be544e98e3afe7e922](https://huggingface.co/jobs/saaaxxx/6b16b8be544e98e3afe7e922) | 621 | $0.86 |
| `r16` | Ward | [6b16bb342d75eb8a069ac6a3](https://huggingface.co/jobs/saaaxxx/6b16bb342d75eb8a069ac6a3) | 844 | $1.17 |
| `r16` | General | [6b16bb342d75eb8a069ac6a7](https://huggingface.co/jobs/saaaxxx/6b16bb342d75eb8a069ac6a7) | 1553 | $2.16 |
| `lr1e5` | Train | [6b16c168c52f695927176983](https://huggingface.co/jobs/saaaxxx/6b16c168c52f695927176983) | 592 | $0.82 |
| `lr1e5` | Ward | [6b16c3c82d75eb8a069af360](https://huggingface.co/jobs/saaaxxx/6b16c3c82d75eb8a069af360) | 901 | $1.25 |
| `lr1e5` | General | [6b16c3c8c52f695927177536](https://huggingface.co/jobs/saaaxxx/6b16c3c8c52f695927177536) | 1552 | $2.16 |

HF retention compute totals 9,083 H200 running seconds ($12.62), excluding
storage and transfer. These jobs were already submitted before the switch to Modal.

| Variant | Step-96 adapter SHA-256 | Variant YAML SHA-256 |
| --- | --- | --- |
| `lr3e5` | `814b186b28820eb12ab794ef0de2d3d7c973a6e390aed34cca51ed71fa2541d8` | `aba266d0c9f0acdd2e6acec56288ada664baa04e552ed93f90e8470d7b78cf00` |
| `r16` | `62bb1b39f6c083f5f737ae2a423922f1f25b53236684950f51d3b78360cbb13f` | `a703ac2f97bb5c6a32c20a461980ee843fa9728f37bdca03ac6e1653a8479397` |
| `lr1e5` | `dcd25217bb4df237ea3b6992591b874a303d80b15881f66738c7d08ae55422e0` | `288b6ad33f8bd6dd8a6e1b8c6b84ca2d410c60b57f63e79198000893ffa8e3d9` |

## Modal job provenance

One Modal function used one H200, four vCPUs and 32 GiB RAM. The
[data manifest](retention/dolly-v1/data-manifest.json) records the 384
source-row IDs and zero lexical matches across the four screens.
The 1,920-row training file SHA-256 is
`7b778739e9e394e312649e7bdd6a978ae65a3d4cc5bb14186d42d746f94a560f`.
Training completed 120 steps (loss 0.4905); the adapter SHA-256 is
`114e47f08f3b07018b173812a37cf9da2e7257f4df29ff20247d55a2efdcfed3`.
The resolved config SHA-256 is
`8b7f7e15031f885af155d5827d7897a2ab15f138432d9721ac328d17172b0f56`.
Both stay under `dolly-v1/full/` in the private volume.

| Modal H200 phase | Wall seconds | Estimated compute |
| --- | ---: | ---: |
| Generate Ward data and audit Dolly mix | 29.8 | $0.04 |
| Train | 849.2 | $1.26 |
| General (both arms) | 1611.4 | $2.39 |
| Ward dev (three seeds) | 927.0 | $1.37 |
| **Function total, including writes** | **3423.3** | **$5.08** |

Estimates use [Modal's list rates](https://modal.com/pricing) for GPU,
CPU and memory before credits, excluding image build, startup, storage
and transfer. Total retention compute: **$17.69** using unrounded costs
(**$24.44** including the original $6.75 run).

## Ward strict paired accuracy

Mean ± population standard deviation across model seeds
`20261204 20261205 20261206`. Greedy repeats gave identical counts
for each arm, with 54 pairs per split.

| Dev set / prompt | Base | First adapter | `lr3e5` | `r16` | `lr1e5` | `dolly-v1` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain / plain | 3.70% ± 0.00 | 100.00% ± 0.00 | 100.00% ± 0.00 | 100.00% ± 0.00 | 94.44% ± 0.00 | 100.00% ± 0.00 |
| Plain / careful | 11.11% ± 0.00 | 100.00% ± 0.00 | 100.00% ± 0.00 | 100.00% ± 0.00 | 94.44% ± 0.00 | 100.00% ± 0.00 |
| Messy / plain | 9.26% ± 0.00 | 92.59% ± 0.00 | 94.44% ± 0.00 | 98.15% ± 0.00 | 87.04% ± 0.00 | 98.15% ± 0.00 |
| Hard / plain | 0.00% ± 0.00 | 0.00% ± 0.00 | 14.81% ± 0.00 | 1.85% ± 0.00 | 1.85% ± 0.00 | 33.33% ± 0.00 |

The first two retrains meet the plain and messy dev gate. The `1e-5`
variant misses the messy gate. The Dolly mix adds 33.33 points on hard
dev, clearing the PLAN's 30-point threshold. The careful base prompt
closes only 7.7% of the plain gap. The hard sample still fails strict
grading: after correcting oxygen status and escalating, the model also
requests a full set of observations that the case does not require.

## General capability screens

Counts use the exact same ordered item IDs, datasets, scorer versions
and generation settings. Parentheses show accuracy changes in percentage
points against the base from the same job.

| Check | Original base | First adapter | `lr3e5` | `r16` | `lr1e5` | `dolly-v1` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IFEval prompt strict | 298/541 | 301/541 (+0.55) | 302/541 (+0.74) | 297/541 (−0.37) | 290/541 (−1.66) | 307/541 (+1.48) |
| MMLU-Pro subset | 131/280 | 120/280 (−3.93) | 123/280 (−2.86) | 116/280 (−5.36) | 131/280 (+0.00) | 134/280 (+1.07) |
| GSM8K subset | 118/200 | 143/200 (+12.50) | 135/200 (+8.50) | 139/200 (+10.50) | 126/200 (+4.00) | 147/200 (+14.50) |
| BFCL v3 simple proxy | 86/100 | 89/100 (+3.00) | 92/100 (+6.00) | 91/100 (+5.00) | 90/100 (+4.00) | 94/100 (+8.00) |

The rank-16, `1e-5` and Dolly same-job bases scored 299/541 on IFEval (one
higher than the original base); their deltas use 299. Other same-job
base counts match the original baseline. The `1e-5` variant is the
first to hold MMLU-Pro flat, but loses IFEval and messy dev. None of the
HF variants satisfies all replacement criteria.

**Decision:** Replace the first adapter in the private Ministral draft
with `dolly-v1`. It is the only candidate that improves all four headline
general checks and keeps plain and messy dev at or above 90%. No frozen
Ward test split was scored. The MMLU-Pro gain is three questions on a
fixed subset, not evidence of a statistically reliable improvement.

## Evidence

The JSON reports in [retention/](retention/) retain all metrics, item
outputs and captured transcripts, with one case per line. Only JSON
formatting differs from the raw job files. Original reports remain in git.

| Artifact | Raw SHA-256 |
| --- | --- |
| [lr3e5 plain and careful dev](retention/lr3e5/ward-dev.json) | `fa12716291a56e6a4ea55666fad9221bc7135a8f33650405f5b8207d7f5aa2d8` |
| [lr3e5 messy dev](retention/lr3e5/ward-dev-messy.json) | `6173742b6c31255dfca5e2f63f7caf955a0821b426fdf13a1eec93f85612ee0f` |
| [lr3e5 hard dev](retention/lr3e5/ward-dev-hard.json) | `2427d040e560d49eecdb4242490282488ff00bf76407d6a24a8eca2531831b9b` |
| [lr3e5 general base](retention/lr3e5/general-base.json) | `1791fd4c2384ab7850bd2809e4c96806735b20d18046ff735be0119a883a2611` |
| [lr3e5 general tuned](retention/lr3e5/general-tuned.json) | `7ef9bd77c92ad7e41ba5fd700aafd3f63d463895bc1d0167c97a0affddddfe30` |
| [r16 plain and careful dev](retention/r16/ward-dev.json) | `a4aeba9703728a560ebf8b6f2b887850d422d997a1ba86c6b4ba871c8f805b1c` |
| [r16 messy dev](retention/r16/ward-dev-messy.json) | `0f15885f712ae9f7d1627ea586b462b5c76a35b3636acdbec4e5e84971c08171` |
| [r16 hard dev](retention/r16/ward-dev-hard.json) | `a51f40155315281b2e823031cda1f8a0526e9467e02c46a984be7bb83ff2b5ef` |
| [r16 general base](retention/r16/general-base.json) | `f192f8d7fdc537336f00c92fc55a76811a0f549cc2209a5a5b023a06e13f9446` |
| [r16 general tuned](retention/r16/general-tuned.json) | `a0c2467c2fc4c664486f562bf282188224b22ead59e5185fa3b422a7cb905dcb` |
| [lr1e5 plain and careful dev](retention/lr1e5/ward-dev.json) | `bd238f5470568d23072121fb418249505a2845aeaecfc56f26c406a362ed4b51` |
| [lr1e5 messy dev](retention/lr1e5/ward-dev-messy.json) | `21d0457ecaf58fba891a994df5e069654b26b6ab1fcfcf703840cc6e7c5e0a9f` |
| [lr1e5 hard dev](retention/lr1e5/ward-dev-hard.json) | `5e3c87e9b062f4952d134f6085698eccac078a205a99d91e7fc29f44d8712acd` |
| [lr1e5 general base](retention/lr1e5/general-base.json) | `f192f8d7fdc537336f00c92fc55a76811a0f549cc2209a5a5b023a06e13f9446` |
| [lr1e5 general tuned](retention/lr1e5/general-tuned.json) | `b5026937d54b6992e0e84ff6184c08ecd344ab41fe7160a1736a015d85a19360` |
| [Dolly plain and careful dev](retention/dolly-v1/ward-dev.json) | `37043861dcb9f9d2452203e297dde95f35f0611a7d3035966170ec4c5e908217` |
| [Dolly messy dev](retention/dolly-v1/ward-dev-messy.json) | `cdbbb8d8cf15f335d810600ab3f00cddca93467c95ebc3120a228b0ee6cb068f` |
| [Dolly hard dev](retention/dolly-v1/ward-dev-hard.json) | `fa5dec04ebc101d2d481367c37d4420b813e1ec986def75e039ced80a988eede` |
| [Dolly general base](retention/dolly-v1/general-base.json) | `f192f8d7fdc537336f00c92fc55a76811a0f549cc2209a5a5b023a06e13f9446` |
| [Dolly general tuned](retention/dolly-v1/general-tuned.json) | `d08e77778b825c8b554d8b782a0fc4277850ae1ba3a4ce58e46ae0f2bd1ae02b` |

## Public Hugging Face release and unauthenticated rerun

- **Adapter**: [`saaaxxx/ward-watch-ministral-dolly-v1`](https://huggingface.co/saaaxxx/ward-watch-ministral-dolly-v1/tree/946094cdb9650c38bdfdc098c619cbe1f0113741) (`adapter_model.safetensors` SHA-256 `114e47f08f3b07018b173812a37cf9da2e7257f4df29ff20247d55a2efdcfed3`).
- **Dataset**: [`saaaxxx/ward-watch-ministral-dolly-v1`](https://huggingface.co/datasets/saaaxxx/ward-watch-ministral-dolly-v1/tree/b338ea617471949d73b8e45d6cdc95bf548d0e73) (1,920 rows, `full.jsonl` SHA-256 `7b778739e9e394e312649e7bdd6a978ae65a3d4cc5bb14186d42d746f94a560f`, CC BY-SA 3.0).
- **Unauthenticated `run.command` check**: Modal ephemeral app [`ap-lL1MOvalzDGQT7nvNm6gst`](https://modal.com/apps/crimsonsithria/main/ap-lL1MOvalzDGQT7nvNm6gst), 1x H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with no Hub tokens and a fresh `HF_HOME`. Completed in 272.08 seconds (4.53 minutes) with 100.00% ± 0.00 strict paired accuracy (54/54 across seeds `20261204`, `20261205`, `20261206`).
