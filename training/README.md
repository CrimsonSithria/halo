# Ward Watch LoRA SFT

```sh
python training/ward_data.py --out /scratch/ward-data
python training/ward_preflight.py --data /scratch/ward-data
python training/run_sft.py --data /scratch/ward-data --output /scratch/ward-smoke --smoke
python training/run_sft.py --data /scratch/ward-data --output /scratch/ward-full
```

Run the last two commands on the public Halo Hopper 1.3.0 image with one GPU.
They use the pinned Qwen checkpoint and plain rank-64 LoRA; the smoke saves at
step 10 and the full recipe saves at the epoch boundary. The configuration,
trainer logs and adapter go beneath the specified output directory. Use a
private bucket mount for jobs, and a local output directory for a judge rerun.

The generator uses seed `20261209` and emits 1,536 rows per arm. The rule engine
writes the actions, corrections, and tool results. Only nonclinical filler
phrasing uses Baseten (`openai/gpt-oss-120b`); protected phrases are checked,
and the clinical evidence text, authors and timestamps are preserved verbatim.
One Baseten rewrite omitted “this morning” and was discarded. No inference API
is needed for regeneration. The paraphrased **evaluation** holdout is separate
and has not been built.

The data arms are full, one policy (exclude policy-only twins), one sibling per
pair, complete charts only, and no notes (remove note facts, keep order facts,
then regrade). Match row counts; do not claim equal effective training tokens
for shorter no-notes rows. No-notes can collapse distinct twin inputs, so
deduplication changes its pair count. IFEval, MMLU-Pro, GSM8K and BFCL are
separate general capability checks.

To generate an opt-in mix without touching any existing SFT inputs:

```sh
python training/ward_data.py --out /scratch/ward-messy --messy-frac 0.5
```

This writes only `full-messy.jsonl` and `messy-manifest.json`. It perturbs
the specified fraction of whole pairs (rounded to the nearest pair), leaves
their labels and tool calls unchanged, and records how many notes passed the
content check. With the flag omitted, the existing data arms are unchanged.

The messy overlap manifest compares the visible episode without the reusable
policy and tool schema: exact canonical records plus token-trigram Jaccard at
0.90. It covers every in-repo Ward Watch split, including test-messy, dev-messy,
dev-hard and the additional fresh-seed audit. It also reports repeated individual
note templates. HEB fixtures and the planned paraphrased test holdout are not
available and are not covered by the audit.

When porting to the Halo competition branch, keep these application modules
under `training/` and `probe/`; do not patch Halo or install dependencies in
the judge command. Keep the manifest schema unchanged, use interpreter-based
commands and public artifacts for the final rerun, and keep generated datasets
and checkpoints out of Git.
