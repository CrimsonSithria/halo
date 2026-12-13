#!/usr/bin/env bash
# Usage: sft_gate_mistral.sh <label>; run from an ft-mistral tree (probe/, training/) with synthetic/ beside them.
# Trains the dolly-v1 recipe (Round 2 messy + 384 Dolly rows) on Ministral-3-8B plus EXTRA_N rows of EXTRA_DATA,
# then scores dev, dev-messy, dev-hard, the four frozen test splits and the general screens.
# Env knobs: EXTRA_DATA, EXTRA_N, LR, EPOCHS, LORA_R, SEED (training seed), EVAL_SPLITS, GENERAL=1
set -uo pipefail
LABEL=$1
MODEL=mistralai/Ministral-3-8B-Instruct-2512-BF16; REV=fb3313d27dd71163eb24636a1845883489b542f2
ROOT=$(pwd); OUT=${BT_CHECKPOINT_DIR:-/tmp/out}; mkdir -p "$OUT"
export HF_HUB_DISABLE_TELEMETRY=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$ROOT:$ROOT/probe:$ROOT/training"
echo "TRAIN start $(date -u +%FT%TZ)"
python -B -m training.ward_round2 --out /tmp/ward-data --messy-frac 0.3 > "$OUT/data.log" 2>&1 || { echo "TRAIN_ERROR data"; tail -20 "$OUT/data.log"; exit 1; }
python -B training/ward_retention_mix.py /tmp/ward-data /tmp/ward-mixed training/ministral-sft.yaml >> "$OUT/data.log" 2>&1 || { echo "TRAIN_ERROR retention"; tail -20 "$OUT/data.log"; exit 1; }
python - "$ROOT/${EXTRA_DATA:-}" "${EXTRA_N:-0}" <<'PY' || { echo "TRAIN_ERROR synth"; exit 1; }
import gzip, hashlib, json, random, sys
from pathlib import Path
path, n = sys.argv[1], int(sys.argv[2])
full, man = Path("/tmp/ward-mixed/full.jsonl"), Path("/tmp/ward-mixed/manifest.json")
manifest = json.loads(man.read_text())
if path.endswith((".jsonl", ".gz")):
    extra = (gzip.open if path.endswith(".gz") else open)(path, "rt").readlines()
    rng = random.Random(20261211)
    extra = rng.sample(extra, n) if n else extra
    rows = full.read_text().splitlines(keepends=True) + extra
    rng.shuffle(rows)
    full.write_text("".join(rows))
    manifest["synth_mix"] = {"source": path.split("/synthetic/")[-1], "rows": len(extra), "seed": 20261211}
manifest["variants"]["full"]["sha256"] = hashlib.sha256(full.read_bytes()).hexdigest()
man.write_text(json.dumps(manifest, indent=2) + "\n")
print("rows", sum(1 for _ in full.open()))
PY
cp /tmp/ward-mixed/manifest.json "$OUT/data-manifest.json"
python - <<'PY'
import os, yaml
from pathlib import Path
cfg = yaml.safe_load(Path("training/ministral-sft.yaml").read_text())
for key, env, cast in (
    ("learning_rate", "LR", float), ("num_train_epochs", "EPOCHS", float), ("lora_r", "LORA_R", int), ("seed", "SEED", int)
):
    if os.environ.get(env):
        cfg[key] = cast(os.environ[env])
cfg["lora_alpha"] = 2 * cfg["lora_r"]
Path("/tmp/ministral-sft.yaml").write_text(yaml.safe_dump(cfg))
PY
cp /tmp/ministral-sft.yaml "$OUT/train-config.yaml"
t0=$(date +%s)
python -B training/run_sft.py --data /tmp/ward-mixed --config /tmp/ministral-sft.yaml --output /tmp/train > "$OUT/train.log" 2>&1 || { echo "TRAIN_ERROR sft"; tail -60 "$OUT/train.log"; exit 1; }
echo "TRAIN done $(( $(date +%s)-t0 ))s"
CK=$(ls -d /tmp/train/adapter/checkpoint-* | sort -V | tail -1); echo "TRAIN checkpoint $CK"
mkdir -p "$OUT/adapter"; cp "$CK"/adapter_config.json "$CK"/adapter_model.safetensors "$OUT/adapter/"
unset HF_TOKEN
cd "$ROOT/probe"
for SPLIT in ${EVAL_SPLITS:-dev dev-messy dev-hard test-fresh test-hospitals test-situations test-messy}; do
  t0=$(date +%s)
  python -B eval_ward.py --model $MODEL --revision $REV --adapter "$OUT/adapter" --split $SPLIT --prompt plain careful --seed 20261204 20261205 20261206 --output "$OUT/$LABEL--$SPLIT.json" > "$OUT/$LABEL--$SPLIT.log" 2>&1
  [ $? -eq 0 ] && python -c "
import json;r=json.load(open('$OUT/$LABEL--$SPLIT.json'))
print('GATE','$LABEL','$SPLIT',json.dumps({k:v['aggregate']['strict_paired_accuracy']['all']['mean'] for k,v in r['prompts'].items()}),$(( $(date +%s)-t0 )),flush=True)" || { echo "GATE_ERROR $SPLIT"; tail -20 "$OUT/$LABEL--$SPLIT.log"; }
done
if [ "${GENERAL:-1}" = 1 ]; then
  bash run_general.sh "$OUT" "$OUT/adapter" --model $MODEL --revision $REV > "$OUT/general.log" 2>&1 || { echo "GENERAL_ERROR"; tail -30 "$OUT/general.log"; }
  for arm in base tuned; do python -c "
import json;r=json.load(open('$OUT/general-$arm.json'));print('GENERAL','$arm',{k:v['correct'] for k,v in r['checks'].items()},flush=True)" 2>/dev/null; done
fi
echo "TRAIN all done $(date -u +%FT%TZ)"
