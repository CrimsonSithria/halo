#!/usr/bin/env bash
# Usage: sft.sh <label> <model> <revision>
# Env knobs: LORA_TARGETS (yaml list), SEED, LR, EPOCHS, LORA_R, MESSY_FRAC, BS, GA, EVAL_SPLITS, GENERAL=1,
# EXTRA_DATA (repo-relative .jsonl or .jsonl.gz mixed into Round 2 messy) and EXTRA_N (rows sampled from it, 0 = all)
set -uo pipefail
LABEL=$1; MODEL=$2; REV=$3
ROOT=$(cd "$(dirname "$0")" && pwd); [ -d "$ROOT/training" ] || ROOT=$(dirname "$ROOT"); OUT=${BT_CHECKPOINT_DIR:-/tmp/out}; mkdir -p "$OUT"
export HF_HUB_DISABLE_TELEMETRY=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$ROOT:$ROOT/probe"
cd "$ROOT"
echo "TRAIN start $(date -u +%FT%TZ)"
python -B -m training.ward_round2 --out /tmp/data --messy-frac ${MESSY_FRAC:-0.3} > "$OUT/data.log" 2>&1 || { echo "TRAIN_ERROR data"; tail -20 "$OUT/data.log"; exit 1; }
cp /tmp/data/manifest.json "$OUT/data-manifest.json"
DATA=/tmp/data/full.jsonl
if [ -n "${EXTRA_DATA:-}" ]; then
  python - "$ROOT/$EXTRA_DATA" "${EXTRA_N:-0}" > /tmp/data/mixed.jsonl <<'PY' || { echo "TRAIN_ERROR mix"; exit 1; }
import gzip, random, sys
path, n = sys.argv[1], int(sys.argv[2])
extra = (gzip.open if path.endswith(".gz") else open)(path, "rt").readlines()
rng = random.Random(20261211)
if n:
    extra = rng.sample(extra, n)
rows = open("/tmp/data/full.jsonl").readlines() + extra
rng.shuffle(rows)
sys.stdout.writelines(rows)
PY
  DATA=/tmp/data/mixed.jsonl
fi
wc -l $DATA
python - "$MODEL" "$REV" "$DATA" <<'PY'
import os, sys, yaml
from pathlib import Path
cfg = yaml.safe_load(Path("training/qwen-sft.yaml").read_text())
model, rev, data = sys.argv[1:]
cfg.update(model_name_or_path=model, model_revision=rev, dataset=data, output_dir="/tmp/train/adapter",
           learning_rate=float(os.environ.get("LR", cfg["learning_rate"])),
           num_train_epochs=float(os.environ.get("EPOCHS", cfg["num_train_epochs"])),
           lora_r=int(os.environ.get("LORA_R", cfg["lora_r"])), lora_alpha=2 * int(os.environ.get("LORA_R", cfg["lora_r"])),
           per_device_train_batch_size=int(os.environ.get("BS", cfg["per_device_train_batch_size"])),
           gradient_accumulation_steps=int(os.environ.get("GA", cfg["gradient_accumulation_steps"])))
if os.environ.get("SEED"):
    cfg["seed"] = int(os.environ["SEED"])
if os.environ.get("LORA_TARGETS"):
    cfg["lora_target_modules"] = yaml.safe_load(os.environ["LORA_TARGETS"])
Path("/tmp/train").mkdir(parents=True, exist_ok=True)
Path("/tmp/train/config.yaml").write_text(yaml.safe_dump(cfg))
print(yaml.safe_dump(cfg))
PY
cp /tmp/train/config.yaml "$OUT/train-config.yaml"
t0=$(date +%s)
halo launch sft /tmp/train/config.yaml -n 1 > "$OUT/train.log" 2>&1 || { echo "TRAIN_ERROR sft"; tail -60 "$OUT/train.log"; exit 1; }
echo "TRAIN done $(( $(date +%s)-t0 ))s"; grep -E "train_loss|'loss'" "$OUT/train.log" | tail -3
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
  bash -c '
  set -e; deps=$(mktemp -d); scorer="$deps/lm_eval/tasks/ifeval"; mkdir -p "$scorer"
  version=$(python -c "from eval_general import SCORER; print(SCORER)")
  for f in instructions.py instructions_registry.py instructions_util.py utils.py; do curl -fsSL --retry 2 "https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/$version/lm_eval/tasks/ifeval/$f" -o "$scorer/$f"; done
  uv pip install -q --target "$deps" langdetect==1.0.9 immutabledict==4.2.1 nltk==3.9.2
  export PYTHONPATH="$deps:$PYTHONPATH"
  python eval_general.py --model '"$MODEL"' --revision '"$REV"' --output "'"$OUT"'/general-base.json"
  python eval_general.py --model '"$MODEL"' --revision '"$REV"' --adapter "'"$OUT"'/adapter" --output "'"$OUT"'/general-tuned.json"
  ' > "$OUT/general.log" 2>&1 || { echo "GENERAL_ERROR"; tail -30 "$OUT/general.log"; }
  for arm in base tuned; do python -c "
import json;r=json.load(open('$OUT/general-$arm.json'));print('GENERAL','$arm',{k:v['correct'] for k,v in r['checks'].items()},flush=True)" 2>/dev/null; done
fi
echo "TRAIN all done $(date -u +%FT%TZ)"
