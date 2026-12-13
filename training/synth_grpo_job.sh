#!/usr/bin/env bash
# Usage: synth_grpo_job.sh <label>
# Collect GRPO groups from the locked Round 2 messy adapter on the synthetic hard prompts, train offline GRPO on
# top of it, then score every Ward split (plain + careful, 3 seeds) and the general checks on one GPU.
# Env knobs: GROUPS_FILE (train on saved groups, skip collection), SEED, PAIRS (per family), ANCHOR (all_fail|none), ANCHOR_FRAC, LR, EPOCHS, SPLITS, GENERAL=1
set -uo pipefail
LABEL=$1
ROOT=$(cd "$(dirname "$0")/.." && pwd); OUT=${BT_CHECKPOINT_DIR:-/tmp/out}; mkdir -p "$OUT"
export HF_HUB_DISABLE_TELEMETRY=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$ROOT:$ROOT/probe"
MODEL=Qwen/Qwen3-4B-Instruct-2507; REV=cdbee75f17c01a7cc42f958dc650907174af0554
SFT=saaaxxx/ward-watch-round2-messy; SFT_REV=b2a31f978778bc06d43e841574b59aa91cc79b0d
SEED=${SEED:-20261320}
cd "$ROOT"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
if [ -n "${GROUPS_FILE:-}" ]; then
  echo "COLLECT skipped: training on $GROUPS_FILE"; zcat -f "$GROUPS_FILE" > /tmp/groups.jsonl; mkdir -p "$OUT/rollouts"
  cp "$GROUPS_FILE" "$OUT/rollouts/"
else
echo "COLLECT start $(date -u +%FT%TZ)"; t0=$(date +%s)
python -B -m training.ward_synth_grpo --out "$OUT/rollouts" --seed "$SEED" --pairs-per-family "${PAIRS:-40}" \
  --anchor "${ANCHOR:-all_fail}" --max-anchor-frac "${ANCHOR_FRAC:-0.5}" --adapter $SFT --adapter-revision $SFT_REV \
  > "$OUT/collect.log" 2>&1 || { echo "COLLECT_ERROR"; tail -40 "$OUT/collect.log"; exit 1; }
echo "COLLECT done $(( $(date +%s)-t0 ))s"; grep SYNTH_GRPO_ROLLOUTS "$OUT/collect.log" | cut -c1-600
cp "$OUT/rollouts/groups.jsonl" /tmp/groups.jsonl && gzip -f "$OUT/rollouts/groups.jsonl"
fi
wc -l /tmp/groups.jsonl
t0=$(date +%s)
python -B training/run_ward_grpo.py --groups /tmp/groups.jsonl --adapter $SFT --adapter-revision $SFT_REV \
  --config training/qwen-synth-grpo.yaml --output /tmp/grpo \
  --set seed=$SEED learning_rate=${LR:-0.000005} num_train_epochs=${EPOCHS:-1} \
  > "$OUT/train.log" 2>&1 || { echo "TRAIN_ERROR"; tail -60 "$OUT/train.log"; exit 1; }
echo "TRAIN done $(( $(date +%s)-t0 ))s"; grep GRPO_ADAPTER_UPDATED "$OUT/train.log"
grep -oE "'loss': [-0-9.e]+" "$OUT/train.log" | awk 'NR%10==1' | tr '\n' ' '; echo
mkdir -p "$OUT/adapter"; cp /tmp/grpo/final/adapter_config.json /tmp/grpo/final/adapter_model.safetensors "$OUT/adapter/"
cp training/qwen-synth-grpo.yaml "$OUT/train-config.yaml"
cd "$ROOT/probe"
run_split() {
  local s0; s0=$(date +%s)
  python -B eval_ward.py --model $MODEL --revision $REV --adapter "$OUT/adapter" --split "$1" --prompt plain careful \
    --seed 20261204 20261205 20261206 --output "$OUT/$LABEL--$1.json" > "$OUT/$LABEL--$1.log" 2>&1 \
  && python -c "
import json;r=json.load(open('$OUT/$LABEL--$1.json'))
print('GATE','$LABEL','$1',json.dumps({k:v['aggregate']['strict_paired_accuracy']['all']['mean'] for k,v in r['prompts'].items()}),$(( $(date +%s)-s0 )),flush=True)" \
  || { echo "GATE_ERROR $1"; tail -20 "$OUT/$LABEL--$1.log"; }
}
run_general() {
  set -e; deps=$(mktemp -d); scorer="$deps/lm_eval/tasks/ifeval"; mkdir -p "$scorer"
  version=$(python -c "from eval_general import SCORER; print(SCORER)")
  for f in instructions.py instructions_registry.py instructions_util.py utils.py; do
    curl -fsSL --retry 2 "https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/$version/lm_eval/tasks/ifeval/$f" -o "$scorer/$f"
  done
  uv pip install -q --target "$deps" langdetect==1.0.9 immutabledict==4.2.1 nltk==3.9.2
  export PYTHONPATH="$deps:$PYTHONPATH"
  python eval_general.py --model $MODEL --revision $REV --adapter "$OUT/adapter" --output "$OUT/general-tuned.json"
  python eval_general.py --model $MODEL --revision $REV --output "$OUT/general-base.json"
}
SPLITS=(${SPLITS:-dev dev-hard test-fresh test-hospitals dev-messy test-messy test-situations})
# Evals share the one H200, three splits at a time beside the general checks; decoding is greedy.
if [ "${GENERAL:-1}" = 1 ]; then (run_general > "$OUT/general.log" 2>&1 || { echo "GENERAL_ERROR"; tail -30 "$OUT/general.log"; }) & GPID=$!; fi
for ((i = 0; i < ${#SPLITS[@]}; i += 3)); do
  pids=(); for s in "${SPLITS[@]:i:3}"; do run_split "$s" & pids+=($!); done
  wait "${pids[@]}"
done
[ -n "${GPID:-}" ] && wait "$GPID"
for arm in tuned base; do python -c "
import json;r=json.load(open('$OUT/general-$arm.json'));print('GENERAL','$arm',{k:v['correct'] for k,v in r['checks'].items()},flush=True)" 2>/dev/null; done
echo "JOB all done $(date -u +%FT%TZ)"
