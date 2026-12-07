#!/usr/bin/env bash
set -euo pipefail

root="$1"
adapter="$2"
mode="$3"
source_dir="$(dirname "$(realpath "$0")")/.."
export PYTHONPATH="$source_dir/probe:$source_dir"

case "$mode" in
    smoke) seed=20261223; pairs=8; options=(--smoke) ;;
    full) seed=20261222; pairs=64; options=() ;;
    *) echo "Unknown GRPO mode: $mode" >&2; exit 2 ;;
esac

mkdir -p "$root"
sha256sum "$adapter"/adapter_{config.json,model.safetensors} > "$root/seed-adapter.sha256"
python -B -m training.ward_grpo --seed "$seed" --pairs-per-family "$pairs" --messy-frac 0.3 \
    --adapter "$adapter" --out "$root/rollouts"
python -B -m training.run_ward_grpo --groups "$root/rollouts/groups.jsonl" --adapter "$adapter" \
    --output "$root/adapter" "${options[@]}"
