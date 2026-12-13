#!/usr/bin/env bash
# Launches the round-2 Modal gate runs (detached; outputs land in the ward-watch-candidates volume).
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf /tmp/ftm && mkdir -p /tmp/ftm && git archive origin/ft-mistral probe training | tar -x -C /tmp/ftm
P=synthetic/ward-synth-v2/sft-plain.jsonl.gz; R=synthetic/ward-synth-v2/sft-reasoned.jsonl.gz
mn() { WARD_TREE=/tmp/ftm modal run --detach training/modal_sft_gate.py --script training/sft_gate_mistral.sh --label "$1" --env "$2"; }
q4() { modal run --detach training/modal_sft_gate.py --model Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 --label "$1" --env "$2"; }
mn mn-plain3k-s2 "{\"EXTRA_DATA\": \"$P\", \"EXTRA_N\": \"3000\", \"SEED\": \"20261301\"}" &
mn mn-plain3k-s3 "{\"EXTRA_DATA\": \"$P\", \"EXTRA_N\": \"3000\", \"SEED\": \"20261302\"}" &
mn mn-plain6k "{\"EXTRA_DATA\": \"$P\", \"EXTRA_N\": \"6000\"}" &
mn mn-plain3k-ep2 "{\"EXTRA_DATA\": \"$P\", \"EXTRA_N\": \"3000\", \"EPOCHS\": \"2\"}" &
mn mn-reasoned3k-ep2 "{\"EXTRA_DATA\": \"$R\", \"EXTRA_N\": \"3000\", \"EPOCHS\": \"2\"}" &
mn mn-reasoned6k "{\"EXTRA_DATA\": \"$R\", \"EXTRA_N\": \"6000\"}" &
q4 q4b-plain3k "{\"EXTRA_DATA\": \"$P\", \"EXTRA_N\": \"3000\"}" &
q4 q4b-reasoned3k "{\"EXTRA_DATA\": \"$R\", \"EXTRA_N\": \"3000\"}" &
q4 q4b-plain6k "{\"EXTRA_DATA\": \"$P\", \"EXTRA_N\": \"6000\"}" &
wait
