#!/usr/bin/env bash
set -euo pipefail

source_dir=$(dirname "$0")
root=$1
adapter=$2
shift 2
deps=$(mktemp -d)
trap 'rm -rf "$deps"' EXIT
scorer="$deps/lm_eval/tasks/ifeval"
mkdir -p "$scorer"
version=$(python -c "import sys; sys.path.insert(0, sys.argv[1]); from eval_general import SCORER; print(SCORER)" "$source_dir")
for file in instructions.py instructions_registry.py instructions_util.py utils.py; do
    curl -fsSL --retry 2 "https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/$version/lm_eval/tasks/ifeval/$file" -o "$scorer/$file"
done
uv pip install --target "$deps" langdetect==1.0.9 immutabledict==4.2.1 nltk==3.9.2
export PYTHONPATH="$deps${PYTHONPATH:+:$PYTHONPATH}"
python "$source_dir/eval_general.py" --output "$root/general-base.json" "$@"
python "$source_dir/eval_general.py" --adapter "$adapter" --output "$root/general-tuned.json" "$@"
