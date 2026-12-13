# ruff: noqa: T201
"""Train a Round 2 messy LoRA on any Hermes-format base and gate it on Modal H200.

Runs training/sft_gate.sh unchanged (data, SFT, dev/held-out evals, general screens) and copies the
adapter, configs, logs and JSON reports back to results/candidates/<label>/.

    modal run training/modal_sft_gate.py --label qwen3-8b-r2messy-v2 --model Qwen/Qwen3-8B --revision <sha> \
        --env '{"LR": "5e-5"}'

Outputs also persist in the Modal Volume ward-watch-candidates under <label>/, so a run launched with
--detach survives the launching machine going away; fetch it later with
`modal volume get ward-watch-candidates <label> results/candidates/`.

Set WARD_TREE to another checkout's root (for example an ft-mistral tree from git archive) to ship its probe/ and
training/ instead, and --script to the job script to run, for example training/sft_gate_mistral.sh.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import tarfile
from pathlib import Path

import modal

TREE = os.environ.get("WARD_TREE", ".")
app = modal.App("ward-watch-sft-gate")
hf_cache = modal.Volume.from_name("ward-watch-hf-cache", create_if_missing=True)
candidates = modal.Volume.from_name("ward-watch-candidates", create_if_missing=True)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .env({"HF_HOME": "/hf-cache", "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(f"{TREE}/probe", remote_path="/app/probe", ignore=["**/__pycache__/**"])
    .add_local_dir(f"{TREE}/training", remote_path="/app/training", ignore=["**/__pycache__/**"])
    .add_local_dir("synthetic", remote_path="/app/synthetic")
    .add_local_dir("training", remote_path="/app/jobs", ignore=["**/__pycache__/**"])
)


@app.function(image=image, gpu="H200", timeout=6 * 3600, volumes={"/hf-cache": hf_cache, "/candidates": candidates})
def sft_gate(label: str, model: str, revision: str, env: dict, script: str) -> bytes:
    run_env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_TOKEN", "HUGGING_FACE"))}
    run_env.update(env, BT_CHECKPOINT_DIR=f"/candidates/{label}")
    job = f"/app/jobs/{Path(script).name}"
    subprocess.run(["bash", job, label, model, revision], cwd="/app", env=run_env, check=False)
    hf_cache.commit()
    candidates.commit()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(f"/candidates/{label}", arcname=label)
    return buf.getvalue()


@app.local_entrypoint()
def main(
    label: str,
    model: str = "",
    revision: str = "",
    env: str = "{}",
    script: str = "training/sft_gate.sh",
    out_dir: str = "results/candidates",
):
    blob = sft_gate.remote(label, model, revision, json.loads(env), script)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        tar.extractall(out_dir, filter="data")
    print("WROTE", Path(out_dir, label))
