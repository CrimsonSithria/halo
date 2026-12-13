# ruff: noqa: T201
"""Score the four frozen test splits once per model on Modal H200, with no Hub credentials.

Each (model, split) pair runs ``eval_ward.py`` unchanged with plain and careful prompts and the three
model seeds, in its own container. Qwen rows use this branch's ``probe/``; Ministral rows use the
``ft-mistral`` branch's ``probe/`` (its Mistral tool format), passed in as ``WARD_MISTRAL_PROBE``.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "ward-watch-eval-heldout"
HF_CACHE_VOL = "ward-watch-hf-cache"
SPLITS = ("test-fresh", "test-hospitals", "test-situations", "test-messy")
SEEDS = ("20261204", "20261205", "20261206")

QWEN = ["--model", "Qwen/Qwen3-4B-Instruct-2507", "--revision", "cdbee75f17c01a7cc42f958dc650907174af0554"]
MINISTRAL = [
    "--model",
    "mistralai/Ministral-3-8B-Instruct-2512-BF16",
    "--revision",
    "fb3313d27dd71163eb24636a1845883489b542f2",
]
MODELS = {
    "qwen3-4b-base": ("probe", QWEN),
    "qwen3-4b-round2-messy": (
        "probe",
        [
            *QWEN,
            "--adapter",
            "saaaxxx/ward-watch-round2-messy",
            "--adapter-revision",
            "b2a31f978778bc06d43e841574b59aa91cc79b0d",
        ],
    ),
    "ministral-3-8b-base": ("probe_mistral", MINISTRAL),
    "ministral-3-8b-dolly-v1": (
        "probe_mistral",
        [
            *MINISTRAL,
            "--adapter",
            "saaaxxx/ward-watch-ministral-dolly-v1",
            "--adapter-revision",
            "946094cdb9650c38bdfdc098c619cbe1f0113741",
        ],
    ),
}

hf_cache = modal.Volume.from_name(HF_CACHE_VOL, create_if_missing=True)

halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .env({"HF_HOME": "/hf-cache", "HF_DATASETS_CACHE": "/tmp/hf-datasets", "HF_HUB_DISABLE_TELEMETRY": "1"})
    .add_local_dir("probe", remote_path="/app/probe")
    .add_local_dir(os.environ.get("WARD_MISTRAL_PROBE", "probe"), remote_path="/app/probe_mistral")
)

app = modal.App(APP_NAME)


@app.function(image=halo_image, gpu="H200", timeout=3600, volumes={"/hf-cache": hf_cache})
def run_eval(label: str, split: str) -> dict:
    tree, model_args = MODELS[label]
    out = Path(f"/tmp/{label}-{split}.json")
    cmd = [
        "python",
        "-B",
        f"/app/{tree}/eval_ward.py",
        *model_args,
        "--split",
        split,
        "--prompt",
        "plain",
        "careful",
        "--seed",
        *SEEDS,
        "--output",
        str(out),
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_TOKEN", "HUGGING_FACE"))}
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=f"/app/{tree}", env=env, capture_output=True, text=True, check=False)
    hf_cache.commit()
    if proc.returncode:
        return {"label": label, "split": split, "error": proc.stderr[-4000:], "cmd": cmd}
    report = json.loads(out.read_text())
    report["heldout_job"] = {"label": label, "cmd": cmd, "wall_seconds": round(time.time() - t0, 1), "gpu": "H200"}
    return report


@app.local_entrypoint()
def main(out_dir: str = "results/heldout", labels: str = ",".join(MODELS)):
    jobs = [(label, split) for label in labels.split(",") for split in SPLITS]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for result in run_eval.starmap(jobs, order_outputs=False):
        name = result["heldout_job"]["label"] if "heldout_job" in result else result["label"]
        split = result["split"]
        if "error" in result:
            print("HELDOUT_ERROR", name, split, result["error"], flush=True)
            continue
        Path(out_dir, f"{name}--{split}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        agg = {p: r["aggregate"]["strict_paired_accuracy"]["all"]["mean"] for p, r in result["prompts"].items()}
        print("HELDOUT", name, split, json.dumps(agg), result["heldout_job"]["wall_seconds"], flush=True)
