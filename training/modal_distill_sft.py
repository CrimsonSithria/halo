# ruff: noqa: T201
"""Run DeepSeek-distilled Ward Watch SFT (continued from Round 2 messy) and evals on Modal H200."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "ward-watch-distill-sft"
HF_CACHE_VOL = "ward-watch-hf-cache"
RUNS_VOL = "ward-distill-runs"

hf_cache = modal.Volume.from_name(HF_CACHE_VOL, create_if_missing=True)
runs_vol = modal.Volume.from_name(RUNS_VOL, create_if_missing=True)

halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .env(
        {
            "HF_HOME": "/hf-cache",
            "HF_DATASETS_CACHE": "/tmp/hf-datasets",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONPATH": "/app:/app/probe:/workspace",
        }
    )
    .add_local_dir("probe", remote_path="/app/probe")
    .add_local_dir("training", remote_path="/app/training")
)

app = modal.App(APP_NAME)


def _run(cmd: list[str], cwd: str = "/app") -> None:
    print("RUN:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


@app.function(
    image=halo_image,
    gpu="H200",
    timeout=3600,
    volumes={"/hf-cache": hf_cache, "/runs": runs_vol},
)
def train_distill_sft(run_name: str = "distill-v1", smoke_first: bool = True) -> dict:
    """Run preflight + 10-step smoke + 1-epoch SFT from Round 2 messy on DeepSeek-distilled + replay data."""
    t0 = time.time()
    data_dir = Path(f"/tmp/{run_name}-data")
    smoke_dir = Path(f"/tmp/{run_name}-smoke")
    full_dir = Path(f"/tmp/{run_name}-full")
    vol_dir = Path(f"/runs/{run_name}")
    vol_data = vol_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    _run(["cp", str(vol_data / "full.jsonl"), str(data_dir / "full.jsonl")])
    _run(["cp", str(vol_data / "manifest.json"), str(data_dir / "manifest.json")])
    _run(["python", "-B", "/app/training/ward_preflight.py", "--data", str(data_dir), "--halo-mask"])

    cfg = "/app/training/qwen-distill-sft.yaml"
    if smoke_first:
        _run(
            [
                "python",
                "-B",
                "-m",
                "training.run_verify_sft",
                "--data",
                str(data_dir),
                "--output",
                str(smoke_dir),
                "--config",
                cfg,
                "--smoke",
            ]
        )

    _run(
        [
            "python",
            "-B",
            "-m",
            "training.run_verify_sft",
            "--data",
            str(data_dir),
            "--output",
            str(full_dir),
            "--config",
            cfg,
        ]
    )

    _run(["rm", "-rf", str(vol_dir / "adapter")])
    _run(["cp", "-r", str(full_dir / "adapter"), str(vol_dir / "adapter")])
    _run(["cp", str(full_dir / "train_meta.json"), str(vol_dir / "train_meta.json")])
    if smoke_first:
        _run(["cp", str(smoke_dir / "train_meta.json"), str(vol_dir / "smoke_meta.json")])
    runs_vol.commit()
    hf_cache.commit()

    meta = json.loads((vol_dir / "train_meta.json").read_text())
    meta["wall_seconds"] = round(time.time() - t0, 1)
    return meta


@app.function(
    image=halo_image,
    gpu="H200",
    timeout=3600,
    volumes={"/hf-cache": hf_cache, "/runs": runs_vol},
)
def eval_ward_split(run_name: str, split: str, seeds: list[int] | None = None) -> dict:
    """Evaluate the trained adapter on one Ward split across seeds and both prompts."""
    t0 = time.time()
    seeds = seeds or [20261204, 20261205, 20261206]
    adapter_dir = f"/runs/{run_name}/adapter"
    out_path = Path(f"/tmp/{run_name}-{split}.json")
    _run(
        [
            "python",
            "-B",
            "/app/probe/eval_ward.py",
            "--split",
            split,
            "--prompt",
            "plain",
            "careful",
            "--seed",
            *[str(s) for s in seeds],
            "--adapter",
            adapter_dir,
            "--output",
            str(out_path),
        ]
    )
    dest = Path(f"/runs/{run_name}/{split}.json")
    dest.write_text(out_path.read_text())
    runs_vol.commit()
    return {"split": split, "wall_seconds": round(time.time() - t0, 1), "json": out_path.read_text()}


@app.function(
    image=halo_image,
    gpu="H200",
    timeout=4800,
    volumes={"/hf-cache": hf_cache, "/runs": runs_vol},
)
def eval_general_checks(run_name: str) -> dict:
    """Run the 4 general capability checks (base and tuned) in the same job."""
    t0 = time.time()
    adapter_dir = f"/runs/{run_name}/adapter"
    out_dir = Path(f"/tmp/{run_name}-general")
    out_dir.mkdir(parents=True, exist_ok=True)
    _run(["bash", "/app/probe/run_general.sh", str(out_dir), adapter_dir])
    base_txt = (out_dir / "general-base.json").read_text()
    tuned_txt = (out_dir / "general-tuned.json").read_text()
    Path(f"/runs/{run_name}/general-base.json").write_text(base_txt)
    Path(f"/runs/{run_name}/general-tuned.json").write_text(tuned_txt)
    runs_vol.commit()
    return {
        "wall_seconds": round(time.time() - t0, 1),
        "base": base_txt,
        "tuned": tuned_txt,
    }


@app.local_entrypoint()
def main(
    data_dir: str = "/home/ubuntu/distill-data",
    run_name: str = "distill-v1",
    out_dir: str = "results/sft/distill",
    eval_only: bool = False,
):
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    local_data = Path(data_dir)

    if not eval_only:
        print(f"=== Uploading {local_data} to Modal volume {RUNS_VOL}/{run_name}/data ===", flush=True)
        with runs_vol.batch_upload(force=True) as batch:
            batch.put_file(str(local_data / "full.jsonl"), f"{run_name}/data/full.jsonl")
            batch.put_file(str(local_data / "manifest.json"), f"{run_name}/data/manifest.json")
        (out_root / "data-manifest.json").write_text((local_data / "manifest.json").read_text())

        print(f"=== Training {run_name} on Modal H200 (1 GPU) ===", flush=True)
        train_meta = train_distill_sft.remote(run_name=run_name, smoke_first=True)
        (out_root / "train-meta.json").write_text(json.dumps(train_meta, indent=2) + "\n")
        print(
            f"Training done in {train_meta['wall_seconds']}s: steps={train_meta['global_step']} "
            f"loss={train_meta['train_loss']:.4f}",
            flush=True,
        )

    print("=== Launching 4 parallel evals (dev, dev-messy, dev-hard, general; 4 GPUs max) ===", flush=True)
    dev_call = eval_ward_split.spawn(run_name, "dev")
    messy_call = eval_ward_split.spawn(run_name, "dev-messy")
    hard_call = eval_ward_split.spawn(run_name, "dev-hard")
    gen_call = eval_general_checks.spawn(run_name)

    eval_timings = {}
    for split_name, call in (("dev", dev_call), ("dev-messy", messy_call), ("dev-hard", hard_call)):
        res = call.get()
        eval_timings[split_name] = res["wall_seconds"]
        (out_root / f"{split_name}.json").write_text(res["json"])
        d = json.loads(res["json"])
        for p in ("plain", "careful"):
            agg = d["prompts"][p]["aggregate"]["strict_paired_accuracy"]["all"]
            print(
                f"  {split_name} [{p}]: {agg['mean']:.4f} +/- {agg['stdev']:.4f} ({res['wall_seconds']}s)", flush=True
            )

    gen = gen_call.get()
    eval_timings["general"] = gen["wall_seconds"]
    (out_root / "general-base.json").write_text(gen["base"])
    (out_root / "general-tuned.json").write_text(gen["tuned"])
    b_checks = json.loads(gen["base"])["checks"]
    t_checks = json.loads(gen["tuned"])["checks"]
    for k in b_checks:
        print(
            f"  general [{k}]: base={b_checks[k]['correct']}/{b_checks[k]['count']} "
            f"tuned={t_checks[k]['correct']}/{t_checks[k]['count']}",
            flush=True,
        )
    (out_root / "eval-timings.json").write_text(json.dumps(eval_timings, indent=2) + "\n")
