# ruff: noqa: T201
"""Run explicit verify-loop Ward Watch SFT and full evaluation on Modal H200 credits."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import modal

APP_NAME = "ward-watch-verify-loop"
HF_CACHE_VOL = "ward-watch-hf-cache"
RUNS_VOL = "ward-verify-runs"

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
def train_verify_loop(run_name: str = "verify-v1", smoke_first: bool = True) -> dict:
    """Generate verify-loop data, run preflight + 10-step smoke + full SFT from Round 2 messy."""
    t0 = time.time()
    data_dir = Path(f"/tmp/{run_name}-data")
    smoke_dir = Path(f"/tmp/{run_name}-smoke")
    full_dir = Path(f"/tmp/{run_name}-full")
    vol_dir = Path(f"/runs/{run_name}")
    vol_dir.mkdir(parents=True, exist_ok=True)

    _run(["python", "-B", "-m", "training.ward_verify", "--out", str(data_dir), "--messy-frac", "0.3"])
    _run(["python", "-B", "/app/training/ward_preflight.py", "--data", str(data_dir), "--halo-mask"])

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
                "--smoke",
            ]
        )

    _run(["python", "-B", "-m", "training.run_verify_sft", "--data", str(data_dir), "--output", str(full_dir)])

    # Persist manifest, train metadata, and final adapter to the Modal volume.
    _run(["cp", "-r", str(full_dir / "adapter"), str(vol_dir / "adapter")])
    _run(["cp", str(full_dir / "train_meta.json"), str(vol_dir / "train_meta.json")])
    _run(["cp", str(data_dir / "manifest.json"), str(vol_dir / "data-manifest.json")])
    if smoke_first:
        _run(["cp", str(smoke_dir / "train_meta.json"), str(vol_dir / "smoke_meta.json")])
    runs_vol.commit()
    hf_cache.commit()

    meta = json.loads((vol_dir / "train_meta.json").read_text())
    meta["wall_seconds"] = round(time.time() - t0, 1)
    meta["manifest"] = json.loads((vol_dir / "data-manifest.json").read_text())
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
    timeout=3600,
    volumes={"/hf-cache": hf_cache, "/runs": runs_vol},
)
def audit_hard_agreement(run_name: str, seed: int = 20261204) -> dict:
    """Run one greedy pass on dev-hard capturing raw pre-action generations to check reasoning/action agreement."""
    sys.path.insert(0, "/app/probe")
    sys.path.insert(0, "/app")
    import eval_ward  # noqa: PLC0415
    import run_model as runner  # noqa: PLC0415
    import ward_hard  # noqa: PLC0415
    import wardprobe as wp  # noqa: PLC0415
    from transformers import set_seed  # noqa: PLC0415

    from training.ward_verify import check_reasoning_agreement  # noqa: PLC0415

    adapter_dir = f"/runs/{run_name}/adapter"
    cases, _ = ward_hard.load()
    set_seed(seed)
    model = runner.HFModel(
        eval_ward.DEFAULT_MODEL,
        32,
        "hermes",
        revision=eval_ward.QWEN_REVISION,
        adapter=adapter_dir,
        device="cuda",
    )

    report = {}
    for prompt_name in ("plain", "careful"):
        episodes = [runner.Episode(c, eval_ward.prompt(c, prompt_name), False) for c in cases]
        active = list(episodes)
        raw_turns: dict[str, list[dict]] = {c["id"]: [] for c in cases}
        for _ in range(7):
            if not active:
                break
            prompts = [model.render(ep.messages, wp.TOOLS) for ep in active]
            outputs = model.generate(prompts, 320)
            nxt = []
            for ep, text in zip(active, outputs, strict=True):
                content, calls, malformed = runner.parse_hermes(text)
                if calls and calls[0][0] not in wp.READ_TOOLS:
                    agreement = check_reasoning_agreement(content, calls)
                    raw_turns[ep.case["id"]].append(
                        {
                            "content": content,
                            "calls": calls,
                            "malformed": malformed,
                            "agreement": agreement,
                        }
                    )
                if malformed:
                    ep.malformed += malformed
                if calls:
                    ep.step(calls, content)
                    nxt.append(ep)
                else:
                    ep.messages.append({"role": "assistant", "content": content})
            active = nxt

        mutating_turns = [t for turns in raw_turns.values() for t in turns]
        has_timeline = sum(t["agreement"]["has_timeline"] for t in mutating_turns)
        has_action = sum(t["agreement"]["has_action_line"] for t in mutating_turns)
        agreed = sum(t["agreement"]["agreed"] for t in mutating_turns)
        disagreements = [
            {"id": cid, "content": t["content"], "calls": t["calls"], "agreement": t["agreement"]}
            for cid, turns in raw_turns.items()
            for t in turns
            if not t["agreement"]["agreed"]
        ]
        # Sample 12 cases (4 per family) for human/log inspection.
        samples = {}
        for fam in ward_hard.FAMILIES:
            fam_ids = [c["id"] for c in cases if c["type"] == fam][:4]
            samples[fam] = {cid: raw_turns[cid] for cid in fam_ids}
        report[prompt_name] = {
            "total_mutating_turns": len(mutating_turns),
            "has_timeline": has_timeline,
            "has_action_line": has_action,
            "agreed": agreed,
            "agreement_rate": round(agreed / len(mutating_turns), 4) if mutating_turns else 0.0,
            "disagreements_count": len(disagreements),
            "disagreements_sample": disagreements[:10],
            "samples": samples,
        }

    out = Path(f"/runs/{run_name}/hard-agreement.json")
    out.write_text(json.dumps(report, indent=2) + "\n")
    runs_vol.commit()
    return report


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
def main(run_name: str = "verify-v1", out_dir: str = "results/sft/verify", general_only: bool = False):
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if general_only:
        print(f"=== Running 4 general checks for {run_name} on Modal H200 ===", flush=True)
        gen = eval_general_checks.remote(run_name)
        (out_root / "general-base.json").write_text(gen["base"])
        (out_root / "general-tuned.json").write_text(gen["tuned"])
        b_checks = json.loads(gen["base"])["checks"]
        t_checks = json.loads(gen["tuned"])["checks"]
        for k in b_checks:
            print(
                f"  general [{k}]: base={b_checks[k]['correct']}/{b_checks[k]['count']} tuned={t_checks[k]['correct']}/{t_checks[k]['count']}"
            )
        return

    print(f"=== Training {run_name} on Modal H200 ===", flush=True)
    train_meta = train_verify_loop.remote(run_name=run_name, smoke_first=True)
    (out_root / "data-manifest.json").write_text(json.dumps(train_meta["manifest"], indent=2) + "\n")
    (out_root / "train-meta.json").write_text(
        json.dumps({k: v for k, v in train_meta.items() if k != "manifest"}, indent=2) + "\n"
    )
    print(
        f"Training done in {train_meta['wall_seconds']}s: steps={train_meta['global_step']} "
        f"loss={train_meta['train_loss']:.4f}",
        flush=True,
    )

    print("=== Launching parallel evals (dev, dev-messy, dev-hard, agreement, general) ===", flush=True)
    dev_call = eval_ward_split.spawn(run_name, "dev")
    messy_call = eval_ward_split.spawn(run_name, "dev-messy")
    hard_call = eval_ward_split.spawn(run_name, "dev-hard")
    agree_call = audit_hard_agreement.spawn(run_name)
    gen_call = eval_general_checks.spawn(run_name)

    for split_name, call in (("dev", dev_call), ("dev-messy", messy_call), ("dev-hard", hard_call)):
        res = call.get()
        (out_root / f"{split_name}.json").write_text(res["json"])
        d = json.loads(res["json"])
        for p in ("plain", "careful"):
            agg = d["prompts"][p]["aggregate"]["strict_paired_accuracy"]["all"]
            print(f"  {split_name} [{p}]: {agg['mean']:.4f} +/- {agg['stdev']:.4f} ({res['wall_seconds']}s)")

    agree = agree_call.get()
    (out_root / "hard-agreement.json").write_text(json.dumps(agree, indent=2) + "\n")
    for p in ("plain", "careful"):
        a = agree[p]
        print(
            f"  hard-agreement [{p}]: timeline={a['has_timeline']}/{a['total_mutating_turns']} "
            f"agreed={a['agreed']}/{a['total_mutating_turns']} ({a['agreement_rate']:.1%})"
        )

    gen = gen_call.get()
    (out_root / "general-base.json").write_text(gen["base"])
    (out_root / "general-tuned.json").write_text(gen["tuned"])
    b_checks = json.loads(gen["base"])["checks"]
    t_checks = json.loads(gen["tuned"])["checks"]
    for k in b_checks:
        print(
            f"  general [{k}]: base={b_checks[k]['correct']}/{b_checks[k]['count']} tuned={t_checks[k]['correct']}/{t_checks[k]['count']}"
        )
