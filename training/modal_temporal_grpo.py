# ruff: noqa: T201
"""Run hard temporal-ordering GRPO from Qwen Round 2 messy and full evals on Modal H200."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

APP_NAME = "ward-watch-temporal-grpo"
HF_CACHE_VOL = "ward-watch-hf-cache"
RUNS_VOL = "ward-temporal-grpo-runs"

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
ROUND2_ADAPTER = "saaaxxx/ward-watch-round2-messy"
ROUND2_REVISION = "b2a31f978778bc06d43e841574b59aa91cc79b0d"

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


def _adapter_digest(model) -> str:
    import torch  # noqa: PLC0415

    return hashlib.sha256(
        b"".join(
            value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            for _, value in sorted(model.named_parameters())
            if value.requires_grad
        )
    ).hexdigest()


@app.function(
    image=halo_image,
    gpu="H200",
    timeout=5400,
    volumes={"/hf-cache": hf_cache, "/runs": runs_vol},
)
def collect_and_train_grpo(
    run_name: str = "temporal-grpo-v1",
    seed: int = 20261250,
    o2_pairs: int = 96,
    review_pairs: int = 96,
    vital_pairs: int = 48,
    composed_pairs: int = 48,
    group_size: int = 8,
    temperature: float = 1.0,
    messy_frac: float = 0.3,
    kl_beta: float = 0.04,
    lr: float = 5e-6,
    epochs: int = 1,
    collect_only: bool = False,
    smoke_first: bool = True,
) -> dict:
    """Collect on-policy temporal rollouts from Round 2 messy and run Halo OfflineGRPOTrainer."""
    sys.path.insert(0, "/app/probe")
    sys.path.insert(0, "/app")
    import torch  # noqa: PLC0415
    import yaml  # noqa: PLC0415
    from datasets import load_dataset  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed  # noqa: PLC0415

    from halo.configs.grpo_offline import OfflineGRPOConfig  # noqa: PLC0415
    from halo.distributed.parallelism_config import ParallelismConfig  # noqa: PLC0415
    from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer  # noqa: PLC0415

    t0 = time.time()
    rollout_dir = Path(f"/tmp/{run_name}-rollouts")
    vol_dir = Path(f"/runs/{run_name}")
    vol_dir.mkdir(parents=True, exist_ok=True)

    _run(
        [
            "python",
            "-B",
            "-m",
            "training.ward_temporal_grpo",
            "--out",
            str(rollout_dir),
            "--seed",
            str(seed),
            "--o2-pairs",
            str(o2_pairs),
            "--review-pairs",
            str(review_pairs),
            "--vital-pairs",
            str(vital_pairs),
            "--composed-pairs",
            str(composed_pairs),
            "--messy-frac",
            str(messy_frac),
            "--group-size",
            str(group_size),
            "--temperature",
            str(temperature),
            "--adapter",
            ROUND2_ADAPTER,
            "--adapter-revision",
            ROUND2_REVISION,
        ]
    )
    collect_secs = round(time.time() - t0, 1)
    manifest = json.loads((rollout_dir / "manifest.json").read_text())
    (vol_dir / "rollout-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    _run(["cp", str(rollout_dir / "groups.jsonl"), str(vol_dir / "groups.jsonl")])
    runs_vol.commit()
    hf_cache.commit()

    if collect_only:
        return {"collect_seconds": collect_secs, "manifest": manifest}

    t_train = time.time()
    base_cfg = yaml.safe_load(Path("/app/training/qwen-temporal-grpo.yaml").read_text())
    base_cfg.update(kl_beta=kl_beta, learning_rate=lr, num_train_epochs=epochs, seed=seed)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    tokenizer.padding_side = "left"
    training_ds = load_dataset("json", data_files=str(rollout_dir / "groups.jsonl"), split="train")

    def run_grpo(out_path: Path, is_smoke: bool) -> tuple[dict, PeftModel]:
        cfg = dict(base_cfg, output_dir=str(out_path))
        if is_smoke:
            cfg.update(max_steps=10, warmup_steps=0, save_strategy="no")
        settings = OfflineGRPOConfig(**cfg)
        set_seed(settings.seed)
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            revision=BASE_REVISION,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="cuda",
        )
        model = PeftModel.from_pretrained(model, ROUND2_ADAPTER, revision=ROUND2_REVISION, is_trainable=True)
        if not model.peft_config or any(
            "lora_" not in name for name, p in model.named_parameters() if p.requires_grad
        ):
            raise ValueError("Expected trainable plain LoRA weights only")
        before = _adapter_digest(model)
        trainer = OfflineGRPOTrainer(
            model=model,
            args=settings,
            processing_class=tokenizer,
            train_dataset=training_ds,
            parallelism_config=ParallelismConfig(),
        )
        result = trainer.train()
        after = _adapter_digest(model)
        if after == before:
            raise RuntimeError("GRPO did not update adapter weights")
        info = {
            "global_step": trainer.state.global_step,
            "train_loss": float(result.training_loss),
            "before_digest": before,
            "after_digest": after,
            "kl_beta": kl_beta,
            "learning_rate": lr,
            "epochs": epochs,
            "rows": len(training_ds),
        }
        return info, trainer

    smoke_meta = None
    if smoke_first:
        smoke_meta, _ = run_grpo(Path(f"/tmp/{run_name}-smoke"), is_smoke=True)
        print("SMOKE_DONE", json.dumps(smoke_meta), flush=True)
        torch.cuda.empty_cache()

    full_meta, trainer = run_grpo(Path(f"/tmp/{run_name}-full"), is_smoke=False)
    adapter_dir = vol_dir / "adapter"
    _run(["rm", "-rf", str(adapter_dir)])
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_dir))
    full_meta["collect_seconds"] = collect_secs
    full_meta["train_seconds"] = round(time.time() - t_train, 1)
    full_meta["wall_seconds"] = round(time.time() - t0, 1)
    full_meta["smoke_meta"] = smoke_meta
    (vol_dir / "train-meta.json").write_text(json.dumps(full_meta, indent=2) + "\n")
    runs_vol.commit()
    hf_cache.commit()
    print("FULL_TRAIN_DONE", json.dumps(full_meta), flush=True)
    return {"train_meta": full_meta, "manifest": manifest}


@app.function(
    image=halo_image,
    gpu="H200",
    timeout=3600,
    volumes={"/hf-cache": hf_cache, "/runs": runs_vol},
)
def eval_ward_split(run_name: str, split: str, seeds: list[int] | None = None) -> dict:
    """Evaluate the trained GRPO adapter on one Ward split across seeds and both prompts."""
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
    run_name: str = "temporal-grpo-v1",
    out_dir: str = "results/sft/temporal-grpo",
    seed: int = 20261250,
    kl_beta: float = 0.04,
    lr: float = 5e-6,
    epochs: int = 1,
    collect_only: bool = False,
    eval_only: bool = False,
):
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if not eval_only:
        print(f"=== Running {run_name} on Modal H200 (1 GPU) ===", flush=True)
        res = collect_and_train_grpo.remote(
            run_name=run_name,
            seed=seed,
            kl_beta=kl_beta,
            lr=lr,
            epochs=epochs,
            collect_only=collect_only,
            smoke_first=True,
        )
        (out_root / "rollout-manifest.json").write_text(json.dumps(res["manifest"], indent=2) + "\n")
        if collect_only:
            print("Collect-only done:", json.dumps(res["manifest"]["groups"]), flush=True)
            return
        (out_root / "train-meta.json").write_text(json.dumps(res["train_meta"], indent=2) + "\n")
        print(
            f"Training done in {res['train_meta']['wall_seconds']}s: steps={res['train_meta']['global_step']} "
            f"loss={res['train_meta']['train_loss']:.4f}",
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
