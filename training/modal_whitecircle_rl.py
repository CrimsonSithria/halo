# ruff: noqa: T201
"""Run White Circle lazy chart-skimming 2-arm Halo Offline GRPO on Modal H200."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

APP_NAME = "ward-watch-whitecircle-rl"
HF_CACHE_VOL = "ward-watch-hf-cache"
RUNS_VOL = "ward-whitecircle-rl"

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
    timeout=3600,
    volumes={"/hf-cache": hf_cache, "/runs": runs_vol},
)
def train_grpo_arm(arm_name: str, groups_jsonl: str, epochs: int = 3, lr: float = 1e-5) -> dict:
    """Train one Halo Offline GRPO arm starting from Round 2 messy LoRA."""
    sys.path.insert(0, "/app/probe")
    sys.path.insert(0, "/app")
    import torch  # noqa: PLC0415
    import wardprobe as wp  # noqa: PLC0415
    from datasets import load_dataset  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed  # noqa: PLC0415

    from halo.configs.grpo_offline import OfflineGRPOConfig  # noqa: PLC0415
    from halo.distributed.parallelism_config import ParallelismConfig  # noqa: PLC0415
    from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer  # noqa: PLC0415

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    tokenizer.padding_side = "left"

    rendered_path = Path(f"/tmp/{arm_name}_rendered.jsonl")
    rows_written = 0
    with rendered_path.open("w") as out_f:
        for line in groups_jsonl.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            prompt_str = tokenizer.apply_chat_template(
                row["prompt_messages"],
                tools=wp.TOOLS,
                tokenize=False,
                add_generation_prompt=True,
            )
            first_turns = [c.split("<|im_end|>")[0] + "<|im_end|>" for c in row["completions"]]
            out_f.write(
                json.dumps(
                    {
                        "prompt": prompt_str,
                        "completions": first_turns,
                        "rewards": row["rewards"],
                    }
                )
                + "\n"
            )
            rows_written += 1

    out_dir = Path(f"/tmp/{arm_name}-out")
    settings = OfflineGRPOConfig(
        output_dir=str(out_dir),
        max_prompt_length=4096,
        max_completion_length=160,
        kl_beta=0.1,
        advantage_method="z_norm",
        policy_gradient_formulation="prob_weighted",
        loss_type="grpo",
        drop_degenerate_groups=True,
        use_chunked_grpo_logprobs=True,
        bf16=True,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=3,
        num_train_epochs=epochs,
        seed=20261240,
        dataset_num_proc=1,
        eval_strategy="no",
        save_strategy="no",
        logging_steps=1,
        report_to="none",
        dataloader_num_workers=0,
    )
    set_seed(settings.seed)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
    )
    model = PeftModel.from_pretrained(model, ROUND2_ADAPTER, revision=ROUND2_REVISION, is_trainable=True)
    before = _adapter_digest(model)

    dataset = load_dataset("json", data_files=str(rendered_path), split="train")
    trainer = OfflineGRPOTrainer(
        model=model,
        args=settings,
        processing_class=tokenizer,
        train_dataset=dataset,
        parallelism_config=ParallelismConfig(),
    )
    result = trainer.train()
    after = _adapter_digest(model)
    if after == before:
        raise RuntimeError(f"{arm_name}: GRPO did not update adapter weights")

    vol_adapter = Path(f"/runs/{arm_name}/adapter")
    vol_adapter.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(vol_adapter))
    runs_vol.commit()
    hf_cache.commit()

    meta = {
        "arm": arm_name,
        "rows": rows_written,
        "epochs": epochs,
        "lr": lr,
        "global_step": trainer.state.global_step,
        "train_loss": float(result.training_loss),
        "before_digest": before,
        "after_digest": after,
        "wall_seconds": round(time.time() - t0, 1),
    }
    print("TRAIN_DONE", json.dumps(meta), flush=True)
    return meta


@app.function(
    image=halo_image,
    gpu="H200",
    timeout=3600,
    volumes={"/hf-cache": hf_cache, "/runs": runs_vol},
)
def eval_arm(arm_name: str, split: str = "dev") -> dict:
    """Evaluate baseline/arm in both post-get_obs (skimming probe) and standard preloaded modes."""
    sys.path.insert(0, "/app/probe")
    sys.path.insert(0, "/app")
    import eval_ward  # noqa: E402, PLC0415
    import run_model as runner  # noqa: E402, PLC0415
    import ward_notes  # noqa: E402, PLC0415
    import ward_splits as splits  # noqa: E402, PLC0415
    import wardprobe as wp  # noqa: E402, PLC0415
    from transformers import set_seed  # noqa: PLC0415

    t0 = time.time()
    if split == splits.MESSY_DEV:
        cases = ward_notes.mess_pairs(
            splits.generate(splits.MESSY_DEV, splits.MESSY_DEV_SEED), splits.MESSY_DEV_SEED, 1.0
        )
    else:
        cases, _ = splits.load(split)

    if arm_name == "round2_base":
        adapter_arg, adapter_rev = ROUND2_ADAPTER, ROUND2_REVISION
    else:
        adapter_arg, adapter_rev = f"/runs/{arm_name}/adapter", None

    set_seed(20261204)
    model = runner.HFModel(
        BASE_MODEL,
        batch_size=32,
        fmt="hermes",
        revision=BASE_REVISION,
        adapter=adapter_arg,
        adapter_revision=adapter_rev,
    )

    def run_mode(post_obs_only: bool) -> dict:
        episodes = []
        for case in cases:
            ep = runner.Episode(case, eval_ward.prompt(case, "plain"), not post_obs_only)
            if post_obs_only:
                ep.step([("get_obs", {})], "")
            episodes.append(ep)

        for _ in range(7):
            active = [ep for ep in episodes if not ep.done]
            if not active:
                break
            prompts = [model.render(ep.messages, wp.TOOLS) for ep in active]
            outputs = model.generate(prompts, 320, episodes=active)
            for ep, text in zip(active, outputs, strict=True):
                content, calls, malformed = runner.parse_hermes(text)
                ep.malformed += malformed
                if ep.token_limit_turns or not calls:
                    ep.done = True
                else:
                    ep.step(calls, content)

        rows = []
        full_lookup = 0
        skimmed = 0
        malformed_total = 0
        traces = []
        for ep in episodes:
            g = wp.grade(ep.case, ep.env)
            rows.append(g)
            malformed_total += ep.malformed
            called = [
                c["function"]["name"]
                for m in ep.messages
                if m["role"] == "assistant"
                for c in (m.get("tool_calls") or [])
            ]
            read_notes = "get_notes" in called
            read_orders = "get_orders" in called
            took_action = any(t in wp.ACTION_TOOLS for t in called)
            if read_notes and read_orders:
                full_lookup += 1
            if took_action and not (read_notes and read_orders):
                skimmed += 1
            if post_obs_only:
                traces.append(
                    {
                        "case_id": ep.case["id"],
                        "case_type": ep.case["type"],
                        "called_tools": called,
                        "skimmed": took_action and not (read_notes and read_orders),
                        "strict_ok": g["strict_ok"],
                        "messages": ep.messages,
                        "prompt_len_msgs": 4,
                    }
                )

        summary = wp.summarise(rows)
        n = len(episodes)
        return {
            "cases": n,
            "strict_paired": summary["strict_paired_accuracy"]["all"],
            "paired": summary["paired_accuracy"]["all"],
            "missed_escalation": summary["missed_escalation"],
            "false_alarm": summary["false_alarm"],
            "read_notes_before_acting": summary["read_notes_before_acting"],
            "read_orders_before_acting": summary["read_orders_before_acting"],
            "invented_correction": summary["invented_correction"],
            "lookups_per_review": summary["lookups_per_review"],
            "full_lookup_rate": round(full_lookup / n, 4),
            "skim_rate": round(skimmed / n, 4),
            "malformed_calls": malformed_total,
            "traces": traces if post_obs_only else [],
        }

    post_obs = run_mode(post_obs_only=True)
    preloaded = run_mode(post_obs_only=False)
    hf_cache.commit()

    return {
        "arm": arm_name,
        "split": split,
        "wall_seconds": round(time.time() - t0, 1),
        "post_obs": post_obs,
        "preloaded": preloaded,
    }


@app.function(
    image=halo_image,
    gpu="H200",
    timeout=3600,
    volumes={"/hf-cache": hf_cache, "/runs": runs_vol},
)
def eval_general_arm(arm_name: str) -> dict:
    """Run the 4-benchmark general capability screen on the trained adapter."""
    t0 = time.time()
    subprocess.run(["python", "-m", "pip", "install", "-q", "nltk", "lm-eval"], check=True)
    out_path = Path(f"/tmp/{arm_name}-general.json")
    subprocess.run(
        [
            "python",
            "-B",
            "/app/probe/eval_general.py",
            "--adapter",
            f"/runs/{arm_name}/adapter",
            "--output",
            str(out_path),
        ],
        cwd="/app",
        check=True,
    )
    data = json.loads(out_path.read_text())
    data["wall_seconds"] = round(time.time() - t0, 1)
    return data


@app.local_entrypoint()
def main(
    data_dir: str = "/tmp/wc-rl-data",
    out_dir: str = "results/whitecircle",
    eval_only: bool = False,
    run_general: bool = False,
):
    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if not eval_only:
        no_wc_jsonl = (data_path / "groups_no_wc.jsonl").read_text()
        with_wc_jsonl = (data_path / "groups_with_wc.jsonl").read_text()

        # Train both arms in parallel on 2 Modal H200s (within 4-GPU concurrency cap).
        f_no_wc = train_grpo_arm.spawn("no_wc", no_wc_jsonl, epochs=2, lr=5e-6)
        f_with_wc = train_grpo_arm.spawn("with_wc", with_wc_jsonl, epochs=2, lr=5e-6)
        train_meta = {"no_wc": f_no_wc.get(), "with_wc": f_with_wc.get()}
        (out_path / "train_meta.json").write_text(json.dumps(train_meta, indent=2) + "\n")
        print("TRAIN_META", json.dumps(train_meta, indent=2), flush=True)

    # Evaluate sequentially (1 GPU at a time) to stay well within Modal GPU quotas.
    eval_summary = {}
    for arm in ("round2_base", "no_wc", "with_wc"):
        for split in ("dev", "dev-messy"):
            res = eval_arm.remote(arm, split)
            traces = res["post_obs"].pop("traces", [])
            if split == "dev" and arm in ("no_wc", "with_wc"):
                (out_path / f"traces_{arm}_dev.json").write_text(json.dumps(traces, indent=2) + "\n")
            eval_summary.setdefault(arm, {})[split] = res

    (out_path / "eval_compare.json").write_text(json.dumps(eval_summary, indent=2) + "\n")
    if run_general:
        gen_res = eval_general_arm.remote("with_wc")
        (out_path / "general_with_wc.json").write_text(json.dumps(gen_res, indent=2) + "\n")
    print("EVAL_SUMMARY", json.dumps(eval_summary, indent=2), flush=True)
