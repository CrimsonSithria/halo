# ruff: noqa: T201
"""Continue Ward Watch LoRA SFT from Qwen Round 2 messy using Halo's DistributedSFTTrainer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig

from halo.data.chat_render import render_conversation
from halo.data.collators.packing import DataCollatorForCompletionOnlyLMWithPacking
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.sft import DistributedSFTTrainer
from training.ward_preflight import mask_audit


def adapter_digest(model) -> str:
    return hashlib.sha256(
        b"".join(
            value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            for _, value in sorted(model.named_parameters())
            if value.requires_grad
        )
    ).hexdigest()


def build_tokenized_dataset(tok, jsonl_path: Path, max_length: int) -> tuple[Dataset, dict]:
    rows = []
    lengths = []
    first_raw = None
    with jsonl_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if first_raw is None:
                first_raw = row
            text = render_conversation(tok, row["messages"], row, conversation_field="messages", tools_field="tools")
            ids = tok(text, add_special_tokens=False)["input_ids"]
            if len(ids) > max_length:
                raise ValueError(f"Row {row['id']} has {len(ids)} tokens > max_length {max_length}")
            rows.append({"input_ids": ids, "seq_lengths": [len(ids)]})
            lengths.append(len(ids))
    lengths.sort()
    stats = {
        "rows": len(lengths),
        "min": lengths[0],
        "median": lengths[len(lengths) // 2],
        "p95": lengths[int(len(lengths) * 0.95)],
        "max": lengths[-1],
        "max_length": max_length,
        "mask_audit": mask_audit(tok, first_raw),
    }
    return Dataset.from_list(rows), stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--config", type=Path, default=Path(__file__).with_name("qwen-verify-sft.yaml"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    data_path = args.data / "full.jsonl"
    manifest = json.loads((args.data / "manifest.json").read_text())["variants"]["full"]
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("Training data SHA-256 mismatch")

    model_id = cfg.pop("model_name_or_path")
    revision = cfg.pop("model_revision")
    init_adapter = cfg.pop("init_adapter")
    init_adapter_revision = cfg.pop("init_adapter_revision", None)
    assistant_template = cfg.pop("assistant_message_template")
    max_length = int(cfg.pop("max_length", 4096))

    args.output.mkdir(parents=True, exist_ok=True)
    adapter_out = args.output / "adapter"
    cfg["output_dir"] = str(args.output / "checkpoints")
    if args.smoke:
        cfg.update(max_steps=10, warmup_steps=0, save_strategy="steps", save_steps=10)

    cfg["dataset_kwargs"] = {"skip_prepare_dataset": True}
    sft_config = SFTConfig(**cfg)
    set_seed(sft_config.seed)

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_ds, preflight = build_tokenized_dataset(tok, data_path, max_length)
    print("PREFLIGHT", json.dumps(preflight), flush=True)

    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
    )
    model = PeftModel.from_pretrained(base, init_adapter, revision=init_adapter_revision, is_trainable=True)
    if not model.peft_config or any("lora_" not in n for n, p in model.named_parameters() if p.requires_grad):
        raise ValueError("Expected trainable plain LoRA weights only")
    if model.num_parameters(only_trainable=True) == 0:
        raise ValueError("No trainable LoRA weights found")

    before = adapter_digest(model)
    collator = DataCollatorForCompletionOnlyLMWithPacking(assistant_template, tok, train_on_last_assistant_only=False)
    trainer = DistributedSFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        processing_class=tok,
        data_collator=collator,
        parallelism_config=ParallelismConfig(),
    )
    train_result = trainer.train()
    after = adapter_digest(model)
    if after == before:
        raise ValueError("Verify-loop SFT did not update the adapter weights")

    trainer.save_model(str(adapter_out))
    meta = {
        "base_model": model_id,
        "base_revision": revision,
        "init_adapter": init_adapter,
        "init_adapter_revision": init_adapter_revision,
        "data_sha256": manifest["sha256"],
        "smoke": args.smoke,
        "global_step": trainer.state.global_step,
        "train_loss": float(train_result.training_loss),
        "adapter_digest_before": before,
        "adapter_digest_after": after,
        "preflight": preflight,
    }
    (args.output / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("VERIFY_SFT_DONE", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
