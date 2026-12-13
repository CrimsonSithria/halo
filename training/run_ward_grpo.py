# ruff: noqa: T201
"""Run Halo offline GRPO over one-turn rollouts from an existing PEFT adapter."""

import argparse
import hashlib
from pathlib import Path

import eval_ward
import torch
import yaml
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer


def adapter_digest(model):
    return hashlib.sha256(
        b"".join(
            value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            for _, value in sorted(model.named_parameters())
            if value.requires_grad
        )
    ).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--groups", type=Path, required=True)
    ap.add_argument("--adapter", required=True, help="local adapter dir or Hub repo id")
    ap.add_argument("--adapter-revision", default=None)
    ap.add_argument("--config", type=Path, default=Path(__file__).with_name("qwen-grpo.yaml"))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="YAML-typed config overrides")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    config = yaml.safe_load(args.config.read_text())
    for item in args.set:
        key, _, value = item.partition("=")
        config[key] = yaml.safe_load(value)
    config.update(output_dir=str(args.output))
    if args.smoke:
        config.update(max_steps=10, warmup_steps=0, save_steps=10)
    settings = OfflineGRPOConfig(**config)
    set_seed(settings.seed)
    model_id, revision = eval_ward.DEFAULT_MODEL, eval_ward.QWEN_REVISION
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
    )
    model = PeftModel.from_pretrained(model, args.adapter, revision=args.adapter_revision, is_trainable=True)
    if not model.peft_config or any("lora_" not in name for name, p in model.named_parameters() if p.requires_grad):
        raise ValueError("Expected trainable plain LoRA weights only")
    if model.num_parameters(only_trainable=True) == 0:
        raise ValueError("No trainable LoRA weights")
    before = adapter_digest(model)
    training = load_dataset("json", data_files=str(args.groups), split="train")
    trainer = OfflineGRPOTrainer(
        model=model,
        args=settings,
        processing_class=tokenizer,
        train_dataset=training,
        parallelism_config=ParallelismConfig(),
    )
    trainer.train()
    after = adapter_digest(model)
    if after == before:
        raise ValueError("GRPO did not update the adapter")
    trainer.save_model(str(args.output / "final"))
    print(f"GRPO_ADAPTER_UPDATED steps={trainer.state.global_step} before={before} after={after}", flush=True)


if __name__ == "__main__":
    main()
