# ruff: noqa: T201
"""Launch the committed Ward SFT recipe inside the public Halo image."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import yaml


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--config", type=Path, default=Path(__file__).with_name("qwen-sft.yaml"))
    ap.add_argument(
        "--variant", default="full", choices=("full", "single-policy", "no-twins", "complete-charts", "no-notes")
    )
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    config = yaml.safe_load(args.config.read_text())
    path = args.data / f"{args.variant}.jsonl"
    manifest = json.loads((args.data / "manifest.json").read_text())["variants"][args.variant]
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError(f"Training data hash mismatch for {args.variant}")
    config.update(dataset=str(path), output_dir=str(args.output / "adapter"))
    from ward_preflight import load_tokenizer, uses_mistral  # noqa: PLC0415

    if uses_mistral(config):
        tok = load_tokenizer(config)
        config.update(chat_template=tok.chat_template, force_chat_template=True)
    if args.smoke:
        config.update(max_steps=10, warmup_steps=0, save_strategy="steps", save_steps=10)
        from ward_preflight import audit_configured_mask  # noqa: PLC0415

        with path.open() as stream:
            print("mask audit:", json.dumps(audit_configured_mask(config, json.loads(next(stream)))), flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    resolved = args.output / "config.yaml"
    resolved.write_text(yaml.safe_dump(config))
    subprocess.run(["halo", "launch", "sft", str(resolved), "-n", "1"], check=True)


if __name__ == "__main__":
    main()
