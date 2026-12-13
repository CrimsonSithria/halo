# ruff: noqa: T201
"""Merge LoRA adapters of one base into a single exact LoRA: the weighted sum of their weight updates.

usage: merge_lora_soup.py OUT_DIR WEIGHT:ADAPTER_DIR [WEIGHT:ADAPTER_DIR ...]

Each adapter's update is scale_i * B_i @ A_i. The merged adapter stacks the A matrices along the rank
axis and the weighted B matrices along theirs, so B @ A equals the weighted sum with no approximation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main():
    out, parts = Path(sys.argv[1]), [(float(w), Path(p)) for w, p in (a.split(":", 1) for a in sys.argv[2:])]
    configs = [json.loads((p / "adapter_config.json").read_text()) for _, p in parts]
    tensors = [load_file(p / "adapter_model.safetensors") for _, p in parts]
    for c in configs:
        if c.get("use_rslora") or c["base_model_name_or_path"] != configs[0]["base_model_name_or_path"]:
            raise ValueError("adapters must share a base model and use plain LoRA scaling")
    if any(set(t) != set(tensors[0]) for t in tensors):
        raise ValueError("adapters must target the same modules")
    rank = sum(c["r"] for c in configs)
    merged = {}
    for key in tensors[0]:
        if ".lora_A." in key:
            merged[key] = torch.cat([t[key].float() for t in tensors], dim=0)
        elif ".lora_B." in key:
            # Fold each adapter's own scale and weight into B; the merged scale is fixed at 1 below.
            merged[key] = torch.cat(
                [w * c["lora_alpha"] / c["r"] * t[key].float() for (w, _), c, t in zip(parts, configs, tensors, strict=True)],
                dim=1,
            )
        else:
            raise ValueError(f"unexpected tensor {key}")
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in merged.items()}, out / "adapter_model.safetensors")
    config = dict(configs[0], r=rank, lora_alpha=rank)
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2))
    (out / "merge.json").write_text(json.dumps({"parts": [[w, str(p)] for w, p in parts]}, indent=2))
    print("merged", len(parts), "adapters, rank", rank, "->", out)


if __name__ == "__main__":
    main()
