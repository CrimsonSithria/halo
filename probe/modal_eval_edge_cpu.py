"""Run the 4-bit Q4_K_M Ward Watch CPU-only benchmark across splits in parallel on Modal.

Uses CPU-only containers (``gpu=None``, llama.cpp ``-ngl 0``) so all three
108-case splits (``dev``, ``dev-messy``, ``dev-hard``) complete in ~15 minutes
while recording exact CPU-only scores, RSS, and throughput.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

APP_NAME = "ward-watch-edge-cpu-eval"
VOL_NAME = "ward-watch-gguf-cache"

gguf_vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

cpu_image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install("git", "cmake", "build-essential", "libcurl4-openssl-dev")
    .run_commands(
        "git clone --depth 1 https://github.com/ggml-org/llama.cpp /opt/llama.cpp",
        "cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF",
        "cmake --build /opt/llama.cpp/build --target llama-server -j8",
    )
    .pip_install("transformers", "tokenizers", "huggingface_hub", "jinja2")
    .add_local_dir("probe", remote_path="/app/probe")
)

app = modal.App(APP_NAME)


@app.function(
    image=cpu_image,
    cpu=16.0,
    memory=16384,
    gpu=None,
    timeout=3600,
    volumes={"/vol": gguf_vol},
)
def eval_split_cpu(split: str, threads: int = 16, ctx_size: int = 4096) -> str:
    out_path = Path(f"/tmp/edge-{split}.json")
    cmd = [
        "python",
        "-B",
        "/app/probe/eval_edge_cpu.py",
        "--gguf",
        "/vol/round2-q4_k_m.gguf",
        "--tokenizer",
        "/vol/round2-merged-tokenizer",
        "--llama-server",
        "/opt/llama.cpp/build/bin/llama-server",
        "--split",
        split,
        "--prompt",
        "plain",
        "--threads",
        str(threads),
        "--ctx-size",
        str(ctx_size),
        "--cache-ram",
        "0",
        "--output",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    return out_path.read_text()


@app.local_entrypoint()
def main(splits: str = "dev,dev-messy,dev-hard", out_dir: str = "results/edge"):
    split_list = [s.strip() for s in splits.split(",") if s.strip()]
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    results = list(eval_split_cpu.map(split_list))
    for split, text in zip(split_list, results, strict=True):
        dest = out_root / f"round2-q4_k_m-cpu-{split}.json"
        dest.write_text(text)
        data = json.loads(text)
        s = data["prompts"]["plain"]["runs"][0]["summary"]
        eb = data["edge_benchmark"]
        print(  # noqa: T201
            f"{split}: strict_paired={s['strict_paired_accuracy']['all']:.3f} "
            f"paired={s['paired_accuracy']['all']:.3f} "
            f"gen={s['generation_tok_per_s']} tok/s "
            f"peak_rss={eb['peak_rss_mib']} MiB "
            f"wall={s['total_wall_seconds']}s"
        )
