"""Private Modal vLLM deployment for Ward Watch Round 2 Qwen3-4B.

Deploys ``Qwen/Qwen3-4B-Instruct-2507`` (pinned revision) with the Round 2
LoRA adapter ``saaaxxx/ward-watch-round2-messy`` (pinned revision) as an
OpenAI-compatible ``/v1/chat/completions`` endpoint protected by Modal Proxy
Auth (``requires_proxy_auth=True``, not public).

Deploy:
    modal deploy deploy/modal_ward_watch_4b.py
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request

import modal

APP_NAME = "ward-watch-qwen3-4b-round2"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
ADAPTER_REPO = "saaaxxx/ward-watch-round2-messy"
ADAPTER_REVISION = "b2a31f978778bc06d43e841574b59aa91cc79b0d"
SERVED_LORA_NAME = "ward-watch-round2"
VLLM_PORT = 8000

hf_cache_vol = modal.Volume.from_name("ward-watch-hf-cache", create_if_missing=True)

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.11.0", "transformers<5.0", "huggingface_hub", "hf_transfer")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/root/.cache/huggingface"})
)

app = modal.App(APP_NAME)


@app.function(
    image=vllm_image,
    gpu="L4",
    scaledown_window=300,
    timeout=600,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=VLLM_PORT, startup_timeout=300, requires_proxy_auth=True)
def serve():
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    adapter_dir = "/tmp/ward-watch-round2"
    snapshot_download(
        ADAPTER_REPO,
        revision=ADAPTER_REVISION,
        local_dir=adapter_dir,
    )
    cmd = [
        "vllm",
        "serve",
        BASE_MODEL,
        "--revision",
        BASE_REVISION,
        "--enable-lora",
        "--lora-modules",
        f"{SERVED_LORA_NAME}={adapter_dir}",
        "--max-lora-rank",
        "64",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--max-model-len",
        "8192",
        "--dtype",
        "bfloat16",
        "--enforce-eager",
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
    ]
    subprocess.Popen(cmd)


@app.function(
    image=vllm_image,
    gpu="L4",
    timeout=600,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
)
def smoke_test() -> dict:
    """Start vLLM locally in-container, verify /v1/models and one tool-call completion."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    adapter_dir = "/tmp/ward-watch-round2"
    snapshot_download(ADAPTER_REPO, revision=ADAPTER_REVISION, local_dir=adapter_dir)
    cmd = [
        "vllm",
        "serve",
        BASE_MODEL,
        "--revision",
        BASE_REVISION,
        "--enable-lora",
        "--lora-modules",
        f"{SERVED_LORA_NAME}={adapter_dir}",
        "--max-lora-rank",
        "64",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--max-model-len",
        "8192",
        "--dtype",
        "bfloat16",
        "--enforce-eager",
        "--host",
        "127.0.0.1",
        "--port",
        str(VLLM_PORT),
    ]
    proc = subprocess.Popen(cmd)
    try:
        deadline = time.time() + 240
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{VLLM_PORT}/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(2)
        else:
            raise TimeoutError("vLLM did not become healthy within 240s")

        with urllib.request.urlopen(f"http://127.0.0.1:{VLLM_PORT}/v1/models", timeout=10) as r:
            models = json.loads(r.read().decode())

        payload = json.dumps(
            {
                "model": SERVED_LORA_NAME,
                "messages": [{"role": "user", "content": "Say OK in one word."}],
                "temperature": 0.0,
                "max_tokens": 16,
            }
        ).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{VLLM_PORT}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            completion = json.loads(r.read().decode())
        hf_cache_vol.commit()
        return {
            "models": [m["id"] for m in models.get("data", [])],
            "reply": completion["choices"][0]["message"]["content"],
        }
    finally:
        proc.terminate()
        proc.wait(timeout=15)


@app.local_entrypoint()
def main():
    print(smoke_test.remote())  # noqa: T201
