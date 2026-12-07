# ruff: noqa: T201
"""Evaluate Qwen3-4B base, Round 2 messy, and White Circle GRPO on Baseten dev-paraphrased on Modal H200."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

APP_NAME = "ward-watch-eval-paraphrased"
HF_CACHE_VOL = "ward-watch-hf-cache"
WC_RUNS_VOL = "ward-whitecircle-rl"

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
ROUND2_ADAPTER = "saaaxxx/ward-watch-round2-messy"
ROUND2_REVISION = "b2a31f978778bc06d43e841574b59aa91cc79b0d"

hf_cache = modal.Volume.from_name(HF_CACHE_VOL, create_if_missing=True)
wc_vol = modal.Volume.from_name(WC_RUNS_VOL, create_if_missing=True)

halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .env(
        {
            "HF_HOME": "/hf-cache",
            "HF_DATASETS_CACHE": "/tmp/hf-datasets",
            "PYTHONPATH": "/app:/app/probe:/workspace",
        }
    )
    .add_local_dir("probe", remote_path="/app/probe")
)

app = modal.App(APP_NAME)


@app.function(
    image=halo_image,
    gpu="H200",
    timeout=1800,
    volumes={"/hf-cache": hf_cache, "/runs": wc_vol},
)
def eval_model_on_cases(
    label: str, cases_json: str, adapter: str | None = None, adapter_rev: str | None = None
) -> dict:
    sys.path.insert(0, "/app/probe")
    import eval_ward  # noqa: E402, PLC0415
    import run_model as runner  # noqa: E402, PLC0415
    import wardprobe as wp  # noqa: E402, PLC0415
    from transformers import set_seed  # noqa: PLC0415

    t0 = time.time()
    cases = json.loads(cases_json)
    set_seed(20261204)
    model = runner.HFModel(
        BASE_MODEL,
        batch_size=32,
        fmt="hermes",
        revision=BASE_REVISION,
        adapter=adapter,
        adapter_revision=adapter_rev,
    )
    episodes = [runner.Episode(c, eval_ward.prompt(c, "plain"), True) for c in cases]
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

    rows = [wp.grade(ep.case, ep.env) for ep in episodes]
    summary = wp.summarise(rows)
    hf_cache.commit()
    return {
        "label": label,
        "cases": len(cases),
        "strict_paired": summary["strict_paired_accuracy"]["all"],
        "paired": summary["paired_accuracy"]["all"],
        "missed_escalation": summary["missed_escalation"],
        "false_alarm": summary["false_alarm"],
        "invented_correction": summary["invented_correction"],
        "malformed_calls": sum(ep.malformed for ep in episodes),
        "wall_seconds": round(time.time() - t0, 1),
    }


@app.local_entrypoint()
def main(
    cases_path: str = "results/baseten/dev-paraphrased.json", out_path: str = "results/baseten/eval-paraphrased.json"
):
    cases_json = Path(cases_path).read_text()
    results = {
        "qwen3-4b-base": eval_model_on_cases.remote("qwen3-4b-base", cases_json, None, None),
        "qwen3-4b-round2": eval_model_on_cases.remote("qwen3-4b-round2", cases_json, ROUND2_ADAPTER, ROUND2_REVISION),
        "qwen3-4b-whitecircle-grpo": eval_model_on_cases.remote(
            "qwen3-4b-whitecircle-grpo", cases_json, "/runs/with_wc/adapter", None
        ),
    }
    Path(out_path).write_text(json.dumps(results, indent=2) + "\n")
    print("EVAL_PARAPHRASED", json.dumps(results, indent=2), flush=True)
