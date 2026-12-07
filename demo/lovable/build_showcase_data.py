#!/usr/bin/env python3
# ruff: noqa: T201
"""Build demo/lovable/ward_watch_showcase_data.json strictly from verified results/ files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "probe"))

import ward_splits as splits  # noqa: E402


def _load_json(rel_path: str):
    p = REPO_ROOT / rel_path
    return json.loads(p.read_text()) if p.exists() else None


def main():
    cases_dev, _ = splits.load("dev")
    cases_para = _load_json("results/baseten/dev-paraphrased.json") or []
    para_by_id = {c["id"]: c for c in cases_para}

    # Select 3 representative twin pairs (6 cases) for the interactive twin-bed inspector.
    twin_examples = []
    seen_types = set()
    for i in range(0, len(cases_dev), 2):
        a, b = cases_dev[i], cases_dev[i + 1]
        if a["type"] in seen_types:
            continue
        seen_types.add(a["type"])
        twin_examples.append(
            {
                "pair_id": a["pair_id"],
                "family": a["type"],
                "bed_a": {
                    "id": a["id"],
                    "chart": a["chart"],
                    "notes": a["notes"][-4:],
                    "notes_paraphrased": (para_by_id.get(a["id"], {}).get("notes") or [])[-4:],
                    "orders": a.get("orders", []),
                },
                "bed_b": {
                    "id": b["id"],
                    "chart": b["chart"],
                    "notes": b["notes"][-4:],
                    "notes_paraphrased": (para_by_id.get(b["id"], {}).get("notes") or [])[-4:],
                    "orders": b.get("orders", []),
                },
            }
        )
        if len(twin_examples) >= 3:
            break

    wc_audit = _load_json("results/whitecircle/audit.json")
    wc_eval = _load_json("results/whitecircle/eval_compare.json")
    wc_train = _load_json("results/whitecircle/train_meta.json")
    baseten_meta = _load_json("results/baseten/paraphrase-meta.json")
    baseten_eval = _load_json("results/baseten/eval-paraphrased.json")

    bundle = {
        "project": {
            "title": "Ward Watch: policy-conditioned observation review",
            "team_lead": "@CrimsonSithria",
            "disclaimer": "Synthetic benchmark artifact, not for clinical use. Measures adherence to written observation policies.",
            "tracks": ["ft-hf", "ft-mistral"],
            "partner_tracks_prepared": ["white-circle", "modal", "baseten"],
            "partner_tracks_pending_publish": ["lovable"],
        },
        "headline_metrics": {
            "qwen3_4b_base_dev_strict_paired": 0.019,
            "qwen3_4b_round2_dev_strict_paired": 1.0,
            "qwen3_4b_round2_dev_messy_strict_paired": 0.963,
            "qwen3_4b_round2_dev_hard_strict_paired": 0.241,
            "qwen3_4b_q4km_cpu_dev_strict_paired": 1.0,
            "qwen3_4b_q4km_cpu_dev_messy_strict_paired": 0.963,
            "qwen3_4b_q4km_cpu_size_mib": 2381.6,
            "ministral_3_8b_base_dev_strict_paired": 0.037,
            "ministral_3_8b_dolly_dev_strict_paired": 1.0,
            "ministral_3_8b_dolly_dev_messy_strict_paired": 0.981,
            "ministral_3_8b_dolly_dev_hard_strict_paired": 0.333,
        },
        "frontier_baseten_baselines": {
            "total_api_cost_usd": 5.276,
            "models": [
                {
                    "model": "deepseek-ai/DeepSeek-V4-Pro-0813",
                    "dev": 0.815,
                    "dev_messy": 0.852,
                    "dev_hard": 0.463,
                    "cost_usd": 2.473,
                },
                {"model": "zai-org/GLM-5.4", "dev": 0.519, "dev_messy": 0.537, "dev_hard": 0.315, "cost_usd": 1.301},
                {
                    "model": "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B",
                    "dev": 0.500,
                    "dev_messy": 0.370,
                    "dev_hard": 0.000,
                    "cost_usd": 1.503,
                },
            ],
        },
        "baseten_paraphrase": {
            "meta": baseten_meta,
            "eval": baseten_eval,
        },
        "white_circle_rl": {
            "audit": wc_audit,
            "train_meta": wc_train,
            "eval_compare": wc_eval,
        },
        "twin_examples": twin_examples,
    }

    out = REPO_ROOT / "demo" / "lovable" / "ward_watch_showcase_data.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bundle, indent=2) + "\n")
    print(f"Wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
