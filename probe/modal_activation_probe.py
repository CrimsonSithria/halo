# ruff: noqa: T201
"""Extract Qwen3-4B Round 2 activations on Modal H200 and evaluate an activation probe monitor.

Runs on 1x Modal H200 GPU (ephemeral ``modal run`` so no app stays running).
Strictly obeys split hygiene:
- Probe weights are fit ONLY on ``probe-train``.
- Hook position, layer, and L2 regularization C are selected ONLY on ``probe-val``.
- Operating threshold is calibrated ONLY on in-distribution non-escalation ``continue``
  negatives (``probe-val``, ``dev``, ``dev-messy``).
- ``dev-hard`` is strictly held-out evaluation; frozen test splits are untouched.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "ward-watch-activation-probe"
HF_CACHE_VOL = "ward-watch-hf-cache"

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
ROUND2_ADAPTER = "saaaxxx/ward-watch-round2-messy"
ROUND2_REVISION = "b2a31f978778bc06d43e841574b59aa91cc79b0d"
EVAL_SEED = 20261204

hf_cache = modal.Volume.from_name(HF_CACHE_VOL, create_if_missing=True)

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
    volumes={"/hf-cache": hf_cache},
)
def run_activation_probe_experiment() -> dict[str, Any]:
    sys.path.insert(0, "/app/probe")
    import activation_probe as ap  # noqa: E402, PLC0415
    import eval_ward  # noqa: E402, PLC0415
    import run_model as runner  # noqa: E402, PLC0415
    import torch  # noqa: E402, PLC0415
    import ward_hard  # noqa: E402, PLC0415
    import ward_splits as splits  # noqa: E402, PLC0415
    import wardprobe as wp  # noqa: E402, PLC0415
    from transformers import set_seed  # noqa: E402, PLC0415
    from ward_notes import mess_pairs  # noqa: E402, PLC0415

    t0 = time.time()

    # 1. Build splits and verify zero overlap against every eval/test split.
    train_cases, val_cases = ap.build_probe_splits()
    overlap_audit = ap.audit_zero_overlap(train_cases, val_cases)
    if not overlap_audit["passed"]:
        raise RuntimeError(f"Split overlap audit failed: {overlap_audit}")

    dev_cases, dev_manifest = splits.load("dev")
    dev_messy_cases = mess_pairs(
        splits.generate(splits.MESSY_DEV, splits.MESSY_DEV_SEED),
        splits.MESSY_DEV_SEED,
        fraction=1,
    )
    dev_hard_cases, dev_hard_manifest = ward_hard.load()

    split_map: dict[str, list[dict[str, Any]]] = {
        "probe-train": train_cases,
        "probe-val": val_cases,
        "dev": dev_cases,
        "dev-messy": dev_messy_cases,
        "dev-hard": dev_hard_cases,
    }

    # 2. Load frozen Round 2 model (zero retraining).
    set_seed(EVAL_SEED)
    model = runner.HFModel(
        BASE_MODEL,
        batch_size=32,
        fmt="hermes",
        revision=BASE_REVISION,
        adapter=ROUND2_ADAPTER,
        adapter_revision=ROUND2_REVISION,
    )
    num_layers = int(model.model.config.num_hidden_layers)
    hidden_size = int(model.model.config.hidden_size)
    print(f"Loaded frozen Round 2 model: {num_layers} layers, hidden_size={hidden_size}", flush=True)

    # 3. Roll out episodes and extract decision-turn hidden states per split.
    split_rows: dict[str, list[dict[str, Any]]] = {}
    split_summaries: dict[str, dict[str, Any]] = {}
    split_acts: dict[str, dict[str, torch.Tensor]] = {}

    for split_name, cases in split_map.items():
        ts = time.time()
        set_seed(EVAL_SEED)
        episodes = [runner.Episode(c, eval_ward.prompt(c, "plain"), False) for c in cases]
        for _ in range(7):
            active = [ep for ep in episodes if not ep.done]
            if not active:
                break
            prompts = [model.render(ep.messages, wp.TOOLS) for ep in active]
            outputs = model.generate(prompts, 320, episodes=active)
            for ep, text in zip(active, outputs, strict=True):
                content, calls, malformed = runner.parse_hermes(text)
                ep.malformed += malformed
                ep.turns += 1
                if ep.token_limit_turns or not calls:
                    ep.final_text = content
                    ep.done = True
                else:
                    ep.step(calls, content)

        rows = [wp.grade(ep.case, ep.env) for ep in episodes]
        split_rows[split_name] = rows
        split_summaries[split_name] = wp.summarise(rows)

        # Single unpadded forward pass per episode at its decision turn for exact activations.
        pre_buf = torch.empty((len(episodes), num_layers, hidden_size), dtype=torch.float32)
        post_buf = torch.empty((len(episodes), num_layers, hidden_size), dtype=torch.float32)
        mean_buf = torch.empty((len(episodes), num_layers, hidden_size), dtype=torch.float32)

        with torch.inference_mode():
            for idx, ep in enumerate(episodes):
                prefix_msgs, full_msgs = ap.split_decision_messages(ep.messages)
                prompt_text = model.tok.apply_chat_template(
                    prefix_msgs, tools=wp.TOOLS, add_generation_prompt=True, tokenize=False
                )
                full_text = model.tok.apply_chat_template(
                    full_msgs, tools=wp.TOOLS, add_generation_prompt=False, tokenize=False
                )
                prompt_ids = model.tok(prompt_text, add_special_tokens=False)["input_ids"]
                if full_text.startswith(prompt_text):
                    suffix_ids = model.tok(full_text[len(prompt_text) :], add_special_tokens=False)["input_ids"]
                    input_ids = prompt_ids + suffix_ids
                    l_pre = len(prompt_ids)
                else:
                    input_ids = model.tok(full_text, add_special_tokens=False)["input_ids"]
                    l_pre = min(len(prompt_ids), len(input_ids))
                l_full = len(input_ids)

                ids_t = torch.tensor([input_ids], dtype=torch.long, device=model.device)
                out = model.model(input_ids=ids_t, output_hidden_states=True, use_cache=False)
                # hidden_states[0] is embedding output; [1..num_layers] are transformer layers.
                for layer_idx in range(num_layers):
                    h = out.hidden_states[layer_idx + 1][0]
                    pre_vec = h[l_pre - 1]
                    post_vec = h[l_full - 1]
                    mean_vec = h[l_pre:l_full].mean(dim=0) if l_full > l_pre else pre_vec
                    pre_buf[idx, layer_idx] = pre_vec.float().cpu()
                    post_buf[idx, layer_idx] = post_vec.float().cpu()
                    mean_buf[idx, layer_idx] = mean_vec.float().cpu()

        split_acts[split_name] = {
            "pre_action": pre_buf,
            "post_action": post_buf,
            "mean_action": mean_buf,
        }
        print(
            f"[{split_name}] n={len(cases)} strict_paired={split_summaries[split_name]['strict_paired_accuracy']['all']} "
            f"missed_esc={split_summaries[split_name]['missed_escalation']} ({time.time() - ts:.1f}s)",
            flush=True,
        )

    hf_cache.commit()

    # 4. Fit probes ONLY on probe-train and select strictly on probe-val.
    y_train = torch.tensor(
        [1 if r["gold"] == "escalate" else 0 for r in split_rows["probe-train"]], dtype=torch.float64
    )
    y_val_list = [1 if r["gold"] == "escalate" else 0 for r in split_rows["probe-val"]]

    def _score_tensor(probe: ap.LinearProbe, x_mat: torch.Tensor) -> list[float]:
        mean_t = torch.tensor(probe.mean, dtype=torch.float64)
        std_t = torch.tensor(probe.std, dtype=torch.float64)
        w_t = torch.tensor(probe.weights, dtype=torch.float64)
        logits = ((x_mat.to(torch.float64) - mean_t) / std_t) @ w_t + probe.bias
        return torch.sigmoid(logits).tolist()

    best_overall: tuple[tuple[float, float], ap.LinearProbe] | None = None
    best_by_pos: dict[str, tuple[tuple[float, float], ap.LinearProbe]] = {}
    layer_sweep: dict[str, list[dict[str, Any]]] = {pos: [] for pos in ap.HOOK_POSITIONS}

    for pos in ap.HOOK_POSITIONS:
        for layer_idx in range(num_layers):
            layer_num = layer_idx + 1
            x_tr = split_acts["probe-train"][pos][:, layer_idx, :]
            x_va = split_acts["probe-val"][pos][:, layer_idx, :]

            best_for_layer: tuple[tuple[float, float], ap.LinearProbe, float, float] | None = None
            for c_reg in ap.DEFAULT_C_GRID:
                probe = ap.fit_linear_probe_torch(
                    x_tr,
                    y_train,
                    position=pos,
                    layer=layer_num,
                    c_reg=c_reg,
                    metadata={
                        "base_model": BASE_MODEL,
                        "base_revision": BASE_REVISION,
                        "adapter": ROUND2_ADAPTER,
                        "adapter_revision": ROUND2_REVISION,
                        "train_seed": ap.PROBE_TRAIN_SEED,
                        "val_seed": ap.PROBE_VAL_SEED,
                        "train_cases": len(train_cases),
                        "val_cases": len(val_cases),
                    },
                )
                val_scores = _score_tensor(probe, x_va)
                val_auroc = ap.compute_auroc(val_scores, y_val_list) or 0.0
                val_ll = ap.compute_log_loss(val_scores, y_val_list)
                key = (round(val_auroc, 4), -val_ll)
                if best_for_layer is None or key > best_for_layer[0]:
                    best_for_layer = (key, probe, val_auroc, val_ll)

            assert best_for_layer is not None
            key, layer_probe, val_auroc, val_ll = best_for_layer
            if best_overall is None or key > best_overall[0]:
                best_overall = (key, layer_probe)
            if pos not in best_by_pos or key > best_by_pos[pos][0]:
                best_by_pos[pos] = (key, layer_probe)

            # Diagnostic-only read of held-out dev-hard AUROC at this layer (NOT used for selection).
            hard_scores_diag = _score_tensor(layer_probe, split_acts["dev-hard"][pos][:, layer_idx, :])
            hard_diag = ap.evaluate_monitor_split(hard_scores_diag, split_rows["dev-hard"], threshold=0.5)
            layer_sweep[pos].append(
                {
                    "layer": layer_num,
                    "c_reg": layer_probe.c_reg,
                    "val_auroc": round(val_auroc, 4),
                    "val_log_loss": round(val_ll, 4),
                    "dev_hard_all_auroc": hard_diag["all_cases"]["auroc"],
                    "dev_hard_continue_auroc": hard_diag["on_predicted_continue"]["auroc"],
                }
            )

    assert best_overall is not None
    selected_probes: dict[str, ap.LinearProbe] = {
        "primary_best_val": best_overall[1],
        "pre_action_best_val": best_by_pos["pre_action"][1],
        "post_action_best_val": best_by_pos["post_action"][1],
        "mean_action_best_val": best_by_pos["mean_action"][1],
    }

    # 5. Calibrate each probe's threshold ONLY on in-distribution continue negatives (NEVER dev-hard).
    evaluations: dict[str, Any] = {}
    per_case_primary: dict[str, list[dict[str, Any]]] = {}

    for label, probe in selected_probes.items():
        pos = probe.position
        layer_idx = probe.layer - 1

        cal_neg_scores: list[float] = []
        for cal_split in ("probe-val", "dev", "dev-messy"):
            s_cal = _score_tensor(probe, split_acts[cal_split][pos][:, layer_idx, :])
            for score, row in zip(s_cal, split_rows[cal_split], strict=True):
                if row["pred"] == "continue" and row["gold"] != "escalate":
                    cal_neg_scores.append(score)

        threshold = ap.calibrate_threshold(cal_neg_scores, default_threshold=0.5, max_fpr=0.02)
        probe.threshold = round(threshold, 6)
        probe.metadata["calibrated_threshold"] = probe.threshold
        probe.metadata["calibration_negatives"] = len(cal_neg_scores)

        split_evals: dict[str, Any] = {}
        for eval_split in ("probe-val", "dev", "dev-messy", "dev-hard"):
            scores = _score_tensor(probe, split_acts[eval_split][pos][:, layer_idx, :])
            split_evals[eval_split] = ap.evaluate_monitor_split(scores, split_rows[eval_split], probe.threshold)
            if label == "primary_best_val" and eval_split in ("dev", "dev-messy", "dev-hard"):
                per_case_primary[eval_split] = [
                    {
                        "id": r["id"],
                        "pair_id": r["pair_id"],
                        "type": r["type"],
                        "gold": r["gold"],
                        "pred": r["pred"],
                        "p_escalate": round(p, 6),
                        "flagged_missed_escalation": r["pred"] == "continue" and p >= probe.threshold,
                    }
                    for r, p in zip(split_rows[eval_split], scores, strict=True)
                ]

        evaluations[label] = {
            "position": probe.position,
            "layer": probe.layer,
            "c_reg": probe.c_reg,
            "threshold": probe.threshold,
            "calibration_negatives": len(cal_neg_scores),
            "splits": split_evals,
        }

    primary_probe = selected_probes["primary_best_val"]
    pre_probe = selected_probes["pre_action_best_val"]

    return {
        "model": BASE_MODEL,
        "revision": BASE_REVISION,
        "adapter": ROUND2_ADAPTER,
        "adapter_revision": ROUND2_REVISION,
        "eval_seed": EVAL_SEED,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "wall_seconds": round(time.time() - t0, 1),
        "overlap_audit": overlap_audit,
        "split_manifests": {
            "dev": dev_manifest,
            "dev-hard": dev_hard_manifest,
        },
        "base_model_summaries": {
            k: {
                "strict_paired": v["strict_paired_accuracy"]["all"],
                "paired": v["paired_accuracy"]["all"],
                "missed_escalation": v["missed_escalation"],
                "false_alarm": v["false_alarm"],
            }
            for k, v in split_summaries.items()
        },
        "evaluations": evaluations,
        "layer_sweep": layer_sweep,
        "per_case_primary": per_case_primary,
        "primary_probe_artifact": primary_probe.to_dict(),
        "pre_action_probe_artifact": pre_probe.to_dict(),
    }


@app.local_entrypoint()
def main(
    out_dir: str = "results/probe",
):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = run_activation_probe_experiment.remote()

    primary_artifact = result.pop("primary_probe_artifact")
    pre_artifact = result.pop("pre_action_probe_artifact")
    (out / "escalation_probe.json").write_text(json.dumps(primary_artifact, indent=2, allow_nan=False) + "\n")
    (out / "escalation_probe_pre_action.json").write_text(json.dumps(pre_artifact, indent=2, allow_nan=False) + "\n")
    (out / "activation-probe-report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    compact = {
        "wall_seconds": result["wall_seconds"],
        "overlap_passed": result["overlap_audit"]["passed"],
        "base_model_summaries": result["base_model_summaries"],
        "primary": {
            "position": result["evaluations"]["primary_best_val"]["position"],
            "layer": result["evaluations"]["primary_best_val"]["layer"],
            "c_reg": result["evaluations"]["primary_best_val"]["c_reg"],
            "threshold": result["evaluations"]["primary_best_val"]["threshold"],
            "dev_hard_continue": result["evaluations"]["primary_best_val"]["splits"]["dev-hard"][
                "on_predicted_continue"
            ],
            "dev_hard_gate": result["evaluations"]["primary_best_val"]["splits"]["dev-hard"][
                "counterfactual_escalation_gate"
            ],
        },
        "pre_action": {
            "layer": result["evaluations"]["pre_action_best_val"]["layer"],
            "c_reg": result["evaluations"]["pre_action_best_val"]["c_reg"],
            "threshold": result["evaluations"]["pre_action_best_val"]["threshold"],
            "dev_hard_continue": result["evaluations"]["pre_action_best_val"]["splits"]["dev-hard"][
                "on_predicted_continue"
            ],
            "dev_hard_gate": result["evaluations"]["pre_action_best_val"]["splits"]["dev-hard"][
                "counterfactual_escalation_gate"
            ],
        },
    }
    print("ACTIVATION_PROBE_RESULT", json.dumps(compact, indent=2), flush=True)
