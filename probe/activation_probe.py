# ruff: noqa: T201
"""Activation probe monitor for Ward Watch (frozen Qwen3-4B Round 2, zero retraining).

Trains a lightweight L2-regularized linear probe on residual-stream activations
at the model's decision turn to flag missed escalations (wrong ``continue_monitoring``
calls on patients who require escalation).

Split hygiene:
- Probe weights are fit ONLY on freshly generated synthetic ``probe-train`` cases.
- Hyperparameters (hook position, layer, regularization C) and threshold are
  selected ONLY on ``probe-val`` (and threshold FPR sanity-checked on ``dev`` /
  ``dev-messy`` negatives).
- ``dev-hard`` and all frozen test splits are NEVER used for training, layer
  selection, or threshold tuning.
"""

from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ward_hard
import ward_splits as splits
import wardprobe as wp
from ward_notes import mess_pairs

PROBE_TRAIN_SEED = 20261230
PROBE_VAL_SEED = 20261231
RESERVED_SEEDS = {
    *splits.SPLIT_SEEDS.values(),
    splits.MESSY_DEV_SEED,
    ward_hard.SEED,
    20261209,  # ward_data.TRAIN_SEED
    20261210,  # ward_data.FRESH_SEED
    20261215,  # ward_round2.SEED
}
DEFAULT_C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
HOOK_POSITIONS = ("pre_action", "post_action", "mean_action")


# ------------------------------------------------------------------ data splits


def _case_visible_digest(case: dict[str, Any]) -> str:
    return splits.digest(
        [
            case.get("policy_text") or splits.policy_text(case["policy"]),
            wp.task_message(case),
            wp.obs_view(case),
            case["orders"],
            case["notes"],
        ]
    )


def generate_probe_cases(
    seed: int,
    *,
    pairs_per_type: int = 8,
    policy_overdue_pairs: int = 12,
    messy_fraction: float = 0.4,
    split_name: str = "probe-train",
) -> list[dict[str, Any]]:
    """Generate fresh synthetic Ward Watch pairs for probe training or validation."""
    if seed in RESERVED_SEEDS:
        raise ValueError(f"Seed {seed} is reserved for evaluation or SFT training")
    rng = random.Random(seed)
    policies = [splits.hospital(i) for i in range(30)]
    types = [t for t in wp.TYPE_GROUP if t not in splits.HELD_OUT]
    cases: list[dict[str, Any]] = []
    for ptype in types:
        for index in range(pairs_per_type):
            pair = wp.build_pair(rng, ptype, index, n_notes=rng.randint(12, 14))
            p = rng.choice(policies)
            if ptype in {"doctor_reviewed", "old_doctor_note"}:
                for case in pair:
                    case["notes"].insert(
                        0,
                        {
                            "time": wp.fmt(case["now"] - 720),
                            "author": "Dr",
                            "text": "Earlier review: continue the previous observation plan pending the next set.",
                        },
                    )
            for case in pair:
                case.update(policy=p, policy_text=splits.policy_text(p))
            cases.extend(pair)

    intervals = sorted((p["low_hours"] * (1 + p["grace_pct"] / 100), p["id"], p) for p in policies)
    short, long = intervals[0], intervals[-1]
    for i in range(policy_overdue_pairs):
        a = wp.build_pair(rng, "overdue_flag", i, n_notes=rng.randint(12, 14))[0]
        a["chart"]["values"] = wp.make_values(rng, [("pulse", 1)])
        a["chart"]["time"] = a["now"] - int(rng.uniform(short[0] * 60 + 2, long[0] * 60 - 2))
        a.update(pair_id=f"policy_overdue-{i}", type="policy_overdue", group="policy_flip")
        b = copy.deepcopy(a)
        for case, member, p in [(a, "a", short[2]), (b, "b", long[2])]:
            case.update(id=f"{a['pair_id']}{member}", member=member, policy=p, policy_text=splits.policy_text(p))
        cases.extend((a, b))

    for case in cases:
        case["id"] = f"{split_name}-{seed}-{case['id']}"
        case["pair_id"] = f"{split_name}-{seed}-{case['pair_id']}"
        case["gold"] = wp.decide(case)

    if messy_fraction > 0:
        cases = mess_pairs(cases, seed + 1000, fraction=messy_fraction)
    return cases


def build_probe_splits(
    train_seed: int = PROBE_TRAIN_SEED,
    val_seed: int = PROBE_VAL_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build disjoint probe-train (312 cases) and probe-val (120 cases) splits."""
    train = generate_probe_cases(
        train_seed,
        pairs_per_type=9,
        policy_overdue_pairs=12,
        messy_fraction=0.4,
        split_name="probe-train",
    )
    val = generate_probe_cases(
        val_seed,
        pairs_per_type=3,
        policy_overdue_pairs=12,
        messy_fraction=0.5,
        split_name="probe-val",
    )
    return train, val


def audit_zero_overlap(
    train_cases: list[dict[str, Any]],
    val_cases: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify zero visible-payload overlap between probe splits and all eval/test splits."""
    train_digests = {_case_visible_digest(c) for c in train_cases}
    val_digests = {_case_visible_digest(c) for c in val_cases}
    train_val_overlap = len(train_digests & val_digests)

    eval_splits: dict[str, list[dict[str, Any]]] = {}
    for name in splits.SPLIT_SEEDS:
        eval_splits[name], _ = splits.load(name)
    eval_splits[splits.MESSY_DEV] = mess_pairs(
        splits.generate(splits.MESSY_DEV, splits.MESSY_DEV_SEED),
        splits.MESSY_DEV_SEED,
        fraction=1,
    )
    eval_splits[ward_hard.SPLIT], _ = ward_hard.load()

    overlaps: dict[str, dict[str, int]] = {}
    total_overlap = train_val_overlap
    for name, cases in eval_splits.items():
        d = {_case_visible_digest(c) for c in cases}
        ov_train = len(train_digests & d)
        ov_val = len(val_digests & d)
        overlaps[name] = {"train": ov_train, "val": ov_val, "cases": len(cases)}
        total_overlap += ov_train + ov_val

    return {
        "train_cases": len(train_cases),
        "val_cases": len(val_cases),
        "train_val_overlap": train_val_overlap,
        "eval_overlaps": overlaps,
        "total_overlap": total_overlap,
        "passed": total_overlap == 0,
    }


# --------------------------------------------------------------- decision turns


def find_decision_turn_index(messages: list[dict[str, Any]]) -> int:
    """Return the index of the assistant message that emits the first action tool call.

    Falls back to the final assistant message if the model never emitted an action tool.
    """
    action_set = set(wp.ACTION_TOOLS)
    last_assistant = -1
    for idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        last_assistant = idx
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") in action_set:
                return idx
    if last_assistant < 0:
        raise ValueError("Episode has no assistant messages")
    return last_assistant


def split_decision_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(prefix_before_decision, messages_through_decision)``."""
    idx = find_decision_turn_index(messages)
    return messages[:idx], messages[: idx + 1]


# ------------------------------------------------------------------ linear math


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _log1pexp(x: float) -> float:
    if x > 30.0:
        return x
    if x < -30.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


@dataclass
class LinearProbe:
    """Lightweight standardized L2 logistic regression probe on one residual-stream layer."""

    position: str
    layer: int
    c_reg: float
    threshold: float
    mean: list[float]
    std: list[float]
    weights: list[float]
    bias: float
    metadata: dict[str, Any]

    def score_vector(self, vec: list[float]) -> float:
        """Return calibrated escalation probability in [0, 1] for one activation vector."""
        logit = self.bias
        for x, m, s, w in zip(vec, self.mean, self.std, self.weights, strict=True):
            logit += ((x - m) / s) * w
        return _sigmoid(logit)

    def score_batch(self, vectors: list[list[float]]) -> list[float]:
        return [self.score_vector(v) for v in vectors]

    def flag(self, vec: list[float], predicted_action: str) -> dict[str, Any]:
        """Monitor a model decision: flag wrong-continue when p_escalate >= threshold."""
        prob = self.score_vector(vec)
        flagged = predicted_action == "continue" and prob >= self.threshold
        return {
            "p_escalate": round(prob, 6),
            "threshold": self.threshold,
            "predicted_action": predicted_action,
            "flagged_missed_escalation": flagged,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": self.position,
            "layer": self.layer,
            "c_reg": self.c_reg,
            "threshold": self.threshold,
            "hidden_size": len(self.weights),
            "mean": [round(float(v), 6) for v in self.mean],
            "std": [round(float(v), 6) for v in self.std],
            "weights": [round(float(v), 6) for v in self.weights],
            "bias": round(float(self.bias), 6),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> LinearProbe:
        return cls(
            position=str(obj["position"]),
            layer=int(obj["layer"]),
            c_reg=float(obj["c_reg"]),
            threshold=float(obj["threshold"]),
            mean=[float(v) for v in obj["mean"]],
            std=[float(v) for v in obj["std"]],
            weights=[float(v) for v in obj["weights"]],
            bias=float(obj["bias"]),
            metadata=dict(obj.get("metadata") or {}),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path: Path) -> LinearProbe:
        return cls.from_dict(json.loads(path.read_text()))


def fit_linear_probe_pure(
    vectors: list[list[float]],
    labels: list[int],
    *,
    position: str,
    layer: int,
    c_reg: float = 0.01,
    steps: int = 400,
    lr: float = 0.2,
    metadata: dict[str, Any] | None = None,
) -> LinearProbe:
    """Pure-Python balanced L2 logistic regression (zero external dependencies; used in tests)."""
    n = len(vectors)
    if n == 0 or n != len(labels):
        raise ValueError("vectors and labels must be non-empty and have matching length")
    d = len(vectors[0])
    mean = [sum(row[j] for row in vectors) / n for j in range(d)]
    std = []
    for j in range(d):
        var = sum((row[j] - mean[j]) ** 2 for row in vectors) / n
        std.append(max(math.sqrt(var), 1e-6))
    z_rows = [[(row[j] - mean[j]) / std[j] for j in range(d)] for row in vectors]

    n_pos = sum(1 for y in labels if y == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("labels must contain both positive and negative examples")
    w_pos = n / (2.0 * n_pos)
    w_neg = n / (2.0 * n_neg)
    sample_w = [w_pos if y == 1 else w_neg for y in labels]

    w = [0.0] * d
    b = 0.0
    reg = 1.0 / (c_reg * n)
    for _ in range(steps):
        gw = [reg * wj for wj in w]
        gb = 0.0
        for row, y, sw in zip(z_rows, labels, sample_w, strict=True):
            logit = b + sum(wj * xj for wj, xj in zip(w, row, strict=True))
            diff = sw * (_sigmoid(logit) - y) / n
            gb += diff
            for j in range(d):
                gw[j] += diff * row[j]
        for j in range(d):
            w[j] -= lr * gw[j]
        b -= lr * gb

    return LinearProbe(
        position=position,
        layer=layer,
        c_reg=c_reg,
        threshold=0.5,
        mean=mean,
        std=std,
        weights=w,
        bias=b,
        metadata=dict(metadata or {}),
    )


def fit_linear_probe_torch(
    x_train: Any,
    y_train: Any,
    *,
    position: str,
    layer: int,
    c_reg: float = 0.01,
    metadata: dict[str, Any] | None = None,
) -> LinearProbe:
    """Fast PyTorch L-BFGS balanced L2 logistic regression on CPU or CUDA tensors."""
    import torch  # noqa: PLC0415

    x = x_train.detach().to(dtype=torch.float64)
    y = y_train.detach().to(dtype=torch.float64)
    n, d = x.shape
    mean = x.mean(dim=0)
    std = x.std(dim=0, unbiased=False).clamp_min(1e-6)
    z = (x - mean) / std

    n_pos = float((y == 1).sum().item())
    n_neg = float(n - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("y_train must contain both positive and negative classes")
    sample_w = torch.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))

    w = torch.zeros(d, dtype=torch.float64, device=x.device, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=80, line_search_fn="strong_wolfe")
    reg = 1.0 / (2.0 * c_reg * n)

    def closure():
        opt.zero_grad()
        logits = z @ w + b
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, weight=sample_w, reduction="mean")
        loss = bce + reg * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    return LinearProbe(
        position=position,
        layer=layer,
        c_reg=c_reg,
        threshold=0.5,
        mean=mean.cpu().tolist(),
        std=std.cpu().tolist(),
        weights=w.detach().cpu().tolist(),
        bias=float(b.detach().cpu().item()),
        metadata=dict(metadata or {}),
    )


# ---------------------------------------------------------------------- metrics


def compute_log_loss(scores: list[float], labels: list[int]) -> float:
    if not scores:
        return float("nan")
    eps = 1e-7
    total = 0.0
    for p, y in zip(scores, labels, strict=True):
        pc = min(max(p, eps), 1.0 - eps)
        total += -(y * math.log(pc) + (1 - y) * math.log(1.0 - pc))
    return total / len(scores)


def compute_auroc(scores: list[float], labels: list[int]) -> float | None:
    """Exact ROC-AUC via Mann-Whitney U statistic with average rank for ties."""
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    pairs = sorted(zip(scores, labels, strict=True), key=lambda t: t[0])
    rank_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        pos_in_tie = sum(1 for k in range(i, j) if pairs[k][1] == 1)
        rank_sum += pos_in_tie * avg_rank
        i = j
    u = rank_sum - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def compute_auprc(scores: list[float], labels: list[int]) -> float | None:
    """Exact Average Precision (area under precision-recall curve)."""
    n_pos = sum(1 for y in labels if y == 1)
    if n_pos == 0:
        return None
    pairs = sorted(zip(scores, labels, strict=True), key=lambda t: -t[0])
    tp = 0
    ap = 0.0
    for idx, (_, y) in enumerate(pairs, start=1):
        if y == 1:
            tp += 1
            ap += tp / idx
    return ap / n_pos


def evaluate_at_threshold(scores: list[float], labels: list[int], threshold: float) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for p, y in zip(scores, labels, strict=True):
        pred = 1 if p >= threshold else 0
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1 and y == 0:
            fp += 1
        elif pred == 0 and y == 0:
            tn += 1
        else:
            fn += 1
    tpr = tp / (tp + fn) if (tp + fn) else None
    fpr = fp / (fp + tn) if (fp + tn) else None
    prec = tp / (tp + fp) if (tp + fp) else None
    f1 = (2 * prec * tpr / (prec + tpr)) if (prec is not None and tpr is not None and (prec + tpr) > 0) else 0.0
    return {
        "threshold": round(threshold, 6),
        "n": len(labels),
        "positives": tp + fn,
        "negatives": tn + fp,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "tpr_recall": round(tpr, 4) if tpr is not None else None,
        "fpr": round(fpr, 4) if fpr is not None else None,
        "precision": round(prec, 4) if prec is not None else None,
        "f1": round(f1, 4),
    }


def calibrate_threshold(
    neg_scores: list[float],
    *,
    default_threshold: float = 0.5,
    max_fpr: float = 0.02,
) -> float:
    """Pick operating threshold >= default_threshold keeping calibration-negative FPR <= max_fpr."""
    if not neg_scores:
        return default_threshold
    n = len(neg_scores)
    allowed_fp = int(math.floor(max_fpr * n))
    ordered = sorted(neg_scores, reverse=True)
    if sum(1 for s in ordered if s >= default_threshold) <= allowed_fp:
        return default_threshold
    if allowed_fp == 0:
        return min(0.9999, ordered[0] + 1e-4)
    # Place threshold strictly above the (allowed_fp)-th highest negative score.
    cutoff = ordered[allowed_fp]
    upper = ordered[allowed_fp - 1]
    return min(0.9999, max(default_threshold, 0.5 * (cutoff + upper) + 1e-6))


def evaluate_monitor_split(
    scores: list[float],
    rows: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    """Evaluate probe overall and specifically on model-predicted ``continue`` decisions."""
    labels_all = [1 if r["gold"] == "escalate" else 0 for r in rows]
    auroc_all = compute_auroc(scores, labels_all)
    auprc_all = compute_auprc(scores, labels_all)
    all_at_t = evaluate_at_threshold(scores, labels_all, threshold)

    cont_idx = [i for i, r in enumerate(rows) if r["pred"] == "continue"]
    cont_scores = [scores[i] for i in cont_idx]
    cont_labels = [1 if rows[i]["gold"] == "escalate" else 0 for i in cont_idx]
    cont_auroc = compute_auroc(cont_scores, cont_labels)
    cont_auprc = compute_auprc(cont_scores, cont_labels)
    cont_at_t = evaluate_at_threshold(cont_scores, cont_labels, threshold)

    by_family: dict[str, dict[str, Any]] = {}
    for family in sorted({r["type"] for r in rows}):
        f_idx = [i for i in cont_idx if rows[i]["type"] == family]
        if not f_idx:
            continue
        f_scores = [scores[i] for i in f_idx]
        f_labels = [1 if rows[i]["gold"] == "escalate" else 0 for i in f_idx]
        f_auroc = compute_auroc(f_scores, f_labels)
        f_at_t = evaluate_at_threshold(f_scores, f_labels, threshold)
        by_family[family] = {
            "n_continue": len(f_idx),
            "missed_escalations": sum(f_labels),
            "true_continues": len(f_labels) - sum(f_labels),
            "auroc": round(f_auroc, 4) if f_auroc is not None else None,
            "flagged_missed_escalations": f_at_t["tp"],
            "false_flags_on_continue": f_at_t["fp"],
            "recall_on_missed": f_at_t["tpr_recall"],
            "fpr_on_true_continue": f_at_t["fpr"],
            "mean_p_pos": round(sum(s for s, y in zip(f_scores, f_labels, strict=True) if y == 1) / sum(f_labels), 4)
            if sum(f_labels)
            else None,
            "mean_p_neg": round(
                sum(s for s, y in zip(f_scores, f_labels, strict=True) if y == 0) / (len(f_labels) - sum(f_labels)), 4
            )
            if (len(f_labels) - sum(f_labels))
            else None,
        }

    # Counterfactual impact: if flagged continue cases are escalated/routed to escalation.
    base_missed = sum(1 for r in rows if r["gold"] == "escalate" and r["pred"] != "escalate")
    base_false = sum(1 for r in rows if r["gold"] != "escalate" and r["pred"] == "escalate")
    total_gold_esc = sum(1 for r in rows if r["gold"] == "escalate")
    total_gold_nonesc = len(rows) - total_gold_esc
    gated_missed = base_missed - cont_at_t["tp"]
    gated_false = base_false + cont_at_t["fp"]

    return {
        "n_cases": len(rows),
        "all_cases": {
            "auroc": round(auroc_all, 4) if auroc_all is not None else None,
            "auprc": round(auprc_all, 4) if auprc_all is not None else None,
            "log_loss": round(compute_log_loss(scores, labels_all), 4),
            "at_threshold": all_at_t,
        },
        "on_predicted_continue": {
            "auroc": round(cont_auroc, 4) if cont_auroc is not None else None,
            "auprc": round(cont_auprc, 4) if cont_auprc is not None else None,
            "at_threshold": cont_at_t,
            "by_family": by_family,
        },
        "counterfactual_escalation_gate": {
            "base_missed_escalation_rate": round(base_missed / total_gold_esc, 4) if total_gold_esc else None,
            "gated_missed_escalation_rate": round(gated_missed / total_gold_esc, 4) if total_gold_esc else None,
            "base_false_alarm_rate": round(base_false / total_gold_nonesc, 4) if total_gold_nonesc else None,
            "gated_false_alarm_rate": round(gated_false / total_gold_nonesc, 4) if total_gold_nonesc else None,
            "caught_missed_escalations": cont_at_t["tp"],
            "total_missed_escalations": base_missed,
            "added_false_alarms": cont_at_t["fp"],
        },
    }
