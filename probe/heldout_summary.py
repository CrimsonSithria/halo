#!/usr/bin/env python3
# ruff: noqa: T201
"""Summarize results/heldout reports: strict and non-strict paired accuracy with pair-bootstrap 95% intervals."""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

SPLITS = ("test-fresh", "test-hospitals", "test-situations", "test-messy")


def pair_scores(report, prompt, key):
    """Per pair, the fraction of seeds on which both twins passed under ``key`` ('strict_ok' or 'ok')."""
    runs = report["prompts"][prompt].get("runs")
    if runs is None:  # frontier reports keep one run's rows at the top level of the prompt
        runs = [report["prompts"][prompt]]
    per_pair = defaultdict(list)
    for run in runs:
        pairs = defaultdict(list)
        for row in run["rows"]:
            pairs[row["pair_id"]].append(row[key])
        for pid, oks in pairs.items():
            per_pair[pid].append(all(oks))
    return [sum(v) / len(v) for v in per_pair.values()]


def bootstrap(scores, n=10000, seed=20261211):
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(scores, k=len(scores))) / len(scores) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def malformed(report, prompt):
    runs = report["prompts"][prompt].get("runs") or [report["prompts"][prompt]]
    return sum(row.get("malformed", 0) for run in runs for row in run["rows"]) / len(runs)


def main(root=Path("results/heldout")):
    print("| Model | Split | Prompt | Pairs | Strict paired (95% CI) | Non-strict paired | Malformed calls / seed |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: |")
    for path in sorted(root.glob("*--test-*.json")) + sorted(root.glob("deepseek-*-test-*.json")):
        report = json.loads(path.read_text())
        label = path.stem.split("--")[0] if "--" in path.stem else path.stem.rsplit("-test-", 1)[0]
        for prompt in report["prompts"]:
            strict = pair_scores(report, prompt, "strict_ok")
            loose = pair_scores(report, prompt, "ok")
            lo, hi = bootstrap(strict)
            print(
                f"| {label} | {report['split']} | {prompt} | {len(strict)} | "
                f"{sum(strict) / len(strict):.1%} ({lo:.1%}–{hi:.1%}) | {sum(loose) / len(loose):.1%} | "
                f"{malformed(report, prompt):.0f} |"
            )


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:]))
