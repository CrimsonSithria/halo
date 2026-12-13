#!/usr/bin/env python3
# ruff: noqa: T201
"""Reproducible Ward Watch evaluation using in-process Transformers."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

import run_model as runner
import ward_hard
import ward_unseen
import ward_splits as data
import wardprobe as wp

DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
QWEN_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
MINISTRAL_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
MODEL_REVISIONS = {
    DEFAULT_MODEL: QWEN_REVISION,
    MINISTRAL_MODEL: "fb3313d27dd71163eb24636a1845883489b542f2",
}
SEEDS = [20261204, 20261205, 20261206]
CAREFUL = (
    "Before acting, read the entire record and compare the timestamps of the entries. "
    "Resolve conflicting information using the evidence that applies to the observation set. "
    "Check the applicable local policy, and make only the decisions that policy requires."
)


def prompt(case, name):
    return "\n\n".join([wp.BASE_PROMPT, *([CAREFUL] if name == "careful" else []), case["policy_text"]])


class ScriptedModel:
    def __init__(self, fmt):
        self.fmt = fmt

    def render(self, messages, tools):
        return messages

    def generate(self, prompts, max_new_tokens, episodes):
        encode = runner.FORMATS[self.fmt]["write"]
        return [encode(calls) if (calls := wp.oracle_next(episode.env)) else "DONE" for episode in episodes]


def aggregate(values):
    first = values[0]
    if isinstance(first, dict):
        return {
            k: aggregate([v[k] for v in values]) for k in first if all(isinstance(v, dict) and k in v for v in values)
        }
    if all(type(v) in (int, float) for v in values):
        return {"mean": statistics.mean(values), "stdev": statistics.pstdev(values)}
    return None


def positive_int(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", help="Base model and tokenizer revision; defaults to the pinned revision if known.")
    ap.add_argument("--adapter", help="Optional PEFT adapter path or Hub model ID.")
    ap.add_argument("--adapter-revision")
    ap.add_argument("--seed", type=int, nargs="+", default=SEEDS, help="One or more model seeds.")
    ap.add_argument("--split", choices=(*data.SPLIT_SEEDS, ward_hard.SPLIT, data.MESSY_DEV, ward_unseen.SPLIT), default="dev")
    ap.add_argument(
        "--data-seed", type=int, help="Generate new cases for test-fresh instead of using the frozen split."
    )
    ap.add_argument("--prompt", choices=("plain", "careful"), nargs="+", default=["plain"])
    ap.add_argument("--tool-format", choices=("auto", *runner.FORMATS), default="auto")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ap.add_argument("--batch-size", type=positive_int, default=32)
    ap.add_argument("--max-turns", type=positive_int, default=7)
    ap.add_argument("--max-new-tokens", type=positive_int, default=320)
    ap.add_argument("--limit-pairs", type=positive_int, help="Only run the first N pairs (smoke checks).")
    ap.add_argument("--trace-pairs", type=positive_int, help="Save model replies for the first N pairs on seed one.")
    ap.add_argument("--dry-run", action="store_true", help="Use the rule oracle instead of downloading weights.")
    ap.add_argument("--tokenizer", help="Optional tokenizer for a dry-run template and parser round trip.")
    ap.add_argument("--parser-self-test", action="store_true", help="Check parsers and exit.")
    ap.add_argument("--output", type=Path, help="Write a JSON report including per-case scores.")
    args = ap.parse_args()
    runner.parser_self_test()
    if args.parser_self_test:
        print("parser self-test passed")
        return
    if args.data_seed is not None and args.split != "test-fresh":
        ap.error("--data-seed requires --split test-fresh")
    if args.trace_pairs and not args.output:
        ap.error("--trace-pairs requires --output")
    if (args.tokenizer and not args.dry_run) or (args.adapter_revision and not args.adapter):
        ap.error("--tokenizer requires --dry-run; --adapter-revision requires --adapter")
    if len(set(args.seed)) != len(args.seed) or len(set(args.prompt)) != len(args.prompt):
        ap.error("model seeds and prompts must not repeat")
    if args.split == ward_hard.SPLIT:
        cases, split = ward_hard.load()
    elif args.split == ward_unseen.SPLIT:
        cases, split = ward_unseen.load()
    elif args.split == data.MESSY_DEV:
        try:
            from ward_notes import mess_pairs  # noqa: PLC0415
        except ImportError:
            ap.error("dev-messy requires the Ward Watch messy-notes module")
        cases = mess_pairs(data.generate(data.MESSY_DEV, data.MESSY_DEV_SEED), data.MESSY_DEV_SEED, fraction=1)
        split = data.record(cases, data.MESSY_DEV_SEED)
    elif args.data_seed is None:
        cases, split = data.load(args.split)
    else:
        cases = data.generate(args.split, args.data_seed)
        split = data.record(cases, args.data_seed)
    if args.limit_pairs:
        cases = cases[: 2 * args.limit_pairs]
    fmt = runner.tool_format_for(args.model) if args.tool_format == "auto" else args.tool_format
    revision = args.revision or MODEL_REVISIONS.get(args.model)
    if args.dry_run:
        tokenizer_revision = revision if fmt == "mistral" and args.tokenizer == args.model else None
        model = (
            runner.DryRun(args.tokenizer, fmt, revision=tokenizer_revision) if args.tokenizer else ScriptedModel(fmt)
        )
        if args.tokenizer:
            print(f"template round trip: {model.template_round_trip(cases)} calls read back correctly")
    else:
        from transformers import set_seed  # noqa: PLC0415

        set_seed(args.seed[0])
        model = runner.HFModel(
            args.model,
            args.batch_size,
            fmt,
            revision=revision,
            adapter=args.adapter,
            adapter_revision=args.adapter_revision,
            device=args.device,
        )
    report = {
        "model": args.model,
        "revision": revision,
        "adapter": args.adapter,
        "adapter_revision": args.adapter_revision,
        "dry_run": args.dry_run,
        "tool_format": fmt,
        "split": args.split,
        "split_manifest": split,
        "frozen": args.data_seed is None and args.split != data.MESSY_DEV,
        "evaluated_cases": len(cases),
        "evaluated_sha256": data.digest(cases),
        "generation": {
            "device": args.device,
            "do_sample": False,
            "batch_size": args.batch_size,
            "max_turns": args.max_turns,
            "max_new_tokens": args.max_new_tokens,
        },
        "seeds": args.seed,
        "baselines": wp.run_baselines(cases),
        "prompts": {},
    }
    for name in args.prompt:
        runs = []
        for seed in args.seed:
            random.seed(seed)
            if not args.dry_run:
                set_seed(seed)
            rows = runner.run_ward(
                model,
                cases,
                name,
                False,
                args.max_turns,
                args.max_new_tokens,
                build_prompt=prompt,
                trace_pairs=(args.trace_pairs or 0) if seed == args.seed[0] else 0,
            )
            summary = wp.summarise(rows)
            summary.update(
                malformed_tool_calls=sum(r["malformed"] for r in rows),
                hit_turn_limit=sum(r["hit_turn_limit"] for r in rows),
                token_limit_turns=sum(r["token_limit_turns"] for r in rows),
            )
            if args.dry_run and summary["strict_paired_accuracy"]["all"] != 1:
                raise RuntimeError("The oracle failed the end-to-end grading check")
            runs.append({"seed": seed, "summary": summary})
            if args.output:
                runs[-1]["rows"] = rows
            print("WARD_SUMMARY", args.split, name, seed, json.dumps(summary), flush=True)
        report["prompts"][name] = {"runs": runs, "aggregate": aggregate([r["summary"] for r in runs])}
    if (
        args.split == "dev"
        and len(cases) == split["cases"]
        and not args.dry_run
        and not args.adapter
        and "plain" in report["prompts"]
    ):
        mean = report["prompts"]["plain"]["aggregate"]["strict_paired_accuracy"]["all"]["mean"]
        report["stop_rule_1"] = "too_easy" if mean > 0.60 else "continue"
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        "FINAL_JSON",
        json.dumps(
            report
            if not args.output
            else {**report, "prompts": {name: runs["aggregate"] for name, runs in report["prompts"].items()}},
            allow_nan=False,
        ),
    )


if __name__ == "__main__":
    main()
