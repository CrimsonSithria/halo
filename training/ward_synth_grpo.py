# ruff: noqa: T201
"""Collect on-policy GRPO groups from the locked Round 2 messy adapter on the synthetic hard GRPO prompts.

Groups whose sampled rewards differ are kept as they are. A group where every sample misses strict credit can
be anchored with the rule engine's own first turn (reward 1.0), so the cases the policy never solves still carry a
gradient; the manifest counts natural and anchored groups separately.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import mean

import eval_ward
import run_model as runner

from training import ward_temporal_grpo as tg

wp = tg.wp
SYNTH_GRPO = ("synthetic/ward-synth-v1/grpo-hard.jsonl.gz", "synthetic/ward-synth-v2/grpo-hard.jsonl.gz")


def load_pairs(root: Path) -> dict[str, list[dict]]:
    """Every synthetic GRPO case, grouped into twin pairs by family."""
    pairs: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rel in SYNTH_GRPO:
        with gzip.open(root / rel, "rt") as stream:
            for line in stream:
                case = json.loads(line)["case"]
                pairs[(case["type"], case["pair_id"])].append(case)
    by_family: dict[str, list[list[dict]]] = defaultdict(list)
    for (family, _), members in sorted(pairs.items()):
        by_family[family].append(sorted(members, key=lambda c: c["member"]))
    return by_family


def sample_cases(root: Path, seed: int, pairs_per_family: int) -> list[dict]:
    rng = Random(seed)
    picked = []
    for _family, pairs in sorted(load_pairs(root).items()):
        picked.extend(rng.sample(pairs, min(pairs_per_family, len(pairs))))
    rng.shuffle(picked)
    return [case for pair in picked for case in pair]


def oracle_completion(model, case: dict, stage: str, prompt_name: str) -> str:
    """The rule engine's next turn, rendered by the chat template exactly as the policy would write it."""
    episode = tg.branch(case, stage, prompt_name)
    calls = wp.oracle_next(episode.env)
    if not calls:
        raise ValueError(f"No oracle turn for {case['id']} at {stage}")
    prompt = model.render(episode.messages, wp.TOOLS)
    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls],
    }
    full = model.tok.apply_chat_template(
        [*episode.messages, message], tools=wp.TOOLS, tokenize=False, **runner.template_kwargs(model.tok)
    )
    if not full.startswith(prompt):
        raise ValueError("Chat template does not extend the generation prompt")
    text = full[len(prompt) :].rstrip("\n").removesuffix("<|im_end|>")
    _content, parsed, malformed = runner.parse_hermes(text)
    if malformed or [tuple(c) for c in parsed] != [tuple(c) for c in calls]:
        raise ValueError(f"Oracle completion does not parse back: {text!r}")
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--seed", type=int, default=20261320)
    ap.add_argument("--pairs-per-family", type=int, default=40)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--block-cases", type=int, default=12)
    ap.add_argument("--anchor", choices=("none", "all_fail"), default="all_fail")
    ap.add_argument("--max-anchor-frac", type=float, default=0.5, help="anchored groups as a share of kept groups")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--adapter-revision", default=None)
    args = ap.parse_args()
    from transformers import set_seed  # noqa: PLC0415

    set_seed(args.seed)
    cases = sample_cases(args.root, args.seed, args.pairs_per_family)
    model = runner.HFModel(
        eval_ward.DEFAULT_MODEL,
        args.batch_size,
        "hermes",
        revision=eval_ward.QWEN_REVISION,
        adapter=args.adapter,
        adapter_revision=args.adapter_revision,
    )
    config = model.model.generation_config
    config.do_sample, config.temperature, config.top_p = True, args.temperature, args.top_p

    args.out.mkdir(parents=True, exist_ok=True)
    natural, anchored = [], []
    groups, rewards = Counter(), Counter()
    by_family: dict[str, Counter] = defaultdict(Counter)
    with gzip.open(args.out / "rollouts.jsonl.gz", "wt") as inspect:
        for row, meta in tg.collect(model, cases, group_size=args.group_size, block_cases=args.block_cases):
            lengths = model.tok(row["completions"], add_special_tokens=False)["input_ids"]
            keep = [
                0 < len(ids) < tg.MAX_NEW and not cap for ids, cap in zip(lengths, meta["capped_first"], strict=True)
            ]
            by_completion = defaultdict(list)
            for completion, reward, ok in zip(row["completions"], row["rewards"], keep, strict=True):
                if ok:
                    by_completion[completion].append(reward)
            kept = [(completion, mean(scores)) for completion, scores in by_completion.items()]
            fam = meta["family"]
            rewards.update(str(r) for r in row["rewards"])
            groups["sampled"] += 1
            by_family[fam]["sampled"] += 1
            by_family[fam]["strict_ok"] += sum(meta["strict"])
            by_family[fam]["rollouts"] += len(meta["strict"])
            inspect.write(json.dumps({**meta, "completions": row["completions"], "rewards": row["rewards"]}) + "\n")
            unique = {r for _, r in kept}
            tag = {"case": meta["case"], "family": fam, "stage": meta["stage"], "prompt_name": meta["prompt_name"]}
            if len(unique) > 1:
                completions, scores = map(list, zip(*kept, strict=True))
                natural.append(({"prompt": row["prompt"], "completions": completions, "rewards": scores}, tag))
                groups["natural"] += 1
                by_family[fam]["natural"] += 1
            elif unique == {1.0}:
                groups["all_pass"] += 1
                by_family[fam]["all_pass"] += 1
            else:
                groups["all_fail"] += 1
                by_family[fam]["all_fail"] += 1
                if args.anchor == "all_fail":
                    case = next(c for c in cases if c["id"] == meta["case"])
                    gold = oracle_completion(model, case, meta["stage"], meta["prompt_name"])
                    kept = [(c, r) for c, r in kept if c != gold]
                    if kept:
                        anchored.append(
                            (
                                {
                                    "prompt": row["prompt"],
                                    "completions": [gold, *(c for c, _ in kept)],
                                    "rewards": [1.0, *(r for _, r in kept)],
                                },
                                tag,
                            )
                        )
            if groups["sampled"] % 50 == 0:
                print(f"  progress: {dict(groups)} anchored_candidates={len(anchored)}", flush=True)

    cap = int(len(natural) * args.max_anchor_frac / (1 - args.max_anchor_frac)) if args.max_anchor_frac < 1 else None
    rng = Random(args.seed)
    rng.shuffle(anchored)
    anchored = anchored if cap is None else anchored[:cap]
    rows = natural + anchored
    rng.shuffle(rows)
    path = args.out / "groups.jsonl"
    with path.open("w") as stream:
        for row, _ in rows:
            stream.write(json.dumps(row) + "\n")
    for _, tag in anchored:
        by_family[tag["family"]]["anchored_kept"] += 1
    report = {
        "seed": args.seed,
        "cases": len(cases),
        "case_sha256": hashlib.sha256(json.dumps([c["id"] for c in cases]).encode()).hexdigest(),
        "families": dict(Counter(c["type"] for c in cases)),
        "group_size": args.group_size,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "adapter": args.adapter,
        "adapter_revision": args.adapter_revision,
        "anchor": args.anchor,
        "max_anchor_frac": args.max_anchor_frac,
        "groups": dict(groups),
        "rows": {"natural": len(natural), "anchored": len(anchored), "total": len(rows)},
        "rewards": dict(rewards),
        "by_family": {k: dict(v) for k, v in sorted(by_family.items())},
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print("SYNTH_GRPO_ROLLOUTS", json.dumps(report), flush=True)
    if not rows:
        raise ValueError("No trainable rollout groups")


if __name__ == "__main__":
    main()
