# ruff: noqa: T201
"""Collect on-policy GRPO rollout groups on fresh hard temporal-ordering Ward Watch cases."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import mean

import eval_ward
import run_model as runner

from training import ward_round2 as r2
from training import ward_temporal as wt

wp, splits = wt.wp, wt.splits
SEED = 20261250
GROUP_SIZE = 8
MAX_PROMPT = 4096
MAX_NEW = 320


def cases_for(
    seed: int,
    *,
    o2_pairs: int = 96,
    review_pairs: int = 96,
    vital_pairs: int = 48,
    composed_pairs: int = 48,
    messy_frac: float = 0.3,
) -> list[dict]:
    reserved = {
        *splits.SPLIT_SEEDS.values(),
        splits.MESSY_DEV_SEED,
        eval_ward.ward_hard.SEED,
        r2.data.FRESH_SEED,
        r2.SEED,
        wt.SEED,
        20261211,
    }
    if seed in reserved:
        raise ValueError(f"Seed {seed} is reserved for evaluation or prior training")
    pairs = wt.temporal_pairs(
        seed,
        o2_pairs=o2_pairs,
        review_pairs=review_pairs,
        vital_pairs=vital_pairs,
        composed_pairs=composed_pairs,
    )
    Random(seed).shuffle(pairs)
    flat = [case for pair in pairs for case in pair]
    return splits.mess_pairs(flat, seed, messy_frac) if messy_frac > 0 else flat


def take_turn(episode: runner.Episode, text: str) -> int:
    content, calls, malformed = runner.parse_hermes(text)
    if episode.token_limit_turns:
        episode.done = True
        return malformed
    if not calls:
        episode.done = True
        return malformed
    episode.step(calls, content)
    return malformed


def score(episode: runner.Episode) -> float:
    row = wp.grade(episode.case, episode.env)
    if episode.malformed or row["errors"] or episode.token_limit_turns:
        return -1.0
    if not episode.done:
        return 0.0
    if row["strict_ok"]:
        return 1.0
    if row["ok"] and not row["invented"]:
        return 0.25
    return 0.0


def branch(case: dict, stage: str, prompt_name: str) -> runner.Episode:
    episode = runner.Episode(case, eval_ward.prompt(case, prompt_name), True)
    if stage == "after_rescore":
        calls = wp.oracle_next(episode.env)
        if calls and calls[0][0] == "rescore":
            episode.step(calls, "")
    return episode


def collect(
    model,
    cases: list[dict],
    *,
    group_size: int = GROUP_SIZE,
    include_after_rescore: bool = True,
    block_cases: int = 4,
):
    for start in range(0, len(cases), block_cases):
        block = [
            (case, stage, "plain" if i % 4 < 2 else "careful")
            for i, case in enumerate(cases[start : start + block_cases])
            for stage in (
                ("first", "after_rescore")
                if include_after_rescore and case["facts"].get("corrections")
                else ("first",)
            )
        ]
        sampled = [branch(*spec) for spec in block for _ in range(group_size)]
        prompts = [model.render(ep.messages, wp.TOOLS) for ep in sampled]
        if max(map(len, model.tok(prompts, add_special_tokens=False)["input_ids"])) > MAX_PROMPT:
            raise ValueError("GRPO prefix exceeds the prompt budget")
        first = model.generate(prompts, MAX_NEW, episodes=sampled)

        capped = [bool(ep.token_limit_turns) for ep in sampled]
        traces = [[text] for text in first]
        trace_by_episode = dict(zip(sampled, traces, strict=True))
        for ep, text in zip(sampled, first, strict=True):
            ep.malformed += take_turn(ep, text)
        for _ in range(5):
            active = [ep for ep in sampled if not ep.done]
            if not active:
                break
            inputs = [model.render(ep.messages, wp.TOOLS) for ep in active]
            for ep, text in zip(active, model.generate(inputs, MAX_NEW, episodes=active), strict=True):
                trace_by_episode[ep].append(text)
                ep.malformed += take_turn(ep, text)

        for i, (case, stage, prompt_name) in enumerate(block):
            seg = slice(i * group_size, (i + 1) * group_size)
            eps = sampled[seg]
            yield (
                {
                    "prompt": prompts[i * group_size],
                    "completions": first[seg],
                    "rewards": [score(ep) for ep in eps],
                },
                {
                    "case": case["id"],
                    "pair_id": case["pair_id"],
                    "family": case["type"],
                    "stage": stage,
                    "prompt_name": prompt_name,
                    "gold": case["gold"]["action"],
                    "traces": traces[seg],
                    "capped_first": capped[seg],
                    "strict": [wp.grade(ep.case, ep.env)["strict_ok"] for ep in eps],
                    "action_ok": [wp.grade(ep.case, ep.env)["ok"] for ep in eps],
                    "malformed": [ep.malformed for ep in eps],
                    "errors": [ep.env.errors for ep in eps],
                    "token_caps": [ep.token_limit_turns for ep in eps],
                    "turn_caps": [not ep.done for ep in eps],
                },
            )


def audit(cases: list[dict]) -> dict:
    data = r2.data
    held_out = {name: splits.load(name)[0] for name in splits.SPLIT_SEEDS}
    held_out.update(
        fresh=splits.generate("test-fresh", data.FRESH_SEED),
        **{
            "dev-hard": eval_ward.ward_hard.load()[0],
            splits.MESSY_DEV: r2.mess_pairs(
                splits.generate(splits.MESSY_DEV, splits.MESSY_DEV_SEED), splits.MESSY_DEV_SEED, 1
            ),
        },
    )
    reports = {name: data.overlap(cases, split) for name, split in held_out.items()}
    if any(item["exact_cases"] or item["near_cases"] for item in reports.values()):
        raise ValueError(f"GRPO prompt overlap: {reports}")
    return reports


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--o2-pairs", type=int, default=96)
    ap.add_argument("--review-pairs", type=int, default=96)
    ap.add_argument("--vital-pairs", type=int, default=48)
    ap.add_argument("--composed-pairs", type=int, default=48)
    ap.add_argument("--messy-frac", type=float, default=0.3)
    ap.add_argument("--group-size", type=int, default=GROUP_SIZE)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--adapter-revision", default=None)
    args = ap.parse_args()
    if not 0 <= args.messy_frac <= 1:
        ap.error("messy-frac must be in [0, 1]")
    from transformers import set_seed  # noqa: PLC0415

    set_seed(args.seed)
    cases = cases_for(
        args.seed,
        o2_pairs=args.o2_pairs,
        review_pairs=args.review_pairs,
        vital_pairs=args.vital_pairs,
        composed_pairs=args.composed_pairs,
        messy_frac=args.messy_frac,
    )
    report = {
        "seed": args.seed,
        "cases": len(cases),
        "families": dict(Counter(case["type"] for case in cases)),
        "messy_fraction": args.messy_frac,
        "group_size": args.group_size,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "adapter": args.adapter,
        "adapter_revision": args.adapter_revision,
        "case_sha256": splits.digest(cases),
        "overlap": audit(cases),
    }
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
    groups, rewards = Counter(), Counter()
    by_family: dict[str, Counter] = defaultdict(Counter)
    path = args.out / "groups.jsonl"
    with path.open("w") as stream, (args.out / "rollouts.jsonl").open("w") as inspect:
        for row, meta in collect(model, cases, group_size=args.group_size):
            lengths = model.tok(row["completions"], add_special_tokens=False)["input_ids"]
            mask = [0 < len(ids) < MAX_NEW and not cap for ids, cap in zip(lengths, meta["capped_first"], strict=True)]
            by_completion = defaultdict(list)
            for completion, reward, keep in zip(row["completions"], row["rewards"], mask, strict=True):
                if keep:
                    by_completion[completion].append(reward)
            kept = [(completion, mean(scores)) for completion, scores in by_completion.items()]
            rewards.update(str(r) for r in row["rewards"])
            groups["sampled"] += 1
            fam = meta["family"]
            by_family[fam]["sampled"] += 1
            by_family[fam]["strict_ok"] += sum(meta["strict"])
            by_family[fam]["total_rollouts"] += len(meta["strict"])
            inspect.write(json.dumps({**meta, "completions": row["completions"], "rewards": row["rewards"]}) + "\n")
            unique_rewards = {r for _, r in kept}
            if len(unique_rewards) > 1:
                row["completions"], row["rewards"] = map(list, zip(*kept, strict=True))
                stream.write(json.dumps(row) + "\n")
                groups["retained"] += 1
                by_family[fam]["retained"] += 1
            elif unique_rewards == {1.0}:
                groups["all_pass"] += 1
                by_family[fam]["all_pass"] += 1
            else:
                groups["all_fail"] += 1
                by_family[fam]["all_fail"] += 1
            if groups["sampled"] % 50 == 0:
                print(
                    f"  progress: sampled={groups['sampled']} retained={groups['retained']} "
                    f"all_pass={groups['all_pass']} all_fail={groups['all_fail']}",
                    flush=True,
                )

    report.update(
        groups=dict(groups),
        rewards=dict(rewards),
        by_family={k: dict(v) for k, v in sorted(by_family.items())},
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print("TEMPORAL_GRPO_ROLLOUTS", json.dumps(report), flush=True)
    if not groups["retained"]:
        raise ValueError("No non-tied rollout groups")


if __name__ == "__main__":
    main()
