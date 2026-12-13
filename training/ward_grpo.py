# ruff: noqa: T201
"""Collect single-turn groups for Ward Watch consistency GRPO."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import mean

import eval_ward
import run_model as runner

from training import ward_round5 as prior

wp, splits = prior.wp, prior.splits
SEED = 20261222
GROUP_SIZE = 6
MAX_PROMPT = 4096
MAX_NEW = 320
TIME = r"\d{2}:\d{2}(?: yesterday| tomorrow)?"
CLAIMS = re.compile(rf"Observation set:\s*({TIME})\.\s*Doctor review:\s*([^.]+)\.\s*Correction:\s*([^\n]+)", re.I)
REVIEW = re.compile(rf"({TIME})\s+(predates and does not cover|follows and covers|covers)\b", re.I)
CORRECTION_NO = re.compile(r"(?:none applies|does not apply)\b", re.I)
CORRECTION_YES = re.compile(r"applies\b", re.I)


def cases_for(seed, pairs_per_family, messy_frac):
    reserved = {*splits.SPLIT_SEEDS.values(), splits.MESSY_DEV_SEED, eval_ward.ward_hard.SEED}
    if seed in reserved or seed in (prior.SEED, prior.prior.data.FRESH_SEED):
        raise ValueError("Choose a fresh training seed")
    pairs = list(prior.contrast_pairs(seed, pairs_per_family))
    Random(seed).shuffle(pairs)
    return splits.mess_pairs([case for pair in pairs for case in pair], seed, messy_frac)


def claims_agree(case, prefix, corrected, called_rescore):
    match = CLAIMS.fullmatch(prefix.strip())
    if match is None:
        return False
    set_time, review, correction = (value.lower() for value in match.groups())
    if set_time != wp.fmt(case["chart"]["time"]):
        return False
    if evidence := case.get("review_evidence"):
        match = REVIEW.match(review)
        when, covers = evidence
        if match is None or match[1] != when or (match[2] != "predates and does not cover") != covers:
            return False
    elif review != "no doctor review recorded":
        return False
    applied = bool(case["facts"].get("corrections"))
    if applied:
        return bool(CORRECTION_YES.match(correction)) and (corrected or called_rescore)
    return bool(CORRECTION_NO.match(correction)) and not (corrected or called_rescore)


def take_turn(episode, text):
    content, calls, malformed = runner.parse_hermes(text)
    if episode.token_limit_turns:
        episode.done = True
        return malformed
    if not calls:
        episode.done = True
        return malformed
    prefix = text.partition("<tool_call>")[0].strip()
    if any(name in wp.ACTION_TOOLS or name == "rescore" for name, _ in calls):
        agreed = claims_agree(
            episode.case, prefix, bool(episode.env.corrections), any(name == "rescore" for name, _ in calls)
        )
        episode.consistency.append(agreed)
    episode.step(calls, content)
    return malformed


def score(episode):
    row = wp.grade(episode.case, episode.env)
    if episode.malformed or row["errors"] or episode.token_limit_turns:
        return -1.0
    if not row["strict_ok"] or not episode.done:
        return 0.0
    return 1.2 if episode.consistency and all(episode.consistency) else 1.0


def branch(case, stage, prompt):
    episode = runner.Episode(case, eval_ward.prompt(case, prompt), True)
    episode.consistency = []
    if stage == "after_rescore":
        episode.step(wp.oracle_next(episode.env), prior.reason(case))
    return episode


def counterfactuals(own, twin):
    own_reason, own_tag, own_tools = own.partition("<tool_call>")
    twin_reason, twin_tag, twin_tools = twin.partition("<tool_call>")
    if not own_tag or not twin_tag:
        return []
    return list(dict.fromkeys([twin, own_reason + twin_tag + twin_tools, twin_reason + own_tag + own_tools]))


def collect(model, cases):
    for start in range(0, len(cases), 4):
        block = [
            (case, stage, "plain" if i < 2 else "careful")
            for i, case in enumerate(cases[start : start + 4])
            for stage in (("first", "after_rescore") if case["facts"].get("corrections") else ("first",))
        ]
        sampled = [branch(*spec) for spec in block for _ in range(GROUP_SIZE)]
        prompts = [model.render(ep.messages, wp.TOOLS) for ep in sampled]
        if max(map(len, model.tok(prompts, add_special_tokens=False)["input_ids"])) > MAX_PROMPT:
            raise ValueError("GRPO prefix exceeds the prompt budget")
        natural = model.generate(prompts, MAX_NEW, episodes=sampled)
        samples = [slice(i * GROUP_SIZE, (i + 1) * GROUP_SIZE) for i in range(len(block))]
        proposals = [
            next(
                (
                    t
                    for t, ep in zip(natural[s], sampled[s], strict=True)
                    if not ep.token_limit_turns and "<tool_call>" in t
                ),
                "",
            )
            for s in samples
        ]
        first, episodes, segments, sources = [], [], [], []
        for i, (case, stage, prompt) in enumerate(block):
            twin_idx = next(
                j
                for j, (other, other_stage, _) in enumerate(block)
                if other_stage == "first" and other["pair_id"] == case["pair_id"] and other["id"] != case["id"]
            )
            alternatives = counterfactuals(proposals[i], proposals[twin_idx])
            segments.append(slice(len(first), len(first) + GROUP_SIZE + len(alternatives)))
            first.extend(natural[samples[i]] + alternatives)
            episodes.extend(sampled[samples[i]] + [branch(case, stage, prompt) for _ in alternatives])
            sources.extend(["sample"] * GROUP_SIZE + ["twin"] * len(alternatives))

        capped = [bool(episode.token_limit_turns) for episode in episodes]
        traces = [[text] for text in first]
        trace_by_episode = dict(zip(episodes, traces, strict=True))
        for episode, text in zip(episodes, first, strict=True):
            episode.malformed += take_turn(episode, text)
        for _ in range(5):
            active = [episode for episode in episodes if not episode.done]
            if not active:
                break
            inputs = [model.render(ep.messages, wp.TOOLS) for ep in active]
            for episode, text in zip(active, model.generate(inputs, MAX_NEW, episodes=active), strict=True):
                trace_by_episode[episode].append(text)
                episode.malformed += take_turn(episode, text)
        for i, (case, stage, _) in enumerate(block):
            segment = segments[i]
            yield (
                {
                    "prompt": prompts[i * GROUP_SIZE],
                    "completions": first[segment],
                    "rewards": [score(episode) for episode in episodes[segment]],
                },
                {
                    "case": case["id"],
                    "family": case["type"],
                    "stage": stage,
                    "traces": traces[segment],
                    "sources": sources[segment],
                    "capped_first": capped[segment],
                    "strict": [wp.grade(ep.case, ep.env)["strict_ok"] for ep in episodes[segment]],
                    "malformed": [ep.malformed for ep in episodes[segment]],
                    "errors": [ep.env.errors for ep in episodes[segment]],
                    "token_caps": [ep.token_limit_turns for ep in episodes[segment]],
                    "turn_caps": [not ep.done for ep in episodes[segment]],
                },
            )


def audit(cases):
    data = prior.prior.data
    held_out = {name: splits.load(name)[0] for name in splits.SPLIT_SEEDS}
    held_out.update(
        fresh=splits.generate("test-fresh", data.FRESH_SEED),
        **{
            "dev-hard": eval_ward.ward_hard.load()[0],
            splits.MESSY_DEV: prior.prior.mess_pairs(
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
    ap.add_argument("--pairs-per-family", type=int, required=True)
    ap.add_argument("--messy-frac", type=float, default=0.3)
    ap.add_argument("--adapter", required=True)
    args = ap.parse_args()
    if args.pairs_per_family < 1 or not 0 <= args.messy_frac <= 1:
        ap.error("provide positive pairs per family and a messy fraction in [0, 1]")
    from transformers import set_seed  # noqa: PLC0415

    set_seed(args.seed)
    cases = cases_for(args.seed, args.pairs_per_family, args.messy_frac)
    report = {
        "seed": args.seed,
        "cases": len(cases),
        "families": dict(Counter(case["type"] for case in cases)),
        "messy_fraction": args.messy_frac,
        "case_sha256": splits.digest(cases),
        "overlap": audit(cases),
    }
    model = runner.HFModel(
        eval_ward.DEFAULT_MODEL, 32, "hermes", revision=eval_ward.QWEN_REVISION, adapter=args.adapter
    )
    config = model.model.generation_config
    config.do_sample, config.temperature, config.top_p = True, 0.8, 0.95
    args.out.mkdir(parents=True, exist_ok=False)
    groups, rewards = Counter(), Counter()
    path = args.out / "groups.jsonl"
    with path.open("w") as stream, (args.out / "rollouts.jsonl").open("w") as inspect:
        for row, meta in collect(model, cases):
            # EOS is reserved by Halo's offline trainer. Do not teach capped completions to stop.
            lengths = model.tok(row["completions"], add_special_tokens=False)["input_ids"]
            mask = [0 < len(ids) < MAX_NEW and not cap for ids, cap in zip(lengths, meta["capped_first"], strict=True)]
            by_completion = defaultdict(list)
            for completion, reward, keep in zip(row["completions"], row["rewards"], mask, strict=True):
                if keep:
                    by_completion[completion].append(reward)
            kept = [(completion, mean(scores)) for completion, scores in by_completion.items()]
            rewards.update(row["rewards"])
            groups["sampled"] += 1
            inspect.write(json.dumps({**meta, "completions": row["completions"], "rewards": row["rewards"]}) + "\n")
            if len({reward for _, reward in kept}) > 1:
                row["completions"], row["rewards"] = map(list, zip(*kept, strict=True))
                stream.write(json.dumps(row) + "\n")
                groups["retained"] += 1
    report.update(groups=dict(groups), rewards=dict(rewards), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print("GRPO_ROLLOUTS", json.dumps(report), flush=True)
    if not groups["retained"]:
        raise ValueError("No non-tied rollout groups")


if __name__ == "__main__":
    main()
