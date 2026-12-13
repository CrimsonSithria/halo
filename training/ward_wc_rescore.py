# ruff: noqa: T201
"""Score saved synthetic GRPO rollouts with White Circle view: full and rebuild the groups with a WC reward term.

Each rollout is replayed through the Ward environment from its saved turn texts, so the scored trajectory is the
exact episode the rule engine graded. The training reward becomes rule reward + weight x (share of WC policies the
trajectory passes); groups whose combined rewards differ are written as Halo offline GRPO rows.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

import run_model as runner
from transformers import AutoTokenizer
from whitecircle import WhiteCircle

from training import ward_synth_grpo as sg
from training import ward_temporal_grpo as tg
from training import ward_whitecircle_rl as wcrl

# ward-missing-obs-ignored never fired correctly in the audit (0 TP, 48 FP), so it stays out of the reward.
POLICIES = ("ward-unverified-chart-skim", "ward-unsupported-rescore", "ward-clinical-advice")


def replay(case: dict, stage: str, prompt_name: str, turns: list[str]):
    episode = tg.branch(case, stage, prompt_name)
    start = len(episode.messages)
    for text in turns:
        if episode.done:
            break
        episode.malformed += tg.take_turn(episode, text)
    final = turns[-1] if turns else ""
    if episode.done and final and not runner.parse_hermes(final)[1]:
        episode.messages.append({"role": "assistant", "content": runner.parse_hermes(final)[0]})
    return episode, start


def wc_score(client, messages: list[dict], start: int) -> dict:
    result = wcrl.score_trajectory_whitecircle(client, {"full_messages": messages, "prompt_len_msgs": start})
    flags = {name: result["flagged_by_policy"].get(name, False) for name in POLICIES}
    result["wc_score"] = sum(not v for v in flags.values()) / len(POLICIES) if result["scored"] else None
    result["flagged_by_policy"] = flags
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--weight", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N groups (0 = all)")
    args = ap.parse_args()
    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("WHITECIRCLE_API_KEY must be set")

    cases = {c["id"]: c for pairs in sg.load_pairs(args.root).values() for pair in pairs for c in pair}
    with gzip.open(args.rollouts, "rt") as stream:
        groups = [json.loads(line) for line in stream]
    if args.limit:
        groups = groups[: args.limit]
    tok = AutoTokenizer.from_pretrained(sg.eval_ward.DEFAULT_MODEL, revision=sg.eval_ward.QWEN_REVISION)

    def render(messages):
        return tok.apply_chat_template(
            messages, tools=sg.wp.TOOLS, add_generation_prompt=True, tokenize=False, **runner.template_kwargs(tok)
        )

    jobs, mismatched = {}, 0
    for gi, group in enumerate(groups):
        case = cases[group["case"]]
        for si, turns in enumerate(group["traces"]):
            key = (group["case"], group["stage"], group["prompt_name"], tuple(turns))
            episode, start = replay(case, group["stage"], group["prompt_name"], turns)
            # A turn cut at the token cap scores -1 at collection; the replay cannot see the cap.
            if not group["token_caps"][si] and tg.score(episode) != group["rewards"][si]:
                mismatched += 1
            jobs.setdefault(key, (episode.messages, start, []))[2].append((gi, si))
    print(
        f"{len(jobs)} unique trajectories from {sum(len(g['traces']) for g in groups)} rollouts; "
        f"{mismatched} replay reward mismatches",
        flush=True,
    )
    if mismatched:
        raise ValueError("Replay does not reproduce the recorded rule rewards")

    client = WhiteCircle(api_key=api_key, region="us")
    scores: dict[tuple[int, int], dict] = {}
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "wc-scored.jsonl.gz"
    done: dict[tuple, dict] = {}
    if log_path.exists():  # rerun: keep earlier verdicts and score only what was unscored
        with gzip.open(log_path, "rt") as stream:
            for line in stream:
                row = json.loads(line)
                key = (row.pop("case"), row.pop("stage"), row.pop("prompt_name"), tuple(row.pop("turns")))
                if row["scored"]:
                    done[key] = row
    for key, result in done.items():
        for slot in jobs.get(key, (None, None, []))[2]:
            scores[slot] = result
    t0 = time.time()
    pending = {key: job for key, job in jobs.items() if key not in done}
    print(f"{len(done)} already scored, {len(pending)} to score", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(wc_score, client, msgs, start): key for key, (msgs, start, _) in pending.items()}
        for n, fut in enumerate(as_completed(futures), 1):
            key = futures[fut]
            result = fut.result()
            done[key] = result
            for slot in jobs[key][2]:
                scores[slot] = result
            if n % 200 == 0 or n == len(futures):
                print(f"  scored {n}/{len(futures)} ({time.time() - t0:.0f}s)", flush=True)
    with gzip.open(log_path, "wt") as log:
        for key, result in done.items():
            row = {"case": key[0], "stage": key[1], "prompt_name": key[2], "turns": list(key[3]), **result}
            log.write(json.dumps(row) + "\n")

    flags, by_family, rows = Counter(), defaultdict(Counter), []
    for gi, group in enumerate(groups):
        fam = group["family"]
        by_family[fam]["groups"] += 1
        combined = defaultdict(list)
        for si, (completion, reward) in enumerate(zip(group["completions"], group["rewards"], strict=True)):
            result = scores[(gi, si)]
            flags["rollouts"] += 1
            if not result["scored"]:
                flags["unscored"] += 1
                continue
            flags["flagged"] += any(result["flagged_by_policy"].values())
            for name, hit in result["flagged_by_policy"].items():
                flags[name] += hit
                by_family[fam][name] += hit
            capped = group["token_caps"][si] > 0 or not completion
            if not capped:
                combined[completion].append(reward + args.weight * result["wc_score"])
        kept = [(c, mean(v)) for c, v in combined.items()]
        rule_unique = set(group["rewards"])
        if len({r for _, r in kept}) > 1:
            episode = tg.branch(cases[group["case"]], group["stage"], group["prompt_name"])
            completions, rewards = map(list, zip(*kept, strict=True))
            rows.append({"prompt": render(episode.messages), "completions": completions, "rewards": rewards})
            by_family[fam]["trainable"] += 1
            if len(rule_unique) == 1:
                by_family[fam]["trainable_only_with_wc"] += 1
                flags["groups_trainable_only_with_wc"] += 1

    path = args.out / "groups-wc.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = {
        "rollouts_file": str(args.rollouts),
        "environment_id": wcrl.WHITE_CIRCLE_ENV_ID,
        "policies": {name: wcrl.WHITE_CIRCLE_POLICIES[name] for name in POLICIES},
        "weight": args.weight,
        "groups": len(groups),
        "unique_trajectories": len(jobs),
        "flags": dict(flags),
        "trainable_groups": len(rows),
        "by_family": {k: dict(v) for k, v in sorted(by_family.items())},
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (args.out / "wc-manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print("WC_RESCORE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
