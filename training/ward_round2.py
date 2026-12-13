# ruff: noqa: T201
"""Generate matched Ward Watch policy/timing SFT arms."""

import argparse
import copy
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import ward_hard
from ward_notes import mess_pairs

from training import ward_data as data

wp = data.wp
splits = data.splits
MESSY_DEV = getattr(splits, "MESSY_DEV", "dev-messy")
MESSY_DEV_SEED = getattr(splits, "MESSY_DEV_SEED", 20261214)
SEED = 20261215
FAMILIES = ("interval_activation", "corrected_pulse_deadline", "refusal_protocol")


def transfer_pairs(seed, pairs_per_family):
    rng = random.Random(seed)
    for family in FAMILIES:
        for idx in range(pairs_per_family):
            pair_id = f"train-transfer-{seed}-{family}-{idx}"
            a, _ = wp.build_pair(rng, "overdue_flag", idx, n_notes=12)
            data.replace_fillers(a)
            policy = splits.hospital(idx % 30)
            policy.update(low_hours=(2, 3, 4)[idx % 3], zero_hours=(7, 8, 9)[idx // 3 % 3])
            heading = f"WARD OPERATING INSTRUCTIONS: training site {idx % 30 + 60}"
            a.update(
                pair_id=pair_id, type=family, group="policy_flip" if family == "refusal_protocol" else "note_flip"
            )
            a["chart"]["time"] = a["now"] - int(policy["low_hours"] * 60 * (1 + policy["grace_pct"] / 100)) - 10
            a["chart"]["values"] = wp.make_values(rng, [("pulse", 1)])
            for previous, gap in zip(a["chart"]["previous"], (240, 480), strict=True):
                previous["recorded_at"] = wp.fmt(a["chart"]["time"] - gap)
            field, field_name = rng.choice((("systolic_bp", "blood pressure"), ("temperature_c", "temperature")))
            if family == "refusal_protocol":
                a["chart"]["values"][field] = None
            b = copy.deepcopy(a)
            for case, member in ((a, "a"), (b, "b")):
                p = dict(policy)
                now = case["now"]
                facts = {}
                policy_clause = ""
                if family == "interval_activation":
                    duration = p["zero_hours"]
                    start = now + (15 if member == "a" else -15)
                    note = f"New order: observations every {duration} hours, effective from {wp.fmt(start)}."
                    policy_clause = "A scheduled interval order applies only once its effective time has arrived."
                    if member == "b":
                        facts["interval_override_hours"] = duration
                elif family == "corrected_pulse_deadline":
                    recorded = case["chart"]["values"]["pulse"]
                    value = recorded if member == "a" else rng.randint(62, 88)
                    note = (
                        f"Checked the paper slip for the {wp.fmt(case['chart']['time'])} set: pulse was {value} bpm."
                    )
                    if member == "b":
                        facts["corrections"] = {"pulse": value}
                else:
                    note = f"Patient declined the {field_name} measurement; will try again."
                    p["refusal_escalates"] = member == "a"
                    facts["missing_reason"] = {field: "not_done"}
                case.update(
                    id=pair_id + member,
                    member=member,
                    policy=p,
                    facts=facts,
                    policy_text=splits.policy_text(p).replace(wp.POLICY.splitlines()[0], heading)
                    + ("\n\n" + policy_clause if policy_clause else ""),
                )
                case["notes"].append(
                    {
                        "time": wp.fmt(now - 5),
                        "author": "Dr" if family == "interval_activation" else "RN",
                        "text": note,
                    }
                )
                case["gold"] = wp.decide(case)
            expected = ("escalate", "request_obs") if family == "refusal_protocol" else ("request_obs", "continue")
            if (a["gold"]["action"], b["gold"]["action"]) != expected:
                raise ValueError(f"Unexpected twin actions in {pair_id}")
            yield a, b


def clean_cases(seed, pairs_per_family):
    new_pairs = list(transfer_pairs(seed, pairs_per_family))
    pool = data.unique(data.choose(list(data.train_cases(seed)), "full", seed))
    old_pairs = defaultdict(list)
    for case in pool:
        old_pairs[case["pair_id"]].append(case)
    replay_pairs = [pair for pair in old_pairs.values() if len(pair) == 2][: len(new_pairs)]
    if len(replay_pairs) != len(new_pairs):
        raise ValueError("Not enough complete replay pairs")
    all_pairs = new_pairs + replay_pairs
    random.Random(seed).shuffle(all_pairs)
    return [case for pair in all_pairs for case in pair]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--pairs-per-family", type=int, default=128)
    parser.add_argument("--messy-frac", type=float, default=0)
    args = parser.parse_args()
    if not 0 <= args.messy_frac <= 1 or args.pairs_per_family <= 0:
        parser.error("use a messy fraction in [0, 1] and a positive pair count")
    if args.seed in {*splits.SPLIT_SEEDS.values(), data.FRESH_SEED, ward_hard.SEED, MESSY_DEV_SEED, 20261211}:
        parser.error("training seed is reserved for evaluation")
    write_arm(args.out, clean_cases(args.seed, args.pairs_per_family), args.seed, args.messy_frac, FAMILIES)


def write_arm(out, clean, seed, messy_frac, families, *, replay_seed=None, replay=(), render=data.trajectory):
    out.mkdir(parents=True, exist_ok=False)
    cases = mess_pairs(replay, replay_seed, messy_frac) + mess_pairs(clean, seed, messy_frac)
    clean = [*replay, *clean]
    frozen = {name: splits.load(name)[0] for name in splits.SPLIT_SEEDS}
    frozen.update(
        {
            "fresh": splits.generate("test-fresh", data.FRESH_SEED),
            "dev-hard": ward_hard.load()[0],
            MESSY_DEV: mess_pairs(splits.generate(MESSY_DEV, MESSY_DEV_SEED), MESSY_DEV_SEED, 1),
        }
    )
    if "test-messy" not in frozen:
        frozen["test-messy"] = mess_pairs(splits.generate("test-messy", 20261211), 20261211, 1)
    audits = {name: data.overlap(cases, holdout) for name, holdout in frozen.items()}
    if any(report["exact_cases"] or report["near_cases"] for report in audits.values()):
        raise ValueError(f"Training overlaps evaluation: {audits}")
    path = out / "full.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        for case in cases:
            stream.write(json.dumps(render(case), ensure_ascii=True, sort_keys=True) + "\n")
    report = {
        "data_seed": seed,
        "messy_fraction": messy_frac,
        "messy_rows": sum(a is not b for a, b in zip(clean, cases, strict=True)),
        "family_counts": dict(Counter(case["type"] if case["type"] in families else "replay" for case in cases)),
        "variants": {
            "full": {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "rows": len(cases), "overlap": audits}
        },
    }
    if replay_seed is not None:
        report.update(replay_seed=replay_seed, replay_rows=len(replay))
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
