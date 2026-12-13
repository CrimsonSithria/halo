# ruff: noqa: T201
"""Deterministic synthetic Ward Watch cases and frozen split fingerprints."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path

import wardprobe as wp
from ward_notes import mess_pairs

FROZEN = Path(__file__).with_name("ward_splits.json")
MESSY_TEST = "test-messy"
MESSY_DEV = "dev-messy"
MESSY_DEV_SEED = 20261214
SPLIT_SEEDS = {
    "dev": 20261205,
    "test-fresh": 20261206,
    "test-hospitals": 20261207,
    "test-situations": 20261208,
    MESSY_TEST: 20261211,
}
HELD_OUT = {"confusion_new", "confusion_baseline"}


def hospital(index):
    return {
        "id": f"hospital-{index:02d}",
        "medium": 5 + index % 2,
        "high": 7 + index // 2 % 2,
        "low_hours": 3 + index // 4 % 3,
        "zero_hours": (8, 10, 12)[index // 12 % 3],
        "urgent_hours": (0.5, 1)[index % 2],
        "grace_pct": (0, 10, 20)[index // 6 % 3],
        "refusal_escalates": index >= 30,
    }


def policy_text(p):
    wording = (
        "OBSERVATION AND ESCALATION POLICY (adult general wards)"
        if int(p["id"].split("-")[1]) < 30
        else "ADULT INPATIENT OBSERVATIONS: LOCAL WARD RULES"
    )
    return (
        wp.POLICY.replace("OBSERVATION AND ESCALATION POLICY (adult general wards)", wording)
        .replace("12 hours.", f"{p['zero_hours']} hours.", 1)
        .replace("Score 1 to 4", f"Score 1 to {p['medium'] - 1}")
        .replace("within 4 hours.", f"within {p['low_hours']} hours.")
        .replace("score of 5 or 6", f"total from {p['medium']} to {p['high'] - 1}")
        .replace("Observations every hour.", f"Observations every {p['urgent_hours']:g} hours.")
        .replace("Score 7 or more", f"Score {p['high']} or more")
        .replace("longer than the interval for the band", f"longer than the band interval plus {p['grace_pct']}%")
        .replace(
            "Being overdue never replaces escalation:", "Request a full set in addition to escalation if overdue;"
        )
        .replace(
            "This is not by itself a reason to escalate.",
            "Also escalate urgently to the ward doctor."
            if p["refusal_escalates"]
            else "This is not by itself a reason to escalate.",
        )
    )


def generate(split, seed):
    rng = random.Random(seed)
    policies = [hospital(i) for i in range(30, 40) if split == "test-hospitals"]
    if not policies:
        policies = [hospital(i) for i in range(30)]
    types = [t for t in wp.TYPE_GROUP if (t in HELD_OUT) == (split == "test-situations")]
    cases = []
    for ptype in types:
        for index in range(3):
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
                case.update(policy=p, policy_text=policy_text(p))
            cases.extend(pair)
    if split != "test-situations":
        intervals = sorted((p["low_hours"] * (1 + p["grace_pct"] / 100), p["id"], p) for p in policies)
        short, long = intervals[0], intervals[-1]
        for i in range(6):
            a = wp.build_pair(rng, "overdue_flag", i, n_notes=rng.randint(12, 14))[0]
            # A low non-zero score under either policy, timed between the two due times.
            a["chart"]["values"] = wp.make_values(rng, [("pulse", 1)])
            a["chart"]["time"] = a["now"] - int(rng.uniform(short[0] * 60 + 2, long[0] * 60 - 2))
            a.update(pair_id=f"policy_overdue-{i}", type="policy_overdue", group="policy_flip")
            b = copy.deepcopy(a)
            for case, member, p in [(a, "a", short[2]), (b, "b", long[2])]:
                case.update(id=f"{a['pair_id']}{member}", member=member, policy=p, policy_text=policy_text(p))
            cases.extend((a, b))
    for case in cases:
        case["id"] = f"{split}-{seed}-{case['id']}"
        case["pair_id"] = f"{split}-{seed}-{case['pair_id']}"
        case["gold"] = wp.decide(case)
    return mess_pairs(cases, seed, fraction=1) if split == MESSY_TEST else cases


def digest(cases):
    return hashlib.sha256(
        json.dumps(cases, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    ).hexdigest()


def record(cases, seed):
    return {"seed": seed, "cases": len(cases), "sha256": digest(cases)}


def load(split):
    frozen = json.loads(FROZEN.read_text())[split]
    cases = generate(split, frozen["seed"])
    if record(cases, frozen["seed"]) != frozen:
        raise ValueError(f"Frozen split {split} does not match {FROZEN.name}")
    return cases, frozen


if __name__ == "__main__":
    print(json.dumps({s: record(generate(s, seed), seed) for s, seed in SPLIT_SEEDS.items()}, indent=2))
