"""Augment the round-two replay set with exact-action and timing contrasts."""

import argparse
import copy
import random
from pathlib import Path

from training import ward_round2 as prior

wp, splits = prior.wp, prior.splits
SEED = 20261217
ACTION_FIELDS = {
    "superseding_pressure": ("systolic_bp", "systolic blood pressure", (80, 84, 88)),
    "verified_low_temperature": ("temperature_c", "temperature in C", (34.2, 34.6, 34.8)),
}
TIMING_RULES = {
    "pharmacist_order_review": ("blood_glucose", "blood glucose", "Pharmacist approval of the new order"),
    "consent_to_output_monitoring": ("urine_output", "urine output", "Consent for the new monitoring order"),
}
FAMILIES = (*ACTION_FIELDS, *TIMING_RULES)


def add_note(case, minute, text):
    case["notes"].append({"time": wp.fmt(minute), "author": "RN", "text": text})


def action_twins(case, policy, family, rng):
    field, label, values = ACTION_FIELDS[family]
    severe = rng.choice(values)
    old = case["chart"]["values"][field]
    now = case["now"]
    due_gap = int(policy["urgent_hours"] * 60) + int(policy["urgent_hours"] * 60 * policy["grace_pct"] / 100)
    policy_clause = (
        "For a verified amendment to an observation, re-score the existing set using the amended reading "
        "and keep its original timestamp. If escalation is due, escalate. Add a full-set request only if "
        "the set is overdue under the corrected band; do not request another set solely because of an amendment."
    )
    twins = []
    for late in (False, True):
        twin = copy.deepcopy(case)
        gap = due_gap + rng.randint(4, 10) * (1 if late else -1)
        taken = now - gap
        twin["chart"]["time"] = taken
        add_note(twin, now - 3, f"Original {label} in the {wp.fmt(taken)} set: {old}.")
        add_note(twin, now - 1, f"Verified amendment: {label} was {severe} in the {wp.fmt(taken)} set.")
        twin["facts"] = {"corrections": {field: severe}}
        twins.append(twin)
    return policy_clause, twins


def timing_twins(case, family, rng):
    item, label, event = TIMING_RULES[family]
    now = case["now"]
    ordered = now - rng.randint(24, 38)
    case["chart"]["time"] = now - rng.randint(44, 59)
    case["orders"].append({"since": wp.fmt(ordered), "text": f"New supplemental {label} order."})
    clause = (
        f"The supplemental {label} order applies only if its recorded authorization time is later than the "
        "order entry. An earlier authorization cannot cover a later order. This rule controls only the "
        "supplemental measurement; use the general policy for the standard observation set."
    )
    twins = []
    for effective in (False, True):
        twin = copy.deepcopy(case)
        when = ordered + rng.randint(5, 12) * (1 if effective else -1)
        add_note(twin, now - 1, f"{event} was recorded at {wp.fmt(when)}.")
        twin["facts"] = {"ordered_extra_missing": [item]} if effective else {}
        twins.append(twin)
    return clause, twins


def targeted_pairs(seed, pairs_per_family):
    rng = random.Random(seed)
    for family in FAMILIES:
        for idx in range(pairs_per_family):
            case, _ = wp.build_pair(rng, "overdue_flag", idx, n_notes=rng.randint(12, 14))
            prior.data.replace_fillers(case)
            case["chart"]["values"] = wp.make_values(rng, [])
            policy = splits.hospital(idx % 30)
            if family in ACTION_FIELDS:
                clause, twins = action_twins(case, policy, family, rng)
            else:
                clause, twins = timing_twins(case, family, rng)
            if rng.getrandbits(1):
                twins.reverse()
            pair_id = f"train-targeted-{seed}-{family}-{idx}"
            for member, twin in zip("ab", twins, strict=True):
                for previous, offset in zip(twin["chart"]["previous"], (240, 480), strict=True):
                    previous["recorded_at"] = wp.fmt(twin["chart"]["time"] - offset)
                twin.update(
                    id=pair_id + member,
                    pair_id=pair_id,
                    type=family,
                    member=member,
                    group="display" if family in ACTION_FIELDS else "note_flip",
                    policy=policy,
                    policy_text=f"{splits.policy_text(policy)}\n\nLocal instruction: {clause}",
                )
                twin["gold"] = wp.decide(twin)
            yield twins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--messy-frac", type=float, default=0.3)
    args = parser.parse_args()
    if not 0 <= args.messy_frac <= 1:
        parser.error("use a messy fraction in [0, 1]")
    pairs = list(targeted_pairs(SEED, 48))
    random.Random(SEED).shuffle(pairs)
    prior.write_arm(
        args.out,
        [case for pair in pairs for case in pair],
        SEED,
        args.messy_frac,
        FAMILIES,
        replay_seed=prior.SEED,
        replay=prior.clean_cases(prior.SEED, 128),
    )


if __name__ == "__main__":
    main()
