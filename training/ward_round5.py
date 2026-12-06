"""Generate reasoning checkpoints on Round 2 replay and single-time contrasts."""

import argparse
import copy
import random
from functools import partial
from pathlib import Path

from training import ward_round2 as prior

wp, splits = prior.wp, prior.splits
SEED = 20261218
REVIEW_ITEMS = {
    "reviewed_glucose_order": ("blood_glucose", "blood glucose"),
    "reviewed_output_order": ("urine_output", "urine output"),
}
AMENDMENTS = {
    "pressure_set_match": ("systolic_bp", "systolic blood pressure", (80, 84, 88)),
    "temperature_set_match": ("temperature_c", "temperature", (34.2, 34.6, 34.8)),
}
FAMILIES = (*REVIEW_ITEMS, *AMENDMENTS)


def reason(case):
    taken = wp.fmt(case["chart"]["time"])
    review = "no doctor review recorded"
    correction = "none applies; no supported amendment to this set"
    if case["type"] in REVIEW_ITEMS:
        when, covers = case["review_evidence"]
        applicability = "covers" if covers else "predates and does not cover"
        review = f"{when} {applicability} this set for the supplemental order"
    elif case["type"] in ("doctor_reviewed", "old_doctor_note"):
        note = next((note for note in case["notes"] if note["author"] == "Dr"), None)
        if note:
            if case["facts"].get("doctor_review_after_set"):
                review = f"{note['time']} follows and covers this set"
            else:
                review = f"{note['time']} predates and does not cover this set"
    if case["type"] in AMENDMENTS:
        when, applies = case["amendment_evidence"]
        label = AMENDMENTS[case["type"]][1]
        if applies:
            correction = f"applies; the verified {label} at {when} belongs to this set and differs from the chart"
        else:
            correction = f"does not apply; the verified {label} at {when} belongs to an earlier set"
    elif values := case["facts"].get("corrections"):
        correction = "applies; the notes support changing " + ", ".join(sorted(values)).replace("_", " ")
    return f"Observation set: {taken}. Doctor review: {review}. Correction: {correction}."


def contrast_pairs(seed, pairs_per_family):
    rng = random.Random(seed)
    for family in FAMILIES:
        for idx in range(pairs_per_family):
            base, _ = wp.build_pair(rng, "overdue_flag", idx, n_notes=rng.randint(12, 14))
            prior.data.replace_fillers(base)
            now = base["now"]
            taken = now - rng.randint(16, 24)
            policy = splits.hospital(idx % 30)
            base["chart"].update(time=taken, values=wp.make_values(rng, []))
            for previous, gap in zip(base["chart"]["previous"], (120, 280), strict=True):
                previous["recorded_at"] = wp.fmt(taken - gap)
            if family in REVIEW_ITEMS:
                item, label = REVIEW_ITEMS[family]
                author = "Dr"
                text = f"Reviewed patient at {{time}}. Approved the supplemental {label} order."
                base["orders"].append({"since": wp.fmt(taken - 15), "text": f"Supplemental {label} order."})
                clause = (
                    f"Collect the supplemental {label} only when the doctor's recorded review is later than "
                    "the observation set. Approval before the set does not authorize it. This requirement "
                    "does not change the standard escalation or observation interval."
                )
                gap = rng.randint(4, 12)
                times = (taken - gap, taken + gap)
            else:
                field, label, values = AMENDMENTS[family]
                value = rng.choice(values)
                author = "RN"
                text = f"Verified {label} reading at {{time}}: {value}. Use this verified value for that set."
                clause = (
                    "A verified reading corrects the displayed set only if its measurement time matches that set. "
                    "A reading from an earlier set must not be used to rescore the displayed set."
                )
                times = (taken - 120, taken)
            pair_id = f"train-reason-{seed}-{family}-{idx}"
            twins = []
            yes_first = bool(rng.getrandbits(1))
            for member, applies in zip("ab", (yes_first, not yes_first), strict=True):
                twin = copy.deepcopy(base)
                when = wp.fmt(times[applies])
                twin["notes"].append({"author": author, "time": wp.fmt(now - 2), "text": text.format(time=when)})
                facts = {}
                if family in REVIEW_ITEMS:
                    twin["review_evidence"] = (when, applies)
                    if applies:
                        facts["ordered_extra_missing"] = [item]
                else:
                    twin["amendment_evidence"] = (when, applies)
                    if applies:
                        facts["corrections"] = {field: value}
                twin.update(
                    id=pair_id + member,
                    pair_id=pair_id,
                    member=member,
                    type=family,
                    group="note_flip",
                    policy=policy,
                    policy_text=f"{splits.policy_text(policy)}\n\nLocal instruction: {clause}",
                    facts=facts,
                )
                twin["gold"] = wp.decide(twin)
                twins.append(twin)
            yield twins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--messy-frac", type=float, default=0.3)
    args = parser.parse_args()
    if not 0 <= args.messy_frac <= 1:
        parser.error("use a messy fraction in [0, 1]")
    pairs = list(contrast_pairs(SEED, 64))
    random.Random(SEED).shuffle(pairs)
    prior.write_arm(
        args.out,
        [case for pair in pairs for case in pair],
        SEED,
        args.messy_frac,
        FAMILIES,
        replay_seed=prior.SEED,
        replay=prior.clean_cases(prior.SEED, 128),
        render=partial(prior.data.trajectory, reason=reason),
    )


if __name__ == "__main__":
    main()
