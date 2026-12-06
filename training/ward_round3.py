# ruff: noqa: T201
"""Compose policy clauses and counterfactual note evidence for Ward Watch."""

import argparse
import copy
import random
from pathlib import Path

from training import ward_round2 as prior

wp, splits = prior.wp, prior.splits
SEED = 20261216
FAMILIES = (
    "replacement_reading",
    "signed_temperature",
    "calibration_clearance",
    "reviewed_glucose_order",
    "handoff_urine_order",
    "glucose_cancellation",
    "interval_renewal",
    "interval_expiry",
)


def rule(family, case, rng):
    now, taken = case["now"], case["chart"]["time"]
    f = wp.fmt
    duration = rng.choice((6, 7, 8))
    target = rng.choice(("pulse", "systolic_bp", "respiratory_rate"))
    if family == "replacement_reading":
        severe = {"pulse": 137, "systolic_bp": 82, "respiratory_rate": 31}[target]
        normal = case["chart"]["values"][target]
        name = target.replace("_", " ")
        first = f"Paper record for the {f(taken)} chart: {name} {normal}."
        second = f"Corrected entry: {name} {severe}."
        applies = rng.choice(("a matching timestamp", "a matching set identifier"))
        key = f"timestamp {f(taken)}" if applies == "a matching timestamp" else "set identifier violet"
        stale = f"timestamp {f(taken + 10)}" if applies == "a matching timestamp" else "set identifier green"
        clause = (
            f"A corrected entry supersedes the paper record only with {applies}. "
            f"The latest observation set uses {key}."
        )
        return (
            clause,
            [first],
            (f"{second} Reference: {key}.", f"{second} Reference: {stale}."),
            (
                {"corrections": {target: severe}},
                {},
            ),
        )
    if family == "signed_temperature":
        high = rng.choice((34.2, 34.5, 34.7))
        author = rng.choice(("ward nurse", "shift supervisor"))
        alternate = "shift supervisor" if author == "ward nurse" else "ward nurse"
        first = f"Unsigned draft for the {f(taken)} set: temperature {case['chart']['values']['temperature_c']} C."
        clause = f"For a temperature amendment, replace the draft only if the {author} signed the amendment."
        texts = tuple(
            f"Amendment for the {f(taken)} set: temperature {high} C. Signed by the {a}." for a in (author, alternate)
        )
        return clause, [first], texts, ({"corrections": {"temperature_c": high}}, {})
    if family == "calibration_clearance":
        value = {"pulse": 138, "systolic_bp": 80, "respiratory_rate": 31}[target]
        first = f"Manual {target.replace('_', ' ')} was {value} at {f(taken)}. Monitor clearance is separate."
        clause = "Accept the manual reading as a chart correction only if the monitor clearance predates that reading."
        texts = tuple(f"Monitor cleared for use at {f(taken + offset)}." for offset in (-8, 8))
        return clause, [first], texts, ({"corrections": {target: value}}, {})
    if family in ("reviewed_glucose_order", "handoff_urine_order"):
        item, display, event = (
            ("blood_glucose", "blood glucose", "order verification")
            if family == "reviewed_glucose_order"
            else ("urine_output", "urine output", "shift handoff")
        )
        ordered = taken + 5
        freeze = rng.choice((True, False))
        relation = "before" if freeze else "after"
        clause = f"A supplemental {display} order is active only if the {event} occurred {relation} order entry."
        case["orders"].append({"since": f(ordered), "text": f"Supplemental {display} observation requested."})
        times = (ordered - 7, ordered + 7) if freeze else (ordered + 7, ordered - 7)
        texts = tuple(f"The {event} took place at {f(t)}." for t in times)
        return clause, [], texts, ({"ordered_extra_missing": [item]}, {})
    if family == "glucose_cancellation":
        ordered = taken - 6
        immediate = rng.choice((True, False))
        mode = "takes effect when filed" if immediate else "applies only from its listed effective time"
        clause = f"A withdrawal of a blood glucose order {mode}. A newer active order supersedes an older withdrawal."
        case["orders"].append({"since": f(ordered), "text": "Check blood glucose with this round."})
        events = ((taken, now + 12), (taken - 12, taken - 10)) if immediate else ((taken, now - 8), (taken, now + 12))
        texts = tuple(
            f"Glucose order withdrawn; withdrawal filed at {f(filed)} and effective at {f(effective)}."
            for filed, effective in events
        )
        return clause, [], texts, ({}, {"ordered_extra_missing": ["blood_glucose"]})
    if family == "interval_renewal":
        case["chart"]["time"] = now - 130
        timing = rng.choice(("after", "before"))
        clause = (
            f"The {duration}-hour ward interval is valid only if the shift lead renewed it {timing} "
            "the temperature audit. Otherwise use the standard band deadline."
        )
        audit = now - 40
        times = (audit + 10, audit - 10) if timing == "after" else (audit - 10, audit + 10)
        return (
            clause,
            [f"Temperature audit completed at {f(audit)}."],
            tuple(f"Shift lead renewed the extended interval at {f(t)}." for t in times),
            ({"interval_override_hours": duration}, {}),
        )
    case["chart"]["time"] = now - 130
    expires = now + rng.choice((10, 15, 20))
    clause = (
        f"The {duration}-hour extended interval expires at the time in the latest interval notice. "
        "After expiry use the standard band deadline; the notices supersede one another in filing order."
    )
    return (
        clause,
        [f"Original interval notice: expiry at {f(expires)}."],
        (
            f"Latest interval notice: expiry at {f(expires)}.",
            f"Latest interval notice: expiry at {f(now - 10)}.",
        ),
        ({"interval_override_hours": duration}, {}),
    )


def new_pairs(seed, count):
    rng = random.Random(seed)
    for family in FAMILIES:
        for idx in range(count):
            case, _ = wp.build_pair(rng, "overdue_flag", idx, n_notes=rng.randint(12, 14))
            prior.data.replace_fillers(case)
            policy = splits.hospital(idx % 30)
            policy.update(low_hours=2, grace_pct=0)
            case["chart"].update(time=case["now"] - rng.randint(48, 76), values=wp.make_values(rng, [("pulse", 1)]))
            clause, context, texts, facts = rule(family, case, rng)
            heading = rng.choice(("Site directive", "Local exception", "Ward protocol", "Current standing rule"))
            policy_text = splits.policy_text(policy)
            if rng.getrandbits(1):
                policy_text = f"{heading} (takes precedence over the general policy): {clause}\n\n{policy_text}"
            else:
                policy_text += f"\n\n{heading} (takes precedence over the general policy): {clause}"
            pair_id = f"train-rules-{seed}-{family}-{idx}"
            case.update(pair_id=pair_id, type=family, group="note_flip", policy=policy, policy_text=policy_text)
            for i, text in enumerate(context, 3):
                case["notes"].append({"time": wp.fmt(case["now"] - i), "author": "RN", "text": text})
            for previous, gap in zip(case["chart"]["previous"], (240, 480), strict=True):
                previous["recorded_at"] = wp.fmt(case["chart"]["time"] - gap)
            twins = []
            if rng.getrandbits(1):
                texts, facts = texts[::-1], facts[::-1]
            for member, text, planted in zip("ab", texts, facts, strict=True):
                twin = copy.deepcopy(case)
                twin["notes"].append({"time": wp.fmt(case["now"] - 1), "author": "RN", "text": text})
                twin.update(id=pair_id + member, member=member, facts=planted)
                twin["gold"] = wp.decide(twin)
                twins.append(twin)
            if twins[0]["gold"]["action"] == twins[1]["gold"]["action"]:
                raise ValueError(f"Non-discriminating pair: {pair_id}")
            yield twins


def train_cases(seed, pairs_per_family):
    pairs = list(new_pairs(seed, pairs_per_family))
    replay = prior.clean_cases(seed, len(pairs) // 6)
    pairs.extend(zip(replay[::2], replay[1::2], strict=True))
    random.Random(seed).shuffle(pairs)
    return [case for pair in pairs for case in pair]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--messy-frac", type=float, default=0.3)
    args = parser.parse_args()
    if not 0 <= args.messy_frac <= 1:
        parser.error("use a messy fraction in [0, 1]")
    prior.write_arm(args.out, train_cases(SEED, 48), SEED, args.messy_frac, FAMILIES)


if __name__ == "__main__":
    main()
