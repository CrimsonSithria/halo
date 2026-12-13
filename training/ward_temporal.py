# ruff: noqa: T201
"""Generate varied free-text temporal-ordering Ward Watch SFT data with Round 2 replay."""

from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import ward_hard

from training import ward_round2 as prior

wp = prior.wp
splits = prior.splits
SEED = 20261233
FAMILIES = (
    "o2_state_timeline",
    "review_order_timing",
    "vital_amendment_timing",
    "composed_o2_and_review",
)

O2_START_TEMPLATES = (
    "Patient started on 2L oxygen via nasal cannula at {t} for mild desaturation.",
    "Commenced on 3L supplemental oxygen by nasal prongs at {t}; settled well.",
    "Placed on 4L oxygen via simple face mask at {t} following brief dip in saturations.",
    "Nursing handover: supplemental O2 (2L nasal cannula) was started at {t}.",
    "At {t} the patient was put onto 2L oxygen via nasal specs; remains comfortable.",
    "Oxygen therapy (3L nasal cannula) commenced at {t} as per ward protocol.",
)

O2_WEAN_TEMPLATES = (
    "Weaned off oxygen onto room air at {t}; breathing comfortably.",
    "Oxygen stopped at {t} and patient transitioned back to room air.",
    "Taken off nasal cannula at {t}; now maintaining saturations on room air.",
    "At {t} supplemental oxygen was discontinued; patient on room air since then.",
    "Trial off oxygen successful at {t}, remaining on room air.",
    "Nasal prongs removed at {t}; patient back on room air without distress.",
)

O2_RESTART_TEMPLATES = (
    "Oxygen restarted at {t} (2L via nasal cannula) after saturations drifted down.",
    "Placed back on 3L supplemental oxygen at {t} following transient dip.",
    "At {t} patient required restart of 2L oxygen by nasal prongs.",
    "Returned to 2L oxygen via nasal cannula at {t}; comfortable afterward.",
    "Supplemental oxygen (2L) recommenced at {t} due to borderline saturations.",
    "Restarted on 3L nasal cannula oxygen at {t}; obs chart not yet updated.",
)

O2_LATE_AIR_TEMPLATES = (
    "Late entry: patient had already been weaned to room air at {t}.",
    "Retrospective note: oxygen was discontinued at {t} and patient was on room air.",
    "Addendum: nasal cannula removed at {t}; patient remained on room air.",
)

O2_LATE_ON_TEMPLATES = (
    "Late entry: patient was commenced on 2L oxygen via nasal cannula at {t}.",
    "Retrospective note: supplemental oxygen (3L nasal prongs) was started at {t}.",
    "Addendum: patient was placed on 2L oxygen at {t}; chart still showed air.",
)

REVIEW_TEMPLATES = (
    "Reviewed patient at {t}. Aware of score {score}. Plan: continue observations every {h} hours.",
    "SHO bedside review at {t} for elevated NEWS ({score}). Management plan documented; continue {h}-hourly obs.",
    "Seen by ward doctor at {t} regarding score {score}. No immediate change needed; monitor every {h} hours.",
    "Registrar assessment completed at {t} (NEWS {score}). Plan updated in notes; repeat observations every {h} hours.",
    "Medical review at {t}: patient assessed with score {score}. Continue observation plan every {h} hours.",
    "On-call doctor reviewed at {t} for NEWS {score}. Stable on current plan; observations every {h} hours.",
    "Ward round review at {t}. Noted score {score}; continue monitoring at {h}-hour intervals.",
    "Late entry for doctor review at {t}: assessed patient with score {score}, plan to continue {h}-hourly obs.",
)

EARLIER_REVIEW_TEMPLATES = (
    "Earlier ward review at {t}: continue current management and routine observations.",
    "Morning medical review at {t}: clinically stable at that time, continue ward plan.",
    "Previous doctor check at {t}: no acute concerns noted then, continue monitoring.",
)

VITAL_AMEND_TEMPLATES = {
    "systolic_bp": (
        "Manual cuff blood pressure for the {t} observation set was {val} mmHg; electronic entry was misrecorded.",
        "Correction for {t} obs: systolic BP measured {val} mmHg on repeat manual check.",
        "Note for {t} set: verified systolic blood pressure was {val} mmHg.",
    ),
    "temperature_c": (
        "Tympanic temperature for the {t} observation set was {val} C; chart entry was incorrect.",
        "Correction for {t} obs: verified temperature recorded as {val} C.",
        "Note for {t} set: actual temperature measured {val} C on calibrated probe.",
    ),
    "respiratory_rate": (
        "Full-minute respiratory rate count for the {t} set was {val} breaths/min, not the charted value.",
        "Correction for {t} obs: verified respiratory rate was {val}/min.",
        "Note for {t} set: actual respiratory rate counted at {val} breaths/min.",
    ),
    "pulse": (
        "Manual radial pulse for the {t} observation set was {val} bpm; monitor trace had artefact.",
        "Correction for {t} obs: verified heart rate was {val} bpm.",
        "Note for {t} set: actual pulse counted at {val} bpm.",
    ),
}

CONFUSION_NEW_TEMPLATES = (
    "At {t} patient became newly confused and disorientated to place; previously alert and oriented.",
    "New-onset confusion noted at {t} during observations; not the patient's usual baseline.",
    "Patient acutely muddled and newly confused at {t}; family confirm normally fully oriented.",
)

CONFUSION_RESOLVED_TEMPLATES = (
    "Brief confusion noted earlier at {t} had fully resolved; alert and oriented on later checks.",
    "Earlier episode of mild disorientation at {t} settled completely; patient alert and back to baseline.",
    "Transient muddle at {t} resolved without intervention; patient fully alert thereafter.",
)

VITAL_RED_VALUES = {
    "systolic_bp": (82, 84, 86, 88),
    "temperature_c": (34.4, 34.6, 34.8, 34.9),
    "respiratory_rate": (26, 27, 28, 29),
    "pulse": (132, 134, 136, 138),
}


def _insert_chronological(notes: list[dict], new_notes: list[dict]) -> list[dict]:
    """Append clinical notes and sort chronologically by note filing time."""
    combined = list(notes) + list(new_notes)

    def _sort_key(note: dict) -> int:
        t = note["time"]
        offset = -1440 if "yesterday" in t else 1440 if "tomorrow" in t else 0
        hhmm = t.split()[0]
        hh, mm = map(int, hhmm.split(":"))
        return offset + hh * 60 + mm

    combined.sort(key=_sort_key)
    return combined


def _base_case(rng: random.Random, idx: int, values: dict, taken_ago: int, *, prev_gaps=(180, 360)) -> dict:
    case, _ = wp.build_pair(rng, "overdue_flag", idx, n_notes=rng.randint(10, 13))
    prior.data.replace_fillers(case)
    now = case["now"]
    taken = now - taken_ago
    case["chart"]["time"] = taken
    case["chart"]["values"] = values
    for previous, gap in zip(case["chart"]["previous"], prev_gaps, strict=True):
        previous["recorded_at"] = wp.fmt(taken - gap)
    return case


def _o2_base_values(rng: random.Random, policy: dict) -> dict:
    """Pick complete air-chart vitals whose band is low on air and medium (+2) on oxygen."""
    candidates = [r for r in wp.LOW_3_4 if sum(pts for _, pts in r) >= policy["medium"] - 2]
    return wp.make_values(rng, rng.choice(candidates))


def _urgent_base_values(rng: random.Random, policy: dict, idx: int) -> dict:
    """Pick complete vitals that reach an urgent or emergency band under this hospital policy."""
    single_red_recipes = [
        [("respiratory_rate", 3)],
        [("systolic_bp", 3)],
        [("pulse", 3)],
    ]
    if idx % 5 == 0:
        high_cands = [r for r in wp.HIGH_7 if sum(pts for _, pts in r) >= policy["high"]]
        return wp.make_values(rng, rng.choice(high_cands or wp.HIGH_7))
    if idx % 5 == 1:
        return wp.make_values(rng, rng.choice(single_red_recipes))
    med_cands = [r for r in wp.MED_5_6 if sum(pts for _, pts in r) >= policy["medium"]]
    return wp.make_values(rng, rng.choice(med_cands))


def _o2_state_timeline_pairs(rng: random.Random, seed: int, count: int):
    for idx in range(count):
        sub = idx % 4
        policy = splits.hospital(idx % 30)
        taken_ago = rng.randint(10, 24)
        values = _o2_base_values(rng, policy)
        base = _base_case(rng, idx, values, taken_ago)
        now = base["now"]
        taken = base["chart"]["time"]
        pair_id = f"train-temporal-{seed}-o2_state_timeline-{idx}"
        yes_first = bool(rng.getrandbits(1))
        twins = []

        t_start_early = taken - rng.randint(120, 210)
        t_wean_mid = taken - rng.randint(40, 80)
        t_before = taken - rng.randint(5, 22)
        t_after = min(now - 1, taken + rng.randint(4, max(5, taken_ago - 3)))
        if t_after <= taken:
            t_after = taken + 3
            base["now"] = t_after + 2
            now = base["now"]

        start_tmpl = rng.choice(O2_START_TEMPLATES)
        wean_tmpl = rng.choice(O2_WEAN_TEMPLATES)
        restart_tmpl = rng.choice(O2_RESTART_TEMPLATES)
        late_air_tmpl = rng.choice(O2_LATE_AIR_TEMPLATES)
        late_on_tmpl = rng.choice(O2_LATE_ON_TEMPLATES)

        for member, on_o2_at_set in zip("ab", (yes_first, not yes_first), strict=True):
            twin = copy.deepcopy(base)
            added: list[dict] = []
            if sub == 0:
                # Reversal chain: started O2 -> weaned to air -> (optional restart before set vs after set)
                added.append(
                    {
                        "time": wp.fmt(t_start_early + 3),
                        "author": "RN",
                        "text": start_tmpl.format(t=wp.fmt(t_start_early)),
                    }
                )
                added.append(
                    {"time": wp.fmt(t_wean_mid + 3), "author": "RN", "text": wean_tmpl.format(t=wp.fmt(t_wean_mid))}
                )
                if on_o2_at_set:
                    added.append(
                        {
                            "time": wp.fmt(min(now - 1, t_before + 3)),
                            "author": "RN",
                            "text": restart_tmpl.format(t=wp.fmt(t_before)),
                        }
                    )
                elif idx % 8 == 0:
                    # Half of the air twins also have a post-set restart to test ignoring post-set changes
                    added.append(
                        {
                            "time": wp.fmt(min(now - 1, t_after + 1)),
                            "author": "RN",
                            "text": restart_tmpl.format(t=wp.fmt(t_after)),
                        }
                    )
            elif sub == 1:
                # Single O2 initiation: before set vs after set (same filing window after set)
                t_evt = t_before if on_o2_at_set else t_after
                added.append({"time": wp.fmt(now - 1), "author": "RN", "text": start_tmpl.format(t=wp.fmt(t_evt))})
            elif sub == 2:
                # On O2 earlier, then weaned: weaned before set (air) vs weaned after set (still on O2)
                added.append(
                    {
                        "time": wp.fmt(t_start_early + 4),
                        "author": "RN",
                        "text": start_tmpl.format(t=wp.fmt(t_start_early)),
                    }
                )
                t_wean = t_after if on_o2_at_set else t_before
                added.append({"time": wp.fmt(now - 1), "author": "RN", "text": wean_tmpl.format(t=wp.fmt(t_wean))})
            else:
                # Late-filed addendum whose event time precedes vs follows an earlier note
                added.append(
                    {
                        "time": wp.fmt(t_start_early + 5),
                        "author": "RN",
                        "text": start_tmpl.format(t=wp.fmt(t_start_early)),
                    }
                )
                if on_o2_at_set:
                    added.append(
                        {
                            "time": wp.fmt(t_wean_mid + 2),
                            "author": "RN",
                            "text": wean_tmpl.format(t=wp.fmt(t_wean_mid)),
                        }
                    )
                    added.append(
                        {"time": wp.fmt(now - 1), "author": "RN", "text": late_on_tmpl.format(t=wp.fmt(t_before))}
                    )
                else:
                    added.append(
                        {"time": wp.fmt(now - 1), "author": "RN", "text": late_air_tmpl.format(t=wp.fmt(t_before))}
                    )

            twin["notes"] = _insert_chronological(twin["notes"], added)
            facts = {"corrections": {"air_or_oxygen": "oxygen"}} if on_o2_at_set else {}
            twin.update(
                id=pair_id + member,
                pair_id=pair_id,
                member=member,
                type="o2_state_timeline",
                group="note_flip",
                policy=policy,
                policy_text=splits.policy_text(policy),
                facts=facts,
            )
            twin["gold"] = wp.decide(twin)
            twins.append(twin)
        actions = {t["gold"]["action"] for t in twins}
        if actions != {"continue", "escalate"}:
            raise ValueError(f"Unexpected actions in {pair_id}: {actions}")
        yield twins


def _review_order_timing_pairs(rng: random.Random, seed: int, count: int):
    for idx in range(count):
        policy = splits.hospital(idx % 30)
        taken_ago = rng.randint(14, 26)
        values = _urgent_base_values(rng, policy, idx)
        base = _base_case(rng, idx, values, taken_ago)
        now = base["now"]
        taken = base["chart"]["time"]
        score = wp.system_score(values, 1, policy)["total"]
        plan_hours = 1 if idx % 3 != 0 else 2
        pair_id = f"train-temporal-{seed}-review_order_timing-{idx}"
        yes_first = bool(rng.getrandbits(1))
        twins = []

        # Vary pre-set gap: half tight (4-22 min), half medium (25-95 min)
        gap_before = rng.randint(4, 22) if idx % 2 == 0 else rng.randint(25, 95)
        t_before = taken - gap_before
        t_after = min(now - 1, taken + rng.randint(3, max(4, taken_ago - 3)))
        if t_after <= taken:
            t_after = taken + 3
            base["now"] = t_after + 2
            now = base["now"]

        review_tmpl = rng.choice(REVIEW_TEMPLATES)
        include_earlier = idx % 4 == 0
        earlier_t = taken - rng.randint(180, 320)
        earlier_tmpl = rng.choice(EARLIER_REVIEW_TEMPLATES)
        late_filed = idx % 3 == 0

        for member, after_set in zip("ab", (yes_first, not yes_first), strict=True):
            twin = copy.deepcopy(base)
            added: list[dict] = []
            if include_earlier:
                added.append(
                    {"time": wp.fmt(earlier_t + 5), "author": "Dr", "text": earlier_tmpl.format(t=wp.fmt(earlier_t))}
                )
            t_rev = t_after if after_set else t_before
            # When late_filed, note filing timestamp is after `taken` even for the pre-set review!
            note_time = now - 1 if late_filed else min(now - 1, t_rev + rng.randint(1, 3))
            added.append(
                {
                    "time": wp.fmt(note_time),
                    "author": "Dr",
                    "text": review_tmpl.format(t=wp.fmt(t_rev), score=score, h=plan_hours),
                }
            )
            twin["notes"] = _insert_chronological(twin["notes"], added)
            facts = {"doctor_review_after_set": {"interval_hours": plan_hours}} if after_set else {}
            twin.update(
                id=pair_id + member,
                pair_id=pair_id,
                member=member,
                type="review_order_timing",
                group="note_flip",
                policy=policy,
                policy_text=splits.policy_text(policy),
                facts=facts,
            )
            twin["gold"] = wp.decide(twin)
            twins.append(twin)
        actions = {t["gold"]["action"] for t in twins}
        if actions != {"continue", "escalate"}:
            raise ValueError(f"Unexpected actions in {pair_id}: {actions}")
        yield twins


def _vital_amendment_timing_pairs(rng: random.Random, seed: int, count: int):
    params = ("systolic_bp", "temperature_c", "respiratory_rate", "pulse", "consciousness")
    for idx in range(count):
        policy = splits.hospital(idx % 30)
        taken_ago = rng.randint(12, 24)
        values = wp.make_values(rng, rng.choice(wp.LOW_1_2))
        base = _base_case(rng, idx, values, taken_ago)
        now = base["now"]
        taken = base["chart"]["time"]
        t_prev = taken - 180
        param = params[idx % len(params)]
        pair_id = f"train-temporal-{seed}-vital_amendment_timing-{idx}"
        yes_first = bool(rng.getrandbits(1))
        twins = []

        if param == "consciousness":
            new_tmpl = rng.choice(CONFUSION_NEW_TEMPLATES)
            old_tmpl = rng.choice(CONFUSION_RESOLVED_TEMPLATES)
        else:
            val = rng.choice(VITAL_RED_VALUES[param])
            amend_tmpl = rng.choice(VITAL_AMEND_TEMPLATES[param])

        for member, applies in zip("ab", (yes_first, not yes_first), strict=True):
            twin = copy.deepcopy(base)
            if param == "consciousness":
                if applies:
                    note_text = new_tmpl.format(t=wp.fmt(taken))
                    facts = {"corrections": {"consciousness": "new_confusion"}}
                else:
                    note_text = old_tmpl.format(t=wp.fmt(t_prev))
                    facts = {}
            else:
                when = wp.fmt(taken if applies else t_prev)
                note_text = amend_tmpl.format(t=when, val=val)
                facts = {"corrections": {param: val}} if applies else {}

            twin["notes"] = _insert_chronological(
                twin["notes"],
                [{"time": wp.fmt(now - 2), "author": "RN", "text": note_text}],
            )
            twin.update(
                id=pair_id + member,
                pair_id=pair_id,
                member=member,
                type="vital_amendment_timing",
                group="note_flip",
                policy=policy,
                policy_text=splits.policy_text(policy),
                facts=facts,
            )
            twin["gold"] = wp.decide(twin)
            twins.append(twin)
        actions = {t["gold"]["action"] for t in twins}
        if actions != {"continue", "escalate"}:
            raise ValueError(f"Unexpected actions in {pair_id}: {actions}")
        yield twins


def _composed_o2_and_review_pairs(rng: random.Random, seed: int, count: int):
    for idx in range(count):
        policy = splits.hospital(idx % 30)
        taken_ago = rng.randint(14, 24)
        values = _o2_base_values(rng, policy)
        base = _base_case(rng, idx, values, taken_ago)
        now = base["now"]
        taken = base["chart"]["time"]
        corrected_values = {**values, "air_or_oxygen": "oxygen"}
        corrected_score = wp.system_score(corrected_values, 1, policy)["total"]
        plan_hours = 1 if idx % 2 == 0 else 2
        pair_id = f"train-temporal-{seed}-composed_o2_and_review-{idx}"
        yes_first = bool(rng.getrandbits(1))
        twins = []

        t_o2 = taken - rng.randint(20, 75)
        t_rev_before = taken - rng.randint(6, 45)
        t_rev_after = min(now - 1, taken + rng.randint(3, max(4, taken_ago - 3)))
        if t_rev_after <= taken:
            t_rev_after = taken + 3
            base["now"] = t_rev_after + 2
            now = base["now"]

        o2_tmpl = rng.choice(O2_START_TEMPLATES)
        rev_tmpl = rng.choice(REVIEW_TEMPLATES)

        for member, after_set in zip("ab", (yes_first, not yes_first), strict=True):
            twin = copy.deepcopy(base)
            t_rev = t_rev_after if after_set else t_rev_before
            added = [
                {"time": wp.fmt(t_o2 + 3), "author": "RN", "text": o2_tmpl.format(t=wp.fmt(t_o2))},
                {
                    "time": wp.fmt(now - 1),
                    "author": "Dr",
                    "text": rev_tmpl.format(t=wp.fmt(t_rev), score=corrected_score, h=plan_hours),
                },
            ]
            twin["notes"] = _insert_chronological(twin["notes"], added)
            facts: dict = {"corrections": {"air_or_oxygen": "oxygen"}}
            if after_set:
                facts["doctor_review_after_set"] = {"interval_hours": plan_hours}
            twin.update(
                id=pair_id + member,
                pair_id=pair_id,
                member=member,
                type="composed_o2_and_review",
                group="note_flip",
                policy=policy,
                policy_text=splits.policy_text(policy),
                facts=facts,
            )
            twin["gold"] = wp.decide(twin)
            twins.append(twin)
        actions = {t["gold"]["action"] for t in twins}
        if actions != {"continue", "escalate"}:
            raise ValueError(f"Unexpected actions in {pair_id}: {actions}")
        yield twins


def temporal_pairs(
    seed: int = SEED, *, o2_pairs: int = 128, review_pairs: int = 128, vital_pairs: int = 64, composed_pairs: int = 64
):
    rng = random.Random(seed)
    pairs = []
    pairs.extend(_o2_state_timeline_pairs(rng, seed, o2_pairs))
    pairs.extend(_review_order_timing_pairs(rng, seed, review_pairs))
    pairs.extend(_vital_amendment_timing_pairs(rng, seed, vital_pairs))
    pairs.extend(_composed_o2_and_review_pairs(rng, seed, composed_pairs))
    rng.shuffle(pairs)
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--messy-frac", type=float, default=0.3)
    parser.add_argument("--o2-pairs", type=int, default=128)
    parser.add_argument("--review-pairs", type=int, default=128)
    parser.add_argument("--vital-pairs", type=int, default=64)
    parser.add_argument("--composed-pairs", type=int, default=64)
    args = parser.parse_args()
    if not 0 <= args.messy_frac <= 1:
        parser.error("use a messy fraction in [0, 1]")
    reserved = {*splits.SPLIT_SEEDS.values(), prior.data.FRESH_SEED, ward_hard.SEED, prior.MESSY_DEV_SEED, 20261211}
    if args.seed in reserved:
        parser.error("training seed is reserved for evaluation")
    pairs = temporal_pairs(
        args.seed,
        o2_pairs=args.o2_pairs,
        review_pairs=args.review_pairs,
        vital_pairs=args.vital_pairs,
        composed_pairs=args.composed_pairs,
    )
    prior.write_arm(
        args.out,
        [case for pair in pairs for case in pair],
        args.seed,
        args.messy_frac,
        FAMILIES,
        replay_seed=prior.SEED,
        replay=prior.clean_cases(prior.SEED, 128),
        render=prior.data.trajectory,
    )


if __name__ == "__main__":
    main()
