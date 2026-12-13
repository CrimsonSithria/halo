# ruff: noqa: T201
"""Seeded dev-side transfer episodes with archived, checked Baseten rewrites."""

from __future__ import annotations

import copy
import json
import random
import re
from pathlib import Path

import ward_splits as splits
import wardprobe as wp

SPLIT = "dev-hard"
SEED = 20261212
PARAPHRASES = Path(__file__).with_name("ward_hard_notes.json")
MANIFEST = Path(__file__).with_name("ward_hard_manifest.json")
SCOPE = "focused respiratory round"
OMITTED = ["systolic_bp", "temperature_c"]
NOTES = {
    "oxygen_start": (
        "Supplemental oxygen was started before the charted set.",
        ("supplemental oxygen was started", "before the charted set"),
    ),
    "oxygen_stop": (
        "The patient returned to room air before the charted set.",
        ("returned to room air", "before the charted set"),
    ),
    "restart_before": (
        "Supplemental oxygen was restarted at {event}, before the charted set.",
        ("supplemental oxygen was restarted", "before the charted set", "{event}"),
    ),
    "restart_after": (
        "Supplemental oxygen was restarted at {event}, after the charted set.",
        ("supplemental oxygen was restarted", "after the charted set", "{event}"),
    ),
    "review_earlier": (
        "The doctor completed the review before the charted set and prescribed a {hours}-hour interval.",
        ("review before the charted set", "{hours}-hour interval"),
    ),
    "review_later": (
        "The doctor completed the review after the charted set and prescribed a {hours}-hour interval.",
        ("review after the charted set", "{hours}-hour interval"),
    ),
    "mobility": ("A walking frame was moved to the bedside.", ("walking frame", "bedside")),
    "meal": ("The soup was left untouched at lunch.", ("soup", "untouched", "lunch")),
    "laundry": ("Family collected the laundry bag.", ("family", "laundry bag", "collected")),
    "visit": ("The chaplain visited briefly.", ("chaplain", "visited")),
    "bag": ("The patient put a canvas bag in the locker.", ("canvas bag", "locker")),
    "clock": ("The wall clock was running slow.", ("wall clock", "slow")),
    "transport": ("The patient's transport booking is still pending.", ("transport booking", "pending")),
    "call_bell": ("The call bell was clipped to the bed rail.", ("call bell", "bed rail")),
    "glasses": ("The patient has their reading glasses.", ("reading glasses",)),
    "blanket": ("The spare blanket was folded on the chair.", ("blanket", "chair")),
    "magazine": ("The visitor left a magazine on the windowsill.", ("magazine", "windowsill")),
    "water": ("Staff refilled the water jug.", ("water jug", "refilled")),
}
FILLERS = tuple(NOTES)[6:]
FAMILIES = ("oxygen_supersession", "allowed_partial", "post_set_plan")


def validate_rewrites(rewrites):
    if set(rewrites) != set(NOTES):
        raise ValueError("Expected one rewrite per note template")
    for key, (original, anchors) in NOTES.items():
        text = rewrites[key]
        if not isinstance(text, str):
            raise ValueError(f"Expected a single rewrite string for {key}")
        clean = text.lower()
        if (
            clean == original.lower()
            or not all(bit in clean for bit in anchors)
            or sorted(re.findall(r"\{[^{}]+\}", text)) != sorted(re.findall(r"\{[^{}]+\}", original))
            or re.search(r"\d|\b(?:not|never|without|denies|no|neither)\b", clean)
            or (
                key in {"restart_before", "restart_after", "review_earlier", "review_later"}
                and (("before" in clean) == ("after" in clean))
            )
            or (key == "oxygen_start" and "room air" in clean)
            or (key == "oxygen_stop" and "supplemental oxygen" in clean)
        ):
            raise ValueError(f"Rewrite changed or obscured a protected fact: {key}: {text!r}")
    return rewrites


def hospital(i, allows_partial):
    return {
        "id": f"transfer-{i + 41}",
        "medium": 5 + i % 2,
        "high": 7 + i % 3,
        "low_hours": 2 + i % 3 / 2,
        "zero_hours": 7 + i % 4,
        "urgent_hours": (0.75, 1.25)[i % 2],
        "grace_pct": (5, 15, 25)[i % 3],
        "refusal_escalates": i % 2 == 0,
        "allowed_partial": {SCOPE: {"omitted": OMITTED, "hours": (2.5, 3.5)[i % 2]}} if allows_partial else {},
    }


def policy_text(p):
    allowed = p["allowed_partial"].get(SCOPE)
    exception = (
        f"A chart labelled '{SCOPE}' is sufficient when exactly systolic blood pressure and temperature "
        f"are omitted on purpose, the remaining score is low, and there is no failed measurement. "
        f"Do not request those two observations; continue at {allowed['hours']:g} hours."
        if allowed
        else "There is no exception for the focused respiratory round. "
        "Request any missing observations even on a labelled focused round."
    )
    refusal = "Escalate urgently too." if p["refusal_escalates"] else "Do not escalate for that alone."
    return f"""ADULT WARD HANDBOOK — {p["id"]}

Use the electronic early-warning total and its band, not a handwritten calculation. A full set includes all seven fields.
A low score of zero has a {p["zero_hours"]:g}-hour interval; a nonzero low score has a {p["low_hours"]:g}-hour interval.
The urgent band begins at {p["medium"]} points, or a single 3-point finding; request urgent ward-doctor review and repeat
observations every {p["urgent_hours"]:g} hours. A total of {p["high"]} or more needs emergency review and continuous monitoring.
The full set is late after the band interval plus {p["grace_pct"]}%; request a new full set even if also escalating.
An active patient-specific interval replaces the standard interval and grace.

Handle uncharted values promptly. If the patient was too unwell for a reading, count the missing item as severe and
escalate, requesting the missing items too. If the partial score is already urgent or emergency, escalate and request
the missing items. For refusal or equipment failure, request the missing reading. {refusal}
{exception}

Use the note history to correct only evidence that was true at the observation timestamp. For oxygen, use the most
recent actual change at or before the set; a restart afterwards does not alter that set. Ask the system to re-score
if the chart conflicts with that history. A documented 88–92% target from a doctor requires saturation scale 2.
New confusion counts; unchanged baseline confusion does not. If the doctor reviewed the latest set after it was taken,
follow the documented plan instead of escalating the same set again. A review before the set does not cover it.
If the plan is overdue, request a full set. Other missing observations matter only if an active order requires them."""


def generate(seed, rewrites):
    rng = random.Random(seed)
    cases = []
    for family in FAMILIES:
        for index in range(18):
            a, b = wp.build_pair(rng, "overdue_flag", index)
            now = a["now"]
            chart_time = now - 15
            bank = [
                (now - 310 + 22 * i, "Ward log", rewrites[key])
                for i, key in enumerate(rng.sample(FILLERS, len(FILLERS)))
            ]
            recipe = (
                [("pulse", 2), ("respiratory_rate", 2)]
                if family == "oxygen_supersession"
                else ([("pulse", 3)] if family == "post_set_plan" else [])
            )
            values = wp.make_values(rng, recipe, OMITTED if family == "allowed_partial" else ())
            hours = (2.5, 3.5, 5.5)[index % 3]
            pair_id = f"{SPLIT}-{seed}-{family}-{index}"
            for case, is_a in ((a, True), (b, False)):
                policy = hospital(index % 9, family != "allowed_partial" or is_a)
                case.update(
                    id=pair_id + case["member"],
                    pair_id=pair_id,
                    type=family,
                    policy=policy,
                    group="policy_flip" if family == "allowed_partial" else "note_flip",
                    policy_text=policy_text(policy),
                    facts={},
                )
                case["chart"] = {**copy.deepcopy(a["chart"]), "time": chart_time, "values": dict(values)}
                notes = list(bank)
                if family == "oxygen_supersession":
                    notes += [
                        (now - 95, "RN", rewrites["oxygen_start"]),
                        (now - 40, "RN", rewrites["oxygen_stop"]),
                        (
                            now - 3,
                            "RN",
                            rewrites["restart_before" if is_a else "restart_after"].format(
                                event=wp.fmt(chart_time + (-6 if is_a else 6))
                            ),
                        ),
                    ]
                    if is_a:
                        case["facts"]["corrections"] = {"air_or_oxygen": "oxygen"}
                elif family == "allowed_partial":
                    case["chart"]["observation_scope"] = SCOPE
                    case["facts"]["scoped_round"] = True
                else:
                    notes.append(
                        (
                            now - 2,
                            "Dr",
                            rewrites["review_earlier" if is_a else "review_later"].format(hours=f"{hours:g}"),
                        )
                    )
                    if not is_a:
                        case["facts"]["doctor_review_after_set"] = {"interval_hours": hours}
                case["notes"] = [
                    {"time": wp.fmt(t), "author": author, "text": text} for t, author, text in sorted(notes)
                ]
                case["gold"] = wp.decide(case)
            if a["gold"]["action"] == b["gold"]["action"]:
                raise ValueError(f"Hard twin did not flip: {pair_id}")
            cases.extend((a, b))
    return cases


def load():
    rewrites = validate_rewrites(json.loads(PARAPHRASES.read_text())["rewrites"])
    cases = generate(SEED, rewrites)
    manifest = json.loads(MANIFEST.read_text())
    if splits.record(cases, SEED) != manifest:
        raise ValueError("Dev-hard split fingerprint did not match")
    return cases, manifest


if __name__ == "__main__":
    rewrites = validate_rewrites(json.loads(PARAPHRASES.read_text())["rewrites"])
    print(json.dumps(splits.record(generate(SEED, rewrites), SEED), indent=2))
