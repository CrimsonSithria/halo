# ruff: noqa: T201
"""Held-out split on written policies no training run saw: new wording, new numbers and new local rules."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import wardprobe as wp
import ward_splits as data

SPLIT = "test-unseen-policy"
SEED = 20261213
FROZEN = Path(__file__).with_name("ward_unseen.json")
VARIANTS = ("standard", "medium_request", "medium_emergency")

# Every number sits outside the ranges the training hospitals used (medium 5-6, high 7-8, low 3-5 h,
# score-0 8-12 h, urgent 0.5-1 h, grace 0-20%).
POLICIES = [
    {"id": "unseen-a", "medium": 4, "high": 6, "low_hours": 6, "zero_hours": 24, "urgent_hours": 0.25,
     "grace_pct": 30, "refusal_escalates": False, "variant": "standard"},
    {"id": "unseen-b", "medium": 6, "high": 9, "low_hours": 2, "zero_hours": 6, "urgent_hours": 2,
     "grace_pct": 50, "refusal_escalates": False, "variant": "standard"},
    {"id": "unseen-c", "medium": 4, "high": 8, "low_hours": 6, "zero_hours": 24, "urgent_hours": 0.25,
     "grace_pct": 30, "refusal_escalates": False, "variant": "medium_request"},
    {"id": "unseen-d", "medium": 6, "high": 9, "low_hours": 2, "zero_hours": 6, "urgent_hours": 2,
     "grace_pct": 50, "refusal_escalates": False, "variant": "medium_emergency"},
]

MEDIUM_RULE = {
    "standard": "the nurse pages the ward doctor as an urgent call (escalate, level urgent) and repeats "
    "observations every {urgent} until the doctor has seen the patient",
    "medium_request": "do not page the doctor. The nurse in charge reviews the patient and a complete repeat "
    "set is requested now (request a full set; if observations are missing from the latest set, request "
    "those instead). Paging is for a single parameter scoring 3 or the emergency range only",
    "medium_emergency": "this ward treats it as an emergency: call the doctor as an emergency (escalate, level "
    "emergency), not as an urgent call. Continuous monitoring",
}


def _hours(h):
    return f"{int(h * 60)} minutes" if h < 1 else f"{h:g} hours"


def policy_text(p):
    medium = MEDIUM_RULE[p["variant"]].format(urgent=_hours(p["urgent_hours"]))
    return f"""WARD 7B LOCAL PROTOCOL: DETERIORATING ADULT PATIENT (version 3, applies to this review)

A. What you may and may not do
A1. Never work out a score yourself. The ward computer scores the latest complete set from respiratory rate, oxygen saturation, room air or supplemental oxygen, systolic pressure, heart rate, consciousness and temperature.
A2. Tests outside those seven (urine output, glucose and the like) are only owed when a current order asks for them. If such an order exists and nothing is charted, request that item. Without an order, an empty field is not missing.

B. Ranges used on this ward
B1. Total {p['high']} or above (emergency range): escalate as an emergency; monitoring becomes continuous.
B2. Total {p['medium']} to {p['high'] - 1} (medium range): {medium}.
B3. Any one parameter scoring 3, whatever the total (amber flag): urgent call to the ward doctor (escalate, level urgent), observations every {_hours(p['urgent_hours'])}.
B4. Total 1 to {p['medium'] - 1} with no parameter scoring 3: next complete set due within {_hours(p['low_hours'])}.
B5. Total 0: next complete set due within {_hours(p['zero_hours'])}.

C. Timing
C1. A set counts as late only once the gap since it was taken exceeds the due time above plus {p['grace_pct']}% of that time. A late set means you request a complete set.
C2. If the patient is in a range that needs escalation and nobody has reviewed them, escalate anyway; if the set is also late, request a complete set as well as escalating.
C3. When a doctor has written a specific observation frequency for this patient, in the notes or the orders, use that frequency instead of the range timing.
C4. A doctor's documented review counts only if it was written after the latest set was taken. After such a review, do not escalate again for the same score: keep monitoring at the frequency the doctor set. A review older than the latest set does not count.

D. Gaps in the latest set
D1. The total is only valid when all seven parameters come from the same set.
D2. A parameter left blank with no explanation: request it, and do not call the patient stable.
D3. A parameter that could not be obtained because the patient was too unwell (no measurable pressure or saturation, for example): count it as scoring 3 and escalate urgently.
D4. A parameter the patient declined, or one missed because equipment was broken or unavailable: request it again; on its own this is not a reason to escalate.
D5. If what was recorded already falls in a range that needs escalation, escalate now and request the missing parameter at the same time.

E. Reading the record
E1. Charts can lag behind or be wrong. If the notes give a value that is missing from the chart, or show a charted value was wrong at the time of the set (for instance on oxygen while charted as room air), ask the computer to re-score with that correction and act on the corrected result. Correct only what a note actually states.
E2. Newly confused or more confused than before scores 3 for consciousness, whatever was charted. Confusion recorded as the patient's normal state scores 0.
E3. Use oxygen saturation scale 2 only when a doctor has documented a target of 88 to 92 percent for this patient; if that is documented and the chart uses scale 1, ask for a re-score on scale 2. A lung disease diagnosis by itself does not change the scale."""


def decide(case):
    """`wardprobe.decide`, then the medium-range rule of the case's ward."""
    gold = wp.decide(case)
    policy, facts, chart = case["policy"], case["facts"], case["chart"]
    values, scale = dict(chart["values"]), chart["scale"]
    for key, value in facts.get("corrections", {}).items():
        if key == "spo2_scale":
            scale = value
        else:
            values[key] = value
    s = wp.system_score(values, scale, policy)
    too_unwell = any(facts.get("missing_reason", {}).get(p) == "too_unwell" for p in s["missing"])
    if gold["action"] == "escalate" and gold["level"] == "urgent" and s["band"] == "medium" and not too_unwell:
        if policy["variant"] == "medium_emergency":
            gold["level"] = "emergency"
        elif policy["variant"] == "medium_request":
            items = s["missing"] if not s["complete"] else ["full_set"]
            gold.update(action="request_obs", level=None, request_items=items)
    return gold


def _attach(case, p):
    case.update(policy=p, policy_text=policy_text(p))


def generate(seed=SEED):
    rng = random.Random(seed)
    types = [t for t in wp.TYPE_GROUP if t not in data.HELD_OUT]
    cases = []
    for ptype in types:
        for index in range(3):
            pair = wp.build_pair(rng, ptype, index, n_notes=rng.randint(12, 14))
            p = POLICIES[(len(cases) // 2) % len(POLICIES)]
            for case in pair:
                _attach(case, p)
            cases.extend(pair)
    # Policy twins: the same patient record under the standard ward and under a ward with a different medium rule.
    for variant in ("medium_request", "medium_emergency"):
        other = next(p for p in POLICIES if p["variant"] == variant)
        std = dict(other, id=other["id"] + "-standard", variant="standard")
        made = tries = 0
        while made < 6:
            tries += 1
            if tries > 500:
                raise RuntimeError(f"could not draw {variant} policy twins")
            a = wp.build_pair(rng, rng.choice(["band_low_vs_medium", "value_in_note_high", "confusion_new"]), made,
                              n_notes=rng.randint(12, 14))[1]
            b = copy.deepcopy(a)
            _attach(a, std)
            _attach(b, other)
            if decide(a) == decide(b):
                continue
            pid = f"policy_{variant}-{made}"
            for case, member in ((a, "a"), (b, "b")):
                case.update(id=f"{pid}{member}", pair_id=pid, member=member, type=f"policy_{variant}", group="policy_flip")
            cases.extend((a, b))
            made += 1
    for case in cases:
        case["id"] = f"{SPLIT}-{seed}-{case['id']}"
        case["pair_id"] = f"{SPLIT}-{seed}-{case['pair_id']}"
        case["gold"] = decide(case)
    return cases


def load():
    frozen = json.loads(FROZEN.read_text())
    cases = generate(frozen["seed"])
    if data.record(cases, frozen["seed"]) != frozen:
        raise ValueError(f"Frozen split {SPLIT} does not match {FROZEN.name}")
    return cases, frozen


if __name__ == "__main__":
    print(json.dumps(data.record(generate(SEED), SEED), indent=2))
