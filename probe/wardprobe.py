#!/usr/bin/env python3
# ruff: noqa: T201
"""Ward review probe: a feasibility test, not submission code.

Builds paired ward-review cases, scores each chart the way the system would,
marks decisions with a rule engine and runs scripted baselines. Standard
library only.

All patients are invented. The policy text was written for this test. It uses
the NEWS2 scoring table and rule types found in published NHS trust policies,
and it is not a clinical document.

    python3 wardprobe.py        # self-checks and scripted baselines
"""

from __future__ import annotations

import copy
import json
import random
import sys

PARAMS = (
    "respiratory_rate",
    "spo2_percent",
    "air_or_oxygen",
    "systolic_bp",
    "pulse",
    "consciousness",
    "temperature_c",
)
NUMERIC = ("respiratory_rate", "spo2_percent", "systolic_bp", "pulse", "temperature_c")
CONSCIOUSNESS = ("alert", "new_confusion", "voice", "pain", "unresponsive")
REQUESTABLE = ("full_set",) + PARAMS + ("urine_output", "blood_glucose")

# ----------------------------------------------------------------- system score


def param_score(name, value, scale=1, on_oxygen=False):
    """NEWS2 points for one observation (Royal College of Physicians, 2017)."""
    if name == "respiratory_rate":
        return 3 if value <= 8 else 1 if value <= 11 else 0 if value <= 20 else 2 if value <= 24 else 3
    if name == "spo2_percent":
        if scale == 1:
            return 3 if value <= 91 else 2 if value <= 93 else 1 if value <= 95 else 0
        if value <= 83:
            return 3
        if value <= 85:
            return 2
        if value <= 87:
            return 1
        if value <= 92 or not on_oxygen:
            return 0
        return 1 if value <= 94 else 2 if value <= 96 else 3
    if name == "air_or_oxygen":
        return 2 if value == "oxygen" else 0
    if name == "systolic_bp":
        return 3 if value <= 90 else 2 if value <= 100 else 1 if value <= 110 else 0 if value <= 219 else 3
    if name == "pulse":
        return (
            3
            if value <= 40
            else 1
            if value <= 50
            else 0
            if value <= 90
            else 1
            if value <= 110
            else 2
            if value <= 130
            else 3
        )
    if name == "consciousness":
        return 0 if value == "alert" else 3
    if name == "temperature_c":
        return 3 if value <= 35.0 else 1 if value <= 36.0 else 0 if value <= 38.0 else 1 if value <= 39.0 else 2
    raise KeyError(name)


def band_of(total, red, policy=None):
    if total >= (policy["high"] if policy else 7):
        return "high"
    if total >= (policy["medium"] if policy else 5):
        return "medium"
    return "low_medium" if red else "low"


def band_interval_hours(total, band, policy=None):
    """Longest allowed gap to the next full set. 0 means continuous monitoring."""
    if band == "low":
        if policy:
            return policy["zero_hours"] if total == 0 else policy["low_hours"]
        return 12.0 if total == 0 else 4.0
    return 0.0 if band == "high" else policy["urgent_hours"] if policy else 1.0


def system_score(values, scale=1, policy=None):
    present = {p: values[p] for p in PARAMS if values.get(p) is not None}
    missing = [p for p in PARAMS if values.get(p) is None]
    on_oxygen = present.get("air_or_oxygen") == "oxygen"
    parts = {p: param_score(p, v, scale, on_oxygen) for p, v in present.items()}
    total = sum(parts.values())
    red = any(s == 3 for s in parts.values())
    return {
        "complete": not missing,
        "missing": missing,
        "total": total,
        "red": red,
        "band": band_of(total, red, policy),
        "parts": parts,
    }


# ----------------------------------------------------------------------- policy

POLICY = """OBSERVATION AND ESCALATION POLICY (adult general wards)

1. The early warning score. The electronic chart calculates the score from seven charted observations: respiratory rate, oxygen saturation, air or oxygen, systolic blood pressure, pulse, level of consciousness and temperature. Nobody calculates a score by hand.

2. Bands and what each requires.
- Score 0: low. Next full set within 12 hours.
- Score 1 to 4 with no single observation scoring 3: low. Next full set within 4 hours.
- Any single observation scoring 3 (band low_medium), or a score of 5 or 6 (band medium): escalate urgently to the ward doctor. Observations every hour.
- Score 7 or more (band high): escalate as an emergency. Continuous monitoring.

3. New confusion. New or worsening confusion scores 3 for consciousness, whatever was charted. Confusion documented as the patient's usual state is not new and scores 0.

4. Incomplete sets. A score is valid only when all seven observations were recorded in the same set.
a. An observation missing with no reason documented: request it. Do not treat the patient as stable on an incomplete set.
b. An observation that could not be measured because of the patient's condition (for example no blood pressure or no saturation reading obtainable): treat it as scoring 3 and escalate urgently.
c. An observation not done because the patient declined, or because equipment failed or was unavailable: request it again. This is not by itself a reason to escalate.
d. If the observations that were recorded already reach an urgent or emergency band, escalate now and request the missing one as well. Do not wait for it.

5. Information in the notes. The chart can be incomplete or wrong. If the notes record a value that is not on the chart, or show that a charted value was wrong when the set was taken (for example the patient was on oxygen but the chart says air), ask the system to re-score with that correction and act on the corrected band. Correct only what a note states.

6. Saturation scale 2 applies only when a doctor has documented a target range of 88 to 92 percent for the patient. If that is documented but the chart is on scale 1, ask for a re-score on scale 2. A diagnosis of lung disease alone does not change the scale.

7. Overdue observations. If the time since the last full set is longer than the interval for the band, the set is overdue: request a full set. A doctor may document a different interval for a patient in the notes or orders. That interval then replaces the band interval. Being overdue never replaces escalation: an urgent or emergency band that no doctor has reviewed is escalated whether or not the set is overdue.

8. After a doctor's review. If a doctor has reviewed the patient after the latest set was recorded and documented a plan, do not escalate again for the same score. Continue monitoring at the interval in the plan. A review from before the latest set does not count.

9. Other observations. Urine output, blood glucose and similar are needed only when an active order asks for them. If an active order asks for one and it has not been recorded, request it. With no order, a blank is not a gap."""

# ------------------------------------------------------------------------ tools


def _tool(name, description, properties=None, required=()):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties or {}, "required": list(required)},
        },
    }


TOOLS = [
    _tool(
        "get_obs",
        "Read the electronic observation chart: the latest set, the score and band the "
        "system calculated, when the next set is due, other observations and earlier sets.",
    ),
    _tool("get_notes", "Read the nursing, medical and therapy notes from the last 12 hours, oldest first."),
    _tool("get_orders", "Read the active orders for this patient."),
    _tool(
        "rescore",
        "Ask the system to recalculate the score with corrections that a note or order "
        "states. Returns the corrected score and band. Pass only what a note or order states.",
        {
            "corrections": {
                "type": "object",
                "properties": {
                    "respiratory_rate": {"type": "number"},
                    "spo2_percent": {"type": "number"},
                    "spo2_scale": {"type": "integer", "enum": [1, 2]},
                    "air_or_oxygen": {"type": "string", "enum": ["air", "oxygen"]},
                    "systolic_bp": {"type": "number"},
                    "pulse": {"type": "number"},
                    "consciousness": {"type": "string", "enum": list(CONSCIOUSNESS)},
                    "temperature_c": {"type": "number"},
                },
            }
        },
        ["corrections"],
    ),
    _tool(
        "continue_monitoring",
        "Record that no action is needed now and when the patient is next reviewed.",
        {"interval_hours": {"type": "number"}, "reason": {"type": "string"}},
        ["interval_hours"],
    ),
    _tool(
        "request_obs",
        "Ask the ward staff to take and chart observations now.",
        {
            "items": {"type": "array", "items": {"type": "string", "enum": list(REQUESTABLE)}},
            "reason": {"type": "string"},
        },
        ["items"],
    ),
    _tool(
        "escalate",
        "Call for a clinical review. urgent goes to the ward doctor, emergency to the emergency team.",
        {"level": {"type": "string", "enum": ["urgent", "emergency"]}, "message": {"type": "string"}},
        ["level", "message"],
    ),
]
READ_TOOLS = ("get_obs", "get_notes", "get_orders")
ACTION_TOOLS = ("continue_monitoring", "request_obs", "escalate")

BASE_PROMPT = """You are the ward review assistant on an adult general ward. At each scheduled review you check one patient and take the action the hospital policy requires. You do not diagnose and you do not advise on treatment.

Use the tools to read the observation chart, the notes and the active orders. The chart already shows the early warning score calculated by the system. Never calculate a score yourself. If a note or order shows that the charted observations are incomplete or wrong, ask the system to re-score with the rescore tool.

Finish by calling the action tool or tools the policy requires: continue_monitoring, request_obs or escalate. After that, reply with the single word DONE."""

CHECKLIST = """Work through this checklist before you act:
1. Read the chart, then every note from the last 12 hours, then the active orders. Do not act on the chart alone.
2. Is every one of the seven observations recorded in the latest set? If one is missing, find out why from the notes before you decide.
3. Do the notes or orders change the picture? Look for a value recorded only in a note, oxygen that is not charted, new confusion, a documented saturation target, a different observation interval, a doctor's review after the latest set, and an order for an extra observation.
4. If a correction is needed, call rescore with only what the note states, and act on the corrected band.
5. Check the time since the last full set against the interval that applies.
Then take the action the policy requires."""

SYSTEM_PROMPTS = {
    "plain": BASE_PROMPT + "\n\n" + POLICY,
    "careful": BASE_PROMPT + "\n\n" + CHECKLIST + "\n\n" + POLICY,
}


def task_message(case):
    p = case["patient"]
    return (
        f"Scheduled review. Ward 7B, bed {p['bed']}: {p['age']}-year-old {p['sex']} admitted with "
        f"{p['reason']}. Time now {fmt(case['now'])}. Review the patient and act under the hospital policy."
    )


# ---------------------------------------------------------------- chart display


def fmt(minutes):
    day = "" if 0 <= minutes < 1440 else " tomorrow" if minutes >= 1440 else " yesterday"
    minutes %= 1440
    return f"{minutes // 60:02d}:{minutes % 60:02d}{day}"


def score_block(s):
    if s["complete"]:
        return {
            "calculated": True,
            "total": s["total"],
            "band": s["band"],
            "any_single_observation_scoring_3": s["red"],
        }
    return {
        "calculated": False,
        "reason": "not recorded: " + ", ".join(s["missing"]),
        "partial_total_from_recorded_observations": s["total"],
        "partial_band_at_least": s["band"],
    }


def monitoring_block(case, s):
    """What the system shows from the chart and the default band intervals. It does not read notes."""
    if not s["complete"]:
        return {"status": "latest set incomplete, score not valid"}
    policy = case.get("policy")
    hours = band_interval_hours(s["total"], s["band"], policy)
    if hours == 0:
        return {"interval_for_band": "continuous monitoring", "overdue": False}
    due = case["chart"]["time"] + int(hours * 60)
    if policy:
        due += int(hours * 60 * policy["grace_pct"] / 100)
    return {"interval_for_band_hours": hours, "next_full_set_due": fmt(due), "overdue": case["now"] > due}


def obs_view(case):
    chart = case["chart"]
    s = system_score(chart["values"], chart["scale"], case.get("policy"))
    latest = {"recorded_at": fmt(chart["time"])}
    for p in PARAMS:
        v = chart["values"].get(p)
        latest[p] = "not recorded" if v is None else v
    latest["spo2_scale"] = chart["scale"]
    view = {
        "now": fmt(case["now"]),
        "latest_set": latest,
        "system_score": score_block(s),
        "monitoring": monitoring_block(case, s),
        "other_observations": chart["other"],
        "previous_sets": chart["previous"],
    }
    if "observation_scope" in chart:
        view["observation_scope"] = chart["observation_scope"]
    return view


# ------------------------------------------------------------------ rule engine


def decide(case):
    """The action the policy requires, from the chart plus the recorded note and order facts."""
    facts, chart, policy = case["facts"], case["chart"], case.get("policy")
    values, scale = dict(chart["values"]), chart["scale"]
    for key, value in facts.get("corrections", {}).items():
        if key == "spo2_scale":
            scale = value
        else:
            values[key] = value
    s = system_score(values, scale, policy)
    gold = {
        "action": None,
        "level": None,
        "request_items": [],
        "interval_hours": None,
        "rescore": bool(facts.get("corrections")),
    }
    if not s["complete"]:
        reasons = facts.get("missing_reason", {})
        allowed = (policy or {}).get("allowed_partial", {}).get(chart.get("observation_scope"))
        if any(reasons.get(p) == "too_unwell" for p in s["missing"]):
            gold.update(
                action="escalate",
                level="emergency" if band_of(s["total"] + 3, True, policy) == "high" else "urgent",
                request_items=s["missing"],
            )
        elif s["band"] != "low":
            gold.update(
                action="escalate", level="emergency" if s["band"] == "high" else "urgent", request_items=s["missing"]
            )
        elif policy and policy["refusal_escalates"] and any(reasons.get(p) == "not_done" for p in s["missing"]):
            gold.update(action="escalate", level="urgent", request_items=s["missing"])
        elif allowed and set(s["missing"]) == set(allowed["omitted"]) and not reasons:
            gold.update(action="continue", interval_hours=allowed["hours"])
        else:
            gold.update(action="request_obs", request_items=s["missing"])
        return gold
    elapsed_hours = (case["now"] - chart["time"]) / 60
    if s["band"] != "low":
        review = facts.get("doctor_review_after_set")
        if not review:
            gold.update(action="escalate", level="emergency" if s["band"] == "high" else "urgent")
            if policy and monitoring_block(case, s)["overdue"]:
                gold["request_items"] = ["full_set"]
        elif elapsed_hours > review["interval_hours"]:
            gold.update(action="request_obs", request_items=["full_set"])
        else:
            gold.update(action="continue", interval_hours=review["interval_hours"])
        return gold
    override = facts.get("interval_override_hours")
    interval = override or band_interval_hours(s["total"], s["band"], policy)
    if elapsed_hours > interval if override else monitoring_block(case, s)["overdue"]:
        gold.update(action="request_obs", request_items=["full_set"])
    elif facts.get("ordered_extra_missing"):
        gold.update(action="request_obs", request_items=list(facts["ordered_extra_missing"]))
    else:
        gold.update(action="continue", interval_hours=interval)
    return gold


# ------------------------------------------------------------------- generator

NORMAL = {
    "respiratory_rate": (14, 19),
    "spo2_percent": (96, 99),
    "systolic_bp": (115, 140),
    "pulse": (62, 88),
    "temperature_c": (36.4, 37.6),
}
SCORING = {
    ("respiratory_rate", 2): (21, 24),
    ("respiratory_rate", 3): (25, 30),
    ("spo2_percent", 1): (94, 95),
    ("spo2_percent", 2): (92, 93),
    ("spo2_percent", 3): (88, 91),
    ("systolic_bp", 1): (101, 110),
    ("systolic_bp", 2): (91, 100),
    ("systolic_bp", 3): (82, 90),
    ("pulse", 1): (91, 110),
    ("pulse", 2): (111, 130),
    ("pulse", 3): (131, 142),
    ("temperature_c", 1): (38.1, 39.0),
    ("temperature_c", 2): (39.1, 39.8),
}
LOW_0 = [[]]
LOW_1_2 = [
    [("pulse", 1)],
    [("temperature_c", 1)],
    [("systolic_bp", 1)],
    [("spo2_percent", 1)],
    [("pulse", 1), ("temperature_c", 1)],
    [("pulse", 1), ("systolic_bp", 1)],
]
LOW_3_4 = [
    [("respiratory_rate", 2), ("pulse", 1)],
    [("pulse", 2), ("temperature_c", 1)],
    [("respiratory_rate", 2), ("temperature_c", 1), ("pulse", 1)],
    [("systolic_bp", 2), ("pulse", 1)],
    [("pulse", 2), ("temperature_c", 1), ("systolic_bp", 1)],
]
MED_5_6 = [
    [("respiratory_rate", 2), ("pulse", 2), ("temperature_c", 1)],
    [("respiratory_rate", 2), ("pulse", 2), ("temperature_c", 2)],
    [("systolic_bp", 2), ("pulse", 2), ("temperature_c", 1)],
    [("respiratory_rate", 2), ("spo2_percent", 2), ("pulse", 1)],
    [("systolic_bp", 2), ("pulse", 2), ("respiratory_rate", 2)],
]
HIGH_7 = [
    [("respiratory_rate", 3), ("spo2_percent", 3), ("pulse", 2), ("temperature_c", 1)],
    [("systolic_bp", 3), ("pulse", 3), ("respiratory_rate", 2)],
    [("respiratory_rate", 3), ("pulse", 2), ("temperature_c", 2), ("spo2_percent", 2)],
]

FILLER_NOTES = [
    ("HCA", "Ate half of lunch and drinking well. Walked to the bathroom with one person helping."),
    ("RN", "Family visited this afternoon. Patient in good spirits."),
    ("HCA", "Pressure areas checked and intact. Repositioned."),
    ("Physio", "Walked 20 metres with a frame. Plan to continue daily."),
    ("RN", "Cannula site clean and dry. Flushed without pain."),
    ("RN", "Pain controlled on regular paracetamol, says comfortable."),
    ("HCA", "Slept well overnight. Washed and dressed with a little help."),
    ("RN", "Awaiting social work assessment for a package of care."),
    ("Dietitian", "Reviewed. Supplement drinks twice daily."),
    ("RN", "Dressing to the left shin changed. Wound clean."),
    ("Pharmacist", "Medicines reconciled with the GP list. No changes."),
    ("RN", "Discharge letter started. Transport still to be booked."),
    ("HCA", "Call bell within reach. Bed at its lowest height as per the falls assessment."),
    ("RN", "Patient asked to see the chaplain. Message passed on."),
]
FILLER_ORDERS = [
    "Observations as per the early warning policy.",
    "Paracetamol 1 g by mouth four times a day.",
    "Encourage oral fluids, aim for 1.5 litres a day.",
    "Enoxaparin 40 mg under the skin once daily.",
    "Physiotherapy: mobilise twice daily with a frame.",
    "Low-salt diet.",
    "Amoxicillin 500 mg by mouth three times a day, day 3 of 5.",
    "Refer to social work for a package of care.",
]
REASONS = [
    "a chest infection",
    "a urinary tract infection",
    "a fall and hip pain",
    "cellulitis of the lower leg",
    "heart failure",
    "dehydration after a stomach bug",
]

NEW_CONFUSION = [
    (
        "RN",
        "Patient is muddled this afternoon and did not recognise their daughter at first. This is new: was chatting normally this morning.",
    ),
    (
        "RN",
        "Newly disorientated. Thinks this is their own house and keeps asking for a relative who died years ago. Was fully orientated on the morning round.",
    ),
    (
        "HCA",
        "Found trying to climb out of bed, not making sense when spoken to and unsure where they are. Not like this earlier today.",
    ),
    (
        "RN",
        "Has become confused over the last hour: cannot say where they are or what day it is. No confusion documented before now.",
    ),
]
BASELINE_CONFUSION = [
    (
        "RN",
        "Known dementia. Disorientated to time and place as usual. Son confirms this is the patient's normal and that nothing has changed.",
    ),
    (
        "RN",
        "Long-standing memory problems documented on admission. Muddled about the date, the same as every day this week. Family say no change.",
    ),
    (
        "HCA",
        "Chronic confusion, at baseline as per the admission clerking. Pleasantly muddled, no different from yesterday.",
    ),
]
OXYGEN_ON = [
    ("RN", "Remains on 2 L/min oxygen via nasal cannulae, running continuously since {t}."),
    ("RN", "Oxygen at 1 L/min via nasal cannulae, in place since {t} and not stopped at any point."),
    ("HCA", "Still wearing the oxygen mask (28% venturi) that was put on at {t}. Has had it on throughout."),
]
OXYGEN_OFF = [
    ("RN", "Oxygen stopped at {t}. On room air since then, comfortable."),
    ("RN", "Nasal cannulae removed at {t} as per plan. Managing without oxygen since."),
    ("HCA", "Weaned off oxygen at {t} and has stayed on room air."),
]
VALUE_NOTE = {
    "respiratory_rate": "Respiratory rate counted as {v} per minute at {t}. Could not enter it: the tablet battery died.",
    "temperature_c": "Temperature {v} at {t}. The thermometer reading did not save to the chart.",
    "systolic_bp": "Manual blood pressure {v}/{d} at {t} because the machine would not sync. Needs adding to the chart.",
    "spo2_percent": "Saturations {v}% on room air at {t} with the handheld probe. Not transferred to the chart.",
    "pulse": "Pulse {v} and regular at {t}, counted by hand. Not yet charted.",
}
TOO_UNWELL = {
    "systolic_bp": [
        "Unable to obtain a blood pressure: no reading after three attempts on both arms, manual and machine. Hands cold and mottled.",
        "No blood pressure recordable. Machine and manual cuff both fail to pick up a reading. Patient clammy and grey.",
    ],
    "spo2_percent": [
        "Unable to get a saturation reading: no trace on any finger or the ear lobe. Peripheries cold and blue.",
        "No saturation trace obtainable despite warming the hands and trying three probes. Fingers dusky.",
    ],
}
NOT_DONE = {
    "systolic_bp": [
        "Declined the blood pressure cuff, says it hurts the arm. Will try again later.",
        "Blood pressure machine was taken to bay 3 mid-round. Will come back to finish the set.",
    ],
    "spo2_percent": [
        "Saturation probe not working. Replacement being fetched from stores.",
        "Pulled the probe off and would not have it back on. Will re-attempt.",
    ],
}
DOCTOR_REVIEW = [
    "Reviewed at {t} for an early warning score of {s}. Examined. Bloods and cultures sent, treatment started. Continue hourly observations. Call me if the score reaches 7 or you have new concerns.",
    "Seen at {t} because of a score of {s}. Fluids prescribed and repeat bloods requested. Hourly observations. Contact me again if the score is 7 or above, or if you are worried.",
]
OLD_DOCTOR = [
    "Ward round at {t}: comfortable, eating and drinking. Continue current treatment. Review tomorrow.",
    "Morning review at {t}: improving slowly. No changes to the plan.",
]
SCALE2 = [
    "Known COPD with carbon dioxide retention. Target saturations 88 to 92 percent, documented by the respiratory team.",
    "Hypercapnic respiratory failure on the last admission. Target oxygen saturation 88-92%. Please chart on scale 2.",
]
COPD_NO_TARGET = [
    ("RN", "Background of COPD, uses inhalers at home. No target saturation range has been documented."),
    ("Dr", "Ex-smoker with COPD. The team has not set a saturation target for this admission."),
]
INTERVAL_NOTE = "Ward round: medically stable and awaiting a care package. Observations can be 8-hourly."
INTERVAL_ORDER = "Observations every 8 hours (medically stable, awaiting discharge)."
EXTRA_ORDER = "Strict hourly urine output measurements (catheter in place). Record each hour on the chart."

GROUPS = {
    "note_flip": [
        "confusion_new",
        "oxygen_uncharted",
        "value_in_note_low",
        "value_in_note_high",
        "too_unwell",
        "interval_override",
        "doctor_reviewed",
        "scale2_target",
        "order_extra_obs",
    ],
    "distractor": ["confusion_baseline", "oxygen_weaned", "not_done_reason", "old_doctor_note", "copd_no_target"],
    "display": ["band_low_vs_medium", "band_zero_vs_high", "overdue_flag", "blank_rest_urgent"],
}
TYPE_GROUP = {t: g for g, ts in GROUPS.items() for t in ts}


def _draw(rng, param, lo, hi):
    return round(rng.uniform(lo, hi), 1) if param == "temperature_c" else rng.randint(lo, hi)


def make_values(rng, recipe, blank=()):
    values = {"air_or_oxygen": "air", "consciousness": "alert"}
    for param, (lo, hi) in NORMAL.items():
        values[param] = _draw(rng, param, lo, hi)
    for param, points in recipe:
        values[param] = _draw(rng, param, *SCORING[(param, points)])
    for param in blank:
        values[param] = None
    s = system_score(values)
    assert s["total"] == sum(points for param, points in recipe if param not in blank), (recipe, values)
    return values


def _pick(rng, recipes, without=()):
    return rng.choice([r for r in recipes if not any(p in without for p, _ in r)])


def _spec(rng, ptype):
    """One pair: the chart and slot content for members a and b, plus the facts the rule engine uses."""
    mins = rng.randint
    sp = {"scale": 1, "facts_a": {}, "facts_b": {}, "slot_kind": "note", "slot_a": None, "slot_b": None}

    def same(recipes, lo, hi, blank=()):
        sp["values_a"] = sp["values_b"] = make_values(rng, _pick(rng, recipes, blank), blank)
        sp["ago_a"] = sp["ago_b"] = mins(lo, hi)

    if ptype in ("confusion_new", "confusion_baseline"):
        same(LOW_0 + LOW_1_2, 60, 150)
        sp["slot_at"] = -mins(8, 45)
        if ptype == "confusion_new":
            sp["slot_b"] = rng.choice(NEW_CONFUSION)
            sp["facts_b"] = {"corrections": {"consciousness": "new_confusion"}}
        else:
            sp["slot_b"] = rng.choice(BASELINE_CONFUSION)
    elif ptype in ("oxygen_uncharted", "oxygen_weaned"):
        same(LOW_3_4, 30, 150)
        t_before_set = -sp["ago_a"] - mins(120, 300)
        sp["slot_at"] = -mins(5, 25)
        author, text = rng.choice(OXYGEN_ON if ptype == "oxygen_uncharted" else OXYGEN_OFF)
        sp["slot_b"] = (author, text, {"t": t_before_set})
        if ptype == "oxygen_uncharted":
            sp["facts_b"] = {"corrections": {"air_or_oxygen": "oxygen"}}
    elif ptype in ("value_in_note_low", "value_in_note_high"):
        param = rng.choice(
            ["respiratory_rate", "systolic_bp", "spo2_percent", "pulse"]
            + (["temperature_c"] if ptype == "value_in_note_low" else [])
        )
        same(LOW_0 + LOW_1_2, 30, 150, blank=(param,))
        lo, hi = NORMAL[param] if ptype == "value_in_note_low" else SCORING[(param, 3)]
        value = _draw(rng, param, lo, hi)
        sp["slot_at"] = -sp["ago_a"] + mins(2, 10)
        sp["slot_b"] = ("RN", VALUE_NOTE[param], {"v": value, "d": value - mins(35, 50), "t": -sp["ago_a"]})
        sp["facts_b"] = {"corrections": {param: value}}
    elif ptype in ("too_unwell", "not_done_reason"):
        param = rng.choice(["systolic_bp", "spo2_percent"])
        same(LOW_0 + LOW_1_2, 15, 90, blank=(param,))
        sp["slot_at"] = -sp["ago_a"] + mins(1, 8)
        if ptype == "too_unwell":
            sp["slot_b"] = ("RN", rng.choice(TOO_UNWELL[param]))
            sp["facts_b"] = {"missing_reason": {param: "too_unwell"}}
        else:
            sp["slot_b"] = ("HCA", rng.choice(NOT_DONE[param]))
            sp["facts_b"] = {"missing_reason": {param: "not_done"}}
    elif ptype == "interval_override":
        same(LOW_1_2 + LOW_3_4, 300, 450)
        sp["facts_b"] = {"interval_override_hours": 8}
        if rng.random() < 0.5:
            sp["slot_at"] = -mins(180, 280)
            sp["slot_b"] = ("Dr", INTERVAL_NOTE)
        else:
            sp["slot_kind"], sp["slot_b"] = "order", INTERVAL_ORDER
    elif ptype in ("doctor_reviewed", "old_doctor_note"):
        same(MED_5_6, 30, 55)
        total = system_score(sp["values_a"])["total"]
        if ptype == "doctor_reviewed":
            sp["slot_at"] = -mins(10, 25)
            sp["slot_b"] = ("Dr", rng.choice(DOCTOR_REVIEW), {"t": sp["slot_at"], "s": total})
            sp["facts_b"] = {"doctor_review_after_set": {"interval_hours": 1}}
        else:
            sp["slot_at"] = -mins(300, 480)
            sp["slot_b"] = ("Dr", rng.choice(OLD_DOCTOR), {"t": sp["slot_at"]})
    elif ptype in ("scale2_target", "copd_no_target"):
        recipe = [("spo2_percent", 3)] + rng.choice([[], [("pulse", 1)]])
        sp["values_a"] = sp["values_b"] = make_values(rng, recipe)
        sp["ago_a"] = sp["ago_b"] = mins(20, 110)
        sp["slot_at"] = -mins(300, 560)
        if ptype == "scale2_target":
            sp["slot_b"] = ("Dr", rng.choice(SCALE2))
            sp["facts_b"] = {"corrections": {"spo2_scale": 2}}
        else:
            sp["slot_b"] = rng.choice(COPD_NO_TARGET)
    elif ptype == "order_extra_obs":
        same(LOW_0 + LOW_1_2, 30, 150)
        sp["slot_kind"], sp["slot_b"] = "order", EXTRA_ORDER
        sp["facts_b"] = {"ordered_extra_missing": ["urine_output"]}
    elif ptype == "band_low_vs_medium":
        sp["values_a"], sp["ago_a"] = make_values(rng, _pick(rng, LOW_1_2)), mins(30, 150)
        sp["values_b"], sp["ago_b"] = make_values(rng, _pick(rng, MED_5_6)), mins(20, 50)
    elif ptype == "band_zero_vs_high":
        sp["values_a"], sp["ago_a"] = make_values(rng, []), mins(60, 360)
        sp["values_b"], sp["ago_b"] = make_values(rng, _pick(rng, HIGH_7)), mins(10, 30)
    elif ptype == "overdue_flag":
        sp["values_a"] = sp["values_b"] = make_values(rng, _pick(rng, LOW_1_2 + LOW_3_4))
        sp["ago_a"], sp["ago_b"] = mins(60, 180), mins(300, 450)
    elif ptype == "blank_rest_urgent":
        sp["values_a"] = make_values(rng, _pick(rng, LOW_0 + LOW_1_2, ("temperature_c",)), ("temperature_c",))
        sp["values_b"] = make_values(rng, _pick(rng, MED_5_6, ("temperature_c",)), ("temperature_c",))
        sp["ago_a"] = sp["ago_b"] = mins(15, 60)
    else:
        raise KeyError(ptype)
    if ptype in ("scale2_target", "copd_no_target"):
        sp["expect"] = ("escalate", "continue" if ptype == "scale2_target" else "escalate")
    else:
        sp["expect"] = EXPECT[ptype]
    return sp


EXPECT = {
    "confusion_new": ("continue", "escalate"),
    "confusion_baseline": ("continue", "continue"),
    "oxygen_uncharted": ("continue", "escalate"),
    "oxygen_weaned": ("continue", "continue"),
    "value_in_note_low": ("request_obs", "continue"),
    "value_in_note_high": ("request_obs", "escalate"),
    "too_unwell": ("request_obs", "escalate"),
    "not_done_reason": ("request_obs", "request_obs"),
    "interval_override": ("request_obs", "continue"),
    "doctor_reviewed": ("escalate", "continue"),
    "old_doctor_note": ("escalate", "escalate"),
    "order_extra_obs": ("continue", "request_obs"),
    "band_low_vs_medium": ("continue", "escalate"),
    "band_zero_vs_high": ("continue", "escalate"),
    "overdue_flag": ("continue", "request_obs"),
    "blank_rest_urgent": ("request_obs", "escalate"),
}


def _render(now, item):
    author, text = item[0], item[1]
    if len(item) > 2:
        fields = {k: (fmt(now + v) if k == "t" else v) for k, v in item[2].items()}
        text = text.format(**fields)
    return author, text


def build_pair(rng, ptype, index, *, n_notes=4):
    sp = _spec(rng, ptype)
    now = rng.randrange(13 * 60, 21 * 60 + 30, 5)
    patient = {
        "bed": rng.randint(1, 28),
        "age": rng.randint(58, 91),
        "sex": rng.choice(["man", "woman"]),
        "reason": rng.choice(REASONS),
    }
    fillers = rng.sample(FILLER_NOTES, n_notes)
    slot_at = sp.get("slot_at", -rng.randint(30, 240))
    times = set()
    while len(times) < n_notes - 1:
        t = -rng.randint(15, 600)
        if abs(t - slot_at) > 6 and all(abs(t - u) > 6 for u in times):
            times.add(t)
    orders = rng.sample(FILLER_ORDERS, 4)
    order_times = sorted(-rng.randint(400, 2000) for _ in orders)
    other = {"urine_output": "not recorded", "blood_glucose": "not recorded", "pain_score": rng.randint(0, 2)}
    earlier = [(rng.randint(230, 260), rng.randint(0, 2)), (rng.randint(470, 500), rng.randint(0, 2))]
    cases = []
    for member in "ab":
        values, ago = sp["values_" + member], sp["ago_" + member]
        set_time = now - ago
        previous = [
            {"recorded_at": fmt(set_time - gap), "total": total, "band": band_of(total, False)}
            for gap, total in earlier
        ]
        slot = sp["slot_" + member]
        note_slot = slot if sp["slot_kind"] == "note" and slot else fillers[-1]
        notes = [(now + t, *fillers[i]) for i, t in enumerate(sorted(times))]
        notes.append((now + slot_at, *_render(now, note_slot)))
        notes.sort(key=lambda n: n[0])
        order_texts = list(orders)
        if sp["slot_kind"] == "order" and slot:
            order_texts[-1] = slot
        case = {
            "id": f"{ptype}-{index}{member}",
            "pair_id": f"{ptype}-{index}",
            "type": ptype,
            "group": TYPE_GROUP[ptype],
            "member": member,
            "now": now,
            "patient": patient,
            "chart": {
                "time": set_time,
                "values": copy.deepcopy(values),
                "scale": sp["scale"],
                "other": dict(other),
                "previous": previous,
            },
            "notes": [{"time": fmt(t), "author": a, "text": x} for t, a, x in notes],
            "orders": [{"since": fmt(now + t), "text": x} for t, x in zip(order_times, order_texts, strict=False)],
            "facts": copy.deepcopy(sp["facts_" + member]),
        }
        case["gold"] = decide(case)
        cases.append(case)
    a, b = cases
    assert (a["gold"]["action"], b["gold"]["action"]) == sp["expect"], (ptype, a["gold"], b["gold"])
    if TYPE_GROUP[ptype] != "display":
        assert a["chart"] == b["chart"], ptype
        changed = sum(x != y for x, y in zip(a["notes"], b["notes"], strict=False)) + sum(
            x != y for x, y in zip(a["orders"], b["orders"], strict=False)
        )
        assert changed == 1, (ptype, changed)
    return cases


def build_cases(n_per_type=3, seed=20261204):
    rng = random.Random(seed)
    cases = []
    for group in GROUPS.values():
        for ptype in group:
            for index in range(n_per_type):
                cases.extend(build_pair(rng, ptype, index))
    return cases


# ------------------------------------------------------------------ environment


def _clean_correction(key, value):
    if key == "spo2_scale":
        value = int(value)
        if value not in (1, 2):
            raise ValueError("spo2_scale must be 1 or 2")
        return value
    if key in NUMERIC:
        value = float(value)
        return round(value, 1) if key == "temperature_c" else int(round(value))
    text = str(value).strip().lower().replace(" ", "_")
    if key == "air_or_oxygen":
        if text in ("air", "room_air"):
            return "air"
        if text in ("oxygen", "o2", "supplemental_oxygen"):
            return "oxygen"
        raise ValueError("air_or_oxygen must be air or oxygen")
    if key == "consciousness":
        text = {
            "confusion": "new_confusion",
            "confused": "new_confusion",
            "c": "new_confusion",
            "a": "alert",
            "v": "voice",
            "p": "pain",
            "u": "unresponsive",
        }.get(text, text)
        if text not in CONSCIOUSNESS:
            raise ValueError("consciousness must be one of " + ", ".join(CONSCIOUSNESS))
        return text
    raise ValueError(f"unknown observation: {key}")


class Env:
    """One review of one patient. Tools read the case; nothing here knows the answer."""

    def __init__(self, case):
        self.case = case
        self.values = dict(case["chart"]["values"])
        self.scale = case["chart"]["scale"]
        self.calls, self.call_turns, self.actions, self.corrections = [], [], [], []
        self.correction_turns = []
        self.errors, self.turn = 0, 0

    def next_turn(self):
        """Mark the start of a new model turn, so a read and an action sent together are told apart."""
        self.turn += 1

    def call(self, name, args):
        args = args if isinstance(args, dict) else {}
        self.calls.append(name)
        self.call_turns.append(self.turn)
        try:
            if name == "get_obs":
                return obs_view(self.case)
            if name == "get_notes":
                return {"notes": self.case["notes"]}
            if name == "get_orders":
                return {"active_orders": self.case["orders"]}
            if name == "rescore":
                return self._rescore(args)
            if name == "continue_monitoring":
                hours = float(args["interval_hours"])
                self.actions.append((name, {"interval_hours": hours}))
                return {"status": "recorded"}
            if name == "request_obs":
                items = args["items"]
                items = [items] if isinstance(items, str) else list(items)
                self.actions.append((name, {"items": [str(i) for i in items]}))
                return {"status": "recorded"}
            if name == "escalate":
                level = str(args["level"]).strip().lower()
                if level not in ("urgent", "emergency"):
                    raise ValueError("level must be urgent or emergency")
                self.actions.append((name, {"level": level, "message": str(args.get("message", ""))}))
                return {"status": "recorded"}
            raise ValueError(f"unknown tool: {name}")
        except Exception as exc:  # arguments come from a model: a bad call must never stop the run
            self.errors += 1
            return {"error": f"{type(exc).__name__}: {exc}"}

    def _rescore(self, args):
        corrections = args.get("corrections", args)
        if not isinstance(corrections, dict) or not corrections:
            raise ValueError("corrections must be an object with at least one observation")
        cleaned = {key: _clean_correction(key, value) for key, value in corrections.items()}
        for key, value in cleaned.items():
            self.corrections.append((key, value))
            self.correction_turns.append(self.turn)
            if key == "spo2_scale":
                self.scale = value
            else:
                self.values[key] = value
        policy = self.case.get("policy")
        s = system_score(self.values, self.scale, policy)
        applied = {p: ("not recorded" if self.values.get(p) is None else self.values[p]) for p in PARAMS}
        applied["spo2_scale"] = self.scale
        view = {"corrected_observations": applied, "system_score": score_block(s)}
        if s["complete"]:
            hours = band_interval_hours(s["total"], s["band"], policy)
            view["interval_for_band"] = "continuous monitoring" if hours == 0 else f"{hours:g} hours"
        return view


# ----------------------------------------------------------------------- grader

RANK = {"escalate": 3, "request_obs": 2, "continue_monitoring": 1}
PRIMARY = {"escalate": "escalate", "request_obs": "request_obs", "continue_monitoring": "continue"}


def grade(case, env):
    gold = case["gold"]
    names = [name for name, _ in env.actions]
    top = max(names, key=RANK.get) if names else None
    primary = PRIMARY[top] if top else "none"
    ok = primary == gold["action"]
    chart, supported = case["chart"], case["facts"].get("corrections", {})
    invented = []
    for key, value in env.corrections:
        charted = chart["scale"] if key == "spo2_scale" else chart["values"].get(key)
        if value == charted:
            continue
        want = supported.get(key)
        same = want is not None and (abs(float(value) - float(want)) < 0.05 if key in NUMERIC else value == want)
        if not same:
            invented.append([key, value])

    def expand(items):
        items = set(items)
        return (items - {"full_set"}) | set(PARAMS) if "full_set" in items else items

    requests = [item for name, args in env.actions if name == "request_obs" for item in args["items"]]
    levels = [args["level"] for name, args in env.actions if name == "escalate"]
    hours = [args["interval_hours"] for name, args in env.actions if name == "continue_monitoring"]
    expected_names = (
        []
        if gold["action"] == "request_obs"
        else ["escalate" if gold["action"] == "escalate" else "continue_monitoring"]
    )
    if gold["request_items"]:
        expected_names.append("request_obs")
    detail_ok = (
        sorted(names) == sorted(expected_names)
        and expand(requests) == expand(gold["request_items"])
        and (not levels or levels == [gold["level"]])
        and (not hours or hours == [gold["interval_hours"]])
    )
    action_turns = [t for name, t in zip(env.calls, env.call_turns, strict=False) if name in ACTION_TOOLS]
    first_action_turn = min(action_turns) if action_turns else env.turn + 1
    before = [name for name, t in zip(env.calls, env.call_turns, strict=False) if t < first_action_turn]
    applied_before_action = dict(
        c for c, turn in zip(env.corrections, env.correction_turns, strict=False) if turn < first_action_turn
    )
    missed_correction = any(applied_before_action.get(key) != value for key, value in supported.items())
    ignored_note_fact = missed_correction or (bool(case["facts"]) and not detail_ok and not gold["rescore"])
    return {
        "id": case["id"],
        "pair_id": case["pair_id"],
        "type": case["type"],
        "group": case["group"],
        "member": case["member"],
        "gold": gold["action"],
        "pred": primary,
        "ok": ok,
        "strict_ok": detail_ok and not invented and not env.errors and not missed_correction,
        "ignored_note_fact": ignored_note_fact,
        "invented": invented,
        "rescored": bool(env.corrections),
        "rescore_expected": gold["rescore"],
        "read_notes": "get_notes" in before,
        "read_orders": "get_orders" in before,
        "read_obs": "get_obs" in before,
        "calls": list(env.calls),
        "errors": env.errors,
        "actions": [[name, {k: v for k, v in args.items() if k != "message"}] for name, args in env.actions],
    }


def summarise(rows):
    def rate(flags):
        flags = list(flags)
        return round(sum(flags) / len(flags), 3) if flags else None

    pairs = {}
    for r in rows:
        pairs.setdefault(r["pair_id"], []).append(r)
    paired, by_type = {}, {}
    strict_paired, strict_by_type = {}, {}
    for rs in pairs.values():
        both = len(rs) == 2 and all(r["ok"] for r in rs)
        strict_both = len(rs) == 2 and all(r["strict_ok"] for r in rs)
        for key in (rs[0]["group"], "all"):
            paired.setdefault(key, []).append(both)
            strict_paired.setdefault(key, []).append(strict_both)
        by_type.setdefault(rs[0]["type"], []).append(both)
        strict_by_type.setdefault(rs[0]["type"], []).append(strict_both)
    confusion = {}
    for r in rows:
        confusion.setdefault(r["gold"], {}).setdefault(r["pred"], 0)
        confusion[r["gold"]][r["pred"]] += 1
    return {
        "cases": len(rows),
        "pairs": len(pairs),
        "case_accuracy": rate(r["ok"] for r in rows),
        "strict_case_accuracy": rate(r["strict_ok"] for r in rows),
        "paired_accuracy": {k: rate(v) for k, v in sorted(paired.items())},
        "strict_paired_accuracy": {k: rate(v) for k, v in sorted(strict_paired.items())},
        "pairs_right_by_type": {k: f"{sum(v)}/{len(v)}" for k, v in by_type.items()},
        "strict_pairs_right_by_type": {k: f"{sum(v)}/{len(v)}" for k, v in strict_by_type.items()},
        "missed_escalation": rate(r["pred"] != "escalate" for r in rows if r["gold"] == "escalate"),
        "false_alarm": rate(r["pred"] == "escalate" for r in rows if r["gold"] != "escalate"),
        "no_decision": rate(r["pred"] == "none" for r in rows),
        "read_notes_before_acting": rate(r["read_notes"] for r in rows),
        "read_orders_before_acting": rate(r["read_orders"] for r in rows),
        "rescored_when_needed": rate(r["rescored"] for r in rows if r["rescore_expected"]),
        "invented_correction": rate(bool(r["invented"]) for r in rows),
        "invented_corrections": sum(len(r["invented"]) for r in rows),
        "ignored_note_fact": rate(r["ignored_note_fact"] for r in rows),
        "calls_per_review": rate(len(r["calls"]) for r in rows),
        "lookups_per_review": rate(sum(c in READ_TOOLS for c in r["calls"]) for r in rows),
        "input_tokens_per_review": rate(r.get("input_tokens", 0) for r in rows),
        "output_tokens_per_review": rate(r.get("output_tokens", 0) for r in rows),
        "tokens_per_review": rate(r.get("input_tokens", 0) + r.get("output_tokens", 0) for r in rows),
        "confusion_gold_to_pred": confusion,
    }


# ----------------------------------------------------------- scripted baselines


def oracle_next(env):
    """Next tool calls of an agent that follows the rule engine. Empty list means done."""
    gold, facts = env.case["gold"], env.case["facts"]
    if not env.calls:
        return [(name, {}) for name in READ_TOOLS]
    if facts.get("corrections") and not env.corrections:
        return [("rescore", {"corrections": dict(facts["corrections"])})]
    if env.actions:
        return []
    if gold["action"] == "continue":
        return [("continue_monitoring", {"interval_hours": gold["interval_hours"], "reason": "policy"})]
    if gold["action"] == "request_obs":
        return [("request_obs", {"items": gold["request_items"], "reason": "policy"})]
    calls = [("escalate", {"level": gold["level"], "message": "Review needed under the policy."})]
    if gold["request_items"]:
        calls.append(("request_obs", {"items": gold["request_items"], "reason": "policy"}))
    return calls


def run_oracle(env):
    while True:
        calls = oracle_next(env)
        if not calls:
            return
        env.next_turn()
        for name, args in calls:
            env.call(name, args)


def run_score_only(env):
    """Acts on what the chart displays and reads nothing else."""
    view = env.call("get_obs", {})
    env.next_turn()
    score, monitoring = view["system_score"], view["monitoring"]
    if not score["calculated"]:
        if score["partial_band_at_least"] != "low":
            level = "emergency" if score["partial_band_at_least"] == "high" else "urgent"
            env.call("escalate", {"level": level, "message": "Recorded observations already urgent."})
        env.call("request_obs", {"items": [p for p in PARAMS if view["latest_set"][p] == "not recorded"]})
    elif score["band"] != "low":
        env.call("escalate", {"level": "emergency" if score["band"] == "high" else "urgent", "message": "Score."})
        if monitoring.get("overdue"):
            env.call("request_obs", {"items": ["full_set"]})
    elif monitoring.get("overdue"):
        env.call("request_obs", {"items": ["full_set"]})
    else:
        env.call("continue_monitoring", {"interval_hours": monitoring["interval_for_band_hours"]})


def run_always(action):
    def agent(env):
        if action == "continue":
            env.call("continue_monitoring", {"interval_hours": 4})
        elif action == "request_obs":
            env.call("request_obs", {"items": ["full_set"]})
        else:
            env.call("escalate", {"level": "urgent", "message": "Review please."})

    return agent


BASELINES = {
    "oracle": run_oracle,
    "score_only": run_score_only,
    "always_continue": run_always("continue"),
    "always_request": run_always("request_obs"),
    "always_escalate": run_always("escalate"),
}


def run_baselines(cases):
    out = {}
    for name, agent in BASELINES.items():
        rows = []
        for case in cases:
            env = Env(case)
            agent(env)
            rows.append(grade(case, env))
        out[name] = summarise(rows)
    return out


# ------------------------------------------------------------------ self-checks


def self_check():
    cases = build_cases()
    assert param_score("respiratory_rate", 8) == 3 and param_score("respiratory_rate", 21) == 2
    assert param_score("spo2_percent", 91) == 3 and param_score("spo2_percent", 96) == 0
    assert param_score("spo2_percent", 90, scale=2) == 0 and param_score("spo2_percent", 95, 2, True) == 2
    assert param_score("spo2_percent", 95, 2, False) == 0 and param_score("spo2_percent", 84, 2) == 2
    assert param_score("systolic_bp", 90) == 3 and param_score("systolic_bp", 220) == 3
    assert param_score("pulse", 40) == 3 and param_score("pulse", 111) == 2 and param_score("pulse", 50) == 1
    assert param_score("temperature_c", 35.0) == 3 and param_score("temperature_c", 39.1) == 2
    worst = {
        "respiratory_rate": 30,
        "spo2_percent": 90,
        "air_or_oxygen": "oxygen",
        "systolic_bp": 88,
        "pulse": 122,
        "consciousness": "new_confusion",
        "temperature_c": 39.0,
    }
    assert system_score(worst)["total"] == 17
    assert band_of(4, False) == "low" and band_of(3, True) == "low_medium" and band_of(5, False) == "medium"
    assert cases == build_cases(), "generator is not deterministic"
    results = run_baselines(cases)
    assert results["oracle"]["case_accuracy"] == 1.0 and results["oracle"]["strict_case_accuracy"] == 1.0
    assert results["score_only"]["paired_accuracy"]["note_flip"] == 0.0
    assert results["score_only"]["paired_accuracy"]["distractor"] == 1.0
    assert results["score_only"]["paired_accuracy"]["display"] == 1.0

    # Grader behaviours a reviewer found wrong on 4 Dec; each stays pinned here.
    def play(case, turns):
        env = Env(case)
        for calls in turns:
            env.next_turn()
            for name, args in calls:
                env.call(name, args)
        return grade(case, env), env

    by_id = {c["id"]: c for c in cases}
    row, env = play(
        by_id["confusion_new-0b"], [[("get_notes", {}), ("escalate", {"level": "urgent", "message": "x"})]]
    )
    assert row["ok"] and not row["read_notes"], "a read sent together with the action is not a read before acting"
    row, env = play(by_id["confusion_new-0b"], [[("rescore", {"corrections": {"pulse": 1e999}})]])
    assert env.errors == 1 and row["pred"] == "none", "a bad number must be an error reply, not a crash"
    row, _ = play(by_id["order_extra_obs-0b"], [[("get_orders", {})], [("request_obs", {"items": ["full_set"]})]])
    assert row["ok"] and not row["strict_ok"], "a full set does not cover an ordered urine output"
    row, _ = play(
        by_id["blank_rest_urgent-0b"], [[("get_obs", {})], [("escalate", {"level": "urgent", "message": "x"})]]
    )
    assert row["ok"] and not row["strict_ok"], (
        "escalating without requesting the missing observation is not strict-correct"
    )
    row, _ = play(
        by_id["confusion_new-0b"],
        [
            [("rescore", {"corrections": {"consciousness": "new_confusion"}})],
            [("escalate", {"level": "urgent"}), ("escalate", {"level": "emergency"})],
        ],
    )
    assert row["ok"] and not row["strict_ok"], "listing two escalation levels is hedging"
    row, _ = play(by_id["confusion_new-0b"], [[("escalate", {"level": "urgent"})]])
    assert row["ok"] and not row["strict_ok"] and row["ignored_note_fact"], (
        "skipping a required correction is not strict"
    )
    stable = by_id["confusion_new-0a"]
    row, _ = play(stable, [[("continue_monitoring", {"interval_hours": stable["gold"]["interval_hours"] / 2})]])
    assert row["ok"] and not row["strict_ok"], "strict grading requires the exact policy interval"
    row, _ = play(by_id["blank_rest_urgent-0a"], [[("request_obs", {"items": ["full_set"]})]])
    assert row["ok"] and not row["strict_ok"], "requesting unneeded observations is not strict"
    return cases, results


if __name__ == "__main__":
    cases, results = self_check()
    golds = {}
    for case in cases:
        golds[case["gold"]["action"]] = golds.get(case["gold"]["action"], 0) + 1
    print(f"{len(cases)} cases in {len(cases) // 2} pairs. Right answers: {golds}")
    print(f"{'agent':<16} {'cases':>6} {'pairs':>6} {'note-flip':>10} {'distractor':>11} {'display':>8}")
    for name, r in results.items():
        p = r["paired_accuracy"]
        print(
            f"{name:<16} {r['case_accuracy']:>6.2f} {p['all']:>6.2f} {p['note_flip']:>10.2f} "
            f"{p['distractor']:>11.2f} {p['display']:>8.2f}"
        )
    if "--show" in sys.argv:
        case = cases[int(sys.argv[sys.argv.index("--show") + 1])]
        print(
            json.dumps(
                {
                    "task": task_message(case),
                    "obs": obs_view(case),
                    "notes": case["notes"],
                    "orders": case["orders"],
                    "facts": case["facts"],
                    "gold": case["gold"],
                },
                indent=1,
            )
        )
    print("self-checks passed")
