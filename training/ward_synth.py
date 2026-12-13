# ruff: noqa: T201
"""Generate large synthetic Ward Watch SFT and GRPO sets from hand-written phrase banks.

Every label comes from wardprobe.decide; every note passes the fact-survival check; every
row is audited for overlap against all frozen Ward Watch splits before it is written.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import run_model as runner
import ward_hard
import ward_splits as splits
import wardprobe as wp
from ward_notes import mess_pairs

from training import ward_data as data
from training import ward_synth_bank as bank
from training import ward_synth_noise as noise
from training import ward_synth_policy as pol

SEED = 20261301
RESERVED_SEEDS = {
    *splits.SPLIT_SEEDS.values(),
    splits.MESSY_DEV_SEED,
    ward_hard.SEED,
    data.FRESH_SEED,
    20261211,
}
SCOPES = (
    ("overnight sleep round", ("temperature_c",), 4),
    ("overnight sleep round", ("systolic_bp", "temperature_c"), 4),
    ("settled-patient spot check", ("temperature_c",), 3),
    ("settled-patient spot check", ("systolic_bp",), 3),
    ("pre-discharge check", ("systolic_bp", "temperature_c"), 6),
    ("mobility round", ("temperature_c",), 2.5),
)
HARD = (
    "o2_timeline",
    "o2_chart_wrong",
    "review_timing",
    "review_pending",
    "scoped_round",
    "amend_timing",
    "o2_and_review",
)
BROAD = (
    "value_in_note",
    "missing_reason",
    "interval_override",
    "scale2",
    "extra_order",
    "band_display",
    "overdue",
    "partial_urgent",
    "policy_overdue",
    "two_missing",
)
FAMILY_GROUP = {
    "o2_timeline": "note_flip",
    "o2_chart_wrong": "note_flip",
    "review_timing": "note_flip",
    "review_pending": "note_flip",
    "scoped_round": "policy_flip",
    "amend_timing": "note_flip",
    "o2_and_review": "note_flip",
    "value_in_note": "note_flip",
    "missing_reason": "note_flip",
    "interval_override": "note_flip",
    "scale2": "note_flip",
    "extra_order": "note_flip",
    "band_display": "display",
    "overdue": "display",
    "partial_urgent": "display",
    "policy_overdue": "policy_flip",
    "two_missing": "note_flip",
}


class Pair:
    """Two twins built from one shared record; only the flip content differs."""

    def __init__(self, rng, family, pair_id, policy, style):
        self.rng, self.family, self.pair_id = rng, family, pair_id
        self.policies = [policy, policy]
        self.style = style
        self.mention_absent = rng.random() < 0.5
        self.level = rng.choices((0, 1, 2, 3), (1, 2, 4, 3))[0]
        self.now = rng.randrange(6 * 60, 23 * 60 + 30, 5)
        self.patient = {
            "bed": rng.randint(1, 32),
            "age": rng.randint(19, 97),
            "sex": rng.choice(["man", "woman"]),
            "reason": rng.choice(bank.REASONS),
        }
        self.charts = [None, None]
        self.shared_notes = []
        self.flip_notes = ([], [])
        self.orders = [
            {"since": wp.fmt(self.now - rng.randint(400, 3000)), "text": t}
            for t in rng.sample(bank.FILLER_ORDERS[:-1], rng.randint(3, 6))
        ]
        self.flip_orders = ([], [])
        self.facts = [{}, {}]
        self.evidence = [{}, {}]
        self.scope = [None, None]

    # ---- chart
    def chart(self, values, ago, member=None, scale=1):
        set_time = self.now - ago
        previous = []
        for gap in (self.rng.randint(200, 280), self.rng.randint(440, 560)):
            total = self.rng.randint(0, 2)
            previous.append({"recorded_at": wp.fmt(set_time - gap), "total": total, "band": wp.band_of(total, False)})
        other = {
            "urine_output": "not recorded",
            "blood_glucose": "not recorded"
            if self.rng.random() < 0.7
            else f"{self.rng.uniform(4.5, 9.5):.1f} at {wp.fmt(set_time - self.rng.randint(30, 300))}",
            "pain_score": self.rng.randint(0, 3),
        }
        chart = {"time": set_time, "values": dict(values), "scale": scale, "other": other, "previous": previous}
        for m in (0, 1) if member is None else (member,):
            self.charts[m] = copy.deepcopy(chart)
        return set_time

    # ---- notes
    def note(self, author, template, slots=None, *, filed=None, members=(0, 1), event=None, dictated=None):
        """Render one note; members=(0,) or (1,) makes it a flip note for that twin."""
        slots = dict(slots or {})
        rng = random.Random(f"{self.pair_id}:{template}:{sorted(slots.items())}:{filed}")
        dictated = rng.random() < 0.2 if dictated is None else dictated
        text, clean, strings = noise.render(
            template,
            slots,
            max(0, self.level + rng.choice((-1, 0, 0, 1))) if self.level else 0,
            rng,
            time_style=rng.choice(noise.TIME_STYLES) if self.level >= 2 else "colon",
            dictated=dictated and self.level > 0,
        )
        noise.verify_note(clean, text, slots, strings)
        if filed is None:
            filed = event if event is not None else slots.get("t", self.now - rng.randint(20, 600))
        entry = {"filed": filed, "author": author, "text": text}
        if len(members) == 2:
            self.shared_notes.append(entry)
        else:
            self.flip_notes[members[0]].append(entry)
        return entry

    def fillers(self, count):
        rng = self.rng
        times = set()
        while len(times) < count:
            times.add(self.now - rng.randint(10, 700))
        pool = rng.sample(bank.FILLERS, len(bank.FILLERS))
        for t in sorted(times):
            hour = t % 1440 / 60
            for i, (author, text) in enumerate(pool):
                windows = [w for word, w in bank.TIME_WORDS.items() if word in text.lower()]
                if all(lo <= hour < hi for lo, hi in windows) and not (
                    author in ("Physio", "OT", "Dietitian", "SALT", "Social worker", "Discharge coordinator")
                    and not 8 <= hour < 18
                ):
                    pool.pop(i)
                    self.note(author, text, filed=t)
                    break
        if self.level >= 1 and rng.random() < 0.35:
            author, text = rng.choice(bank.VAGUE)
            self.note(author, text, filed=min(self.now - 1, self.charts[0]["time"] + rng.randint(1, 10)))
        if self.level >= 2 and rng.random() < 0.5:
            # Copy-paste carryover of an earlier non-decisive note, and a half-written entry.
            src = rng.choice(self.shared_notes)
            self.shared_notes.append(
                {
                    **src,
                    "filed": src["filed"] + rng.randint(30, 200),
                    "text": "(copied from previous entry) " + src["text"],
                }
            )
        if self.level >= 2 and rng.random() < 0.4:
            author, text = rng.choice(bank.FILLERS)
            words = text.split()
            cut = " ".join(words[: max(2, len(words) // 2)])
            self.note(author, cut + " ...", filed=self.now - rng.randint(5, 400))

    def build(self):
        cases = []
        for m, member in enumerate("ab"):
            notes = sorted(self.shared_notes + self.flip_notes[m], key=lambda n: n["filed"])
            orders = list(self.orders) + self.flip_orders[m]
            policy = self.policies[m]
            case = {
                "id": f"{self.pair_id}{member}",
                "pair_id": self.pair_id,
                "type": self.family,
                "group": FAMILY_GROUP[self.family],
                "member": member,
                "now": self.now,
                "patient": dict(self.patient),
                "chart": copy.deepcopy(self.charts[m]),
                "notes": [{"time": wp.fmt(n["filed"]), "author": n["author"], "text": n["text"]} for n in notes],
                "orders": orders,
                "facts": copy.deepcopy(self.facts[m]),
                "policy": policy,
                "policy_text": pol.policy_document(policy, self.style, mention_absent=self.mention_absent),
                "synth": {"style": self.style, "noise_level": self.level, "evidence": self.evidence[m]},
            }
            if self.scope[m]:
                case["chart"]["observation_scope"] = self.scope[m]
            case["gold"] = wp.decide(case)
            cases.append(case)
        return cases


# ------------------------------------------------------------------ values


def low_values(rng, policy, *, extra=0, allow_zero=True, blank=()):
    """Complete low-band values (no single 3) whose total plus `extra` reaches the urgent threshold if extra>0."""
    recipes = wp.LOW_1_2 + wp.LOW_3_4 + (wp.LOW_0 if allow_zero else [])
    recipes = [
        r for r in recipes if sum(p for _, p in r) <= policy["medium"] - 1 and not any(x in blank for x, _ in r)
    ]
    if extra:
        recipes = [r for r in recipes if sum(p for _, p in r) + extra >= policy["medium"]]
    return wp.make_values(rng, rng.choice(recipes), blank)


def urgent_values(rng, policy):
    options = [r for r in wp.MED_5_6 if policy["medium"] <= sum(p for _, p in r) < policy["high"]]
    options += [
        [("respiratory_rate", 3)],
        [("pulse", 3)],
        [("systolic_bp", 3)],
        [("respiratory_rate", 3), ("pulse", 1)],
    ]
    if rng.random() < 0.2:
        options = [r for r in wp.HIGH_7 if sum(p for _, p in r) >= policy["high"]] or options
    return wp.make_values(rng, rng.choice(options))


def low_ago(rng, policy, values):
    total = wp.system_score(values, 1, policy)["total"]
    hours = policy["zero_hours"] if total == 0 else policy["low_hours"]
    return rng.randint(8, max(9, int(hours * 60) - 15))


# ----------------------------------------------------------------- families


def fam_o2_timeline(pr):
    rng, p = pr.rng, pr.policies[0]
    values = low_values(rng, p, extra=2, allow_zero=False)
    ago = rng.randint(12, 55)
    st = pr.chart(values, ago)
    dev = rng.choice(bank.O2_DEVICES)
    sub = rng.randrange(5)
    on_member = rng.randrange(2)
    gap = rng.randint(3, min(25, ago - 3)) if ago > 6 else 3
    before, after = st - gap, st + rng.randint(3, max(4, ago - 3))
    pr.evidence = [{"set": st}, {"set": st}]
    if sub in (0, 4):  # start, stop, then a restart either side of the set
        t0, t1 = st - rng.randint(150, 320), st - rng.randint(50, 120)
        pr.note("RN", rng.choice(bank.O2_START), {"t": t0, "dev": dev}, filed=t0 + rng.randint(2, 30))
        pr.note("RN", rng.choice(bank.O2_STOP), {"t": t1}, filed=t1 + rng.randint(2, 20))
        tmpl = rng.choice(bank.O2_RESTART if sub == 0 else bank.O2_LATE_ON)
        filed = pr.now - rng.randint(1, max(2, ago - (after - st) - 1)) if sub == 4 else None
        for m in (0, 1):
            t = before if m == on_member else after
            pr.note(
                "RN",
                tmpl,
                {"t": t, "dev": dev},
                filed=filed if filed else max(t + rng.randint(1, 4), st + 1),
                members=(m,),
            )
            pr.evidence[m].update(o2_last=("restart", t), o2_on=m == on_member, chart_o2=False)
    elif sub == 1:  # a single start either side of the set
        tmpl = rng.choice(bank.O2_START)
        for m in (0, 1):
            t = before if m == on_member else after
            pr.note("RN", tmpl, {"t": t, "dev": dev}, filed=max(t, st) + rng.randint(2, 8), members=(m,))
            pr.evidence[m].update(o2_last=("start", t), o2_on=m == on_member, chart_o2=False)
    elif sub == 2:  # on oxygen for hours, weaned either side of the set
        t0 = st - rng.randint(180, 400)
        pr.note("RN", rng.choice(bank.O2_START), {"t": t0, "dev": dev}, filed=t0 + rng.randint(2, 30))
        tmpl = rng.choice(bank.O2_STOP)
        for m in (0, 1):
            t = after if m == on_member else before
            pr.note("RN", tmpl, {"t": t}, filed=max(t, st) + rng.randint(2, 8), members=(m,))
            pr.evidence[m].update(
                o2_last=("stop", t) if m != on_member else ("start", t0), o2_on=m == on_member, chart_o2=False
            )
    else:  # explicit relation to the set
        for m in (0, 1):
            on = m == on_member
            t = before if on else after
            tmpl = rng.choice(bank.O2_REL_ON_BEFORE if on else bank.O2_REL_ON_AFTER)
            pr.note("RN", tmpl, {"t": t, "set": st, "dev": dev}, filed=pr.now - rng.randint(1, 5), members=(m,))
            pr.evidence[m].update(o2_last=("start", t), o2_on=on, chart_o2=False)
    if rng.random() < 0.4:
        author, text = rng.choice(bank.O2_DISTRACTORS)
        pr.note(author, text)
    pr.facts[on_member] = {"corrections": {"air_or_oxygen": "oxygen"}}
    return {on_member: "escalate", 1 - on_member: "continue"}


def fam_o2_chart_wrong(pr):
    """Chart says oxygen; the notes decide whether the patient was really on air at the set."""
    rng, p = pr.rng, pr.policies[0]
    base = low_values(rng, p, extra=2, allow_zero=False)
    values = {**base, "air_or_oxygen": "oxygen"}
    ago = rng.randint(12, 55)
    st = pr.chart(values, ago)
    dev = rng.choice(bank.O2_DEVICES)
    t0 = st - rng.randint(150, 400)
    pr.note("RN", rng.choice(bank.O2_START), {"t": t0, "dev": dev}, filed=t0 + rng.randint(2, 25))
    air_member = rng.randrange(2)
    before, after = st - rng.randint(5, 60), st + rng.randint(3, max(4, ago - 3))
    late = rng.random() < 0.35
    tmpl = rng.choice(bank.O2_LATE_OFF if late else bank.O2_STOP)
    for m in (0, 1):
        t = before if m == air_member else after
        filed = pr.now - rng.randint(1, 4) if late else max(t, st) + rng.randint(1, 6)
        pr.note("RN", tmpl, {"t": t}, filed=filed, members=(m,))
        pr.evidence[m] = {
            "set": st,
            "o2_last": ("stop", t) if m == air_member else ("start", t0),
            "o2_on": m != air_member,
            "chart_o2": True,
        }
    pr.facts[air_member] = {"corrections": {"air_or_oxygen": "air"}}
    return {air_member: "continue", 1 - air_member: "escalate"}


def _review_text(rng, t, s, h, st, rel=None):
    if rel == "after":
        return rng.choice(bank.REVIEW_REL_AFTER), {"t": t, "s": s, "h": h, "set": st}
    if rel == "before":
        return rng.choice(bank.REVIEW_REL_BEFORE), {"t": t, "s": s, "h": h, "set": st}
    return rng.choice(bank.REVIEW + bank.REVIEW_LATE), {"t": t, "s": s, "h": h}


def fam_review_timing(pr):
    rng, p = pr.rng, pr.policies[0]
    values = urgent_values(rng, p)
    ago = rng.randint(14, 150)
    st = pr.chart(values, ago)
    score = wp.system_score(values, 1, p)["total"]
    h = rng.choice((1, 1, 2, 2, 4)) if ago < 100 else rng.choice((1, 2, 4))
    after_member = rng.randrange(2)
    rel = rng.choice((None, None, None, "rel"))
    author = rng.choice(bank.DOCTOR_AUTHORS)
    late = rng.random() < 0.4
    t_after = st + rng.randint(3, max(4, ago - 3))
    t_before = st - rng.randint(5, 120)
    if rng.random() < 0.3:
        t_old = st - rng.randint(300, 600)
        pr.note(
            rng.choice(bank.DOCTOR_AUTHORS),
            rng.choice(bank.OLD_REVIEW),
            {"t": t_old},
            filed=t_old + rng.randint(5, 40),
        )
    for m in (0, 1):
        t = t_after if m == after_member else t_before
        tmpl, slots = _review_text(rng, t, score, h, st, ("after" if m == after_member else "before") if rel else None)
        filed = pr.now - rng.randint(1, 3) if late else max(t, st - 200) + rng.randint(1, 10)
        filed = min(filed, pr.now - 1)
        pr.note(author, tmpl, slots, filed=filed, members=(m,))
        pr.evidence[m] = {"set": st, "review": ("after" if m == after_member else "before", t, h)}
    pr.facts[after_member] = {"doctor_review_after_set": {"interval_hours": h}}
    return None


def fam_review_pending(pr):
    """Doctor review after the set versus a bleep or a nurse being told: only the first counts."""
    rng, p = pr.rng, pr.policies[0]
    values = urgent_values(rng, p)
    ago = rng.randint(14, 90)
    st = pr.chart(values, ago)
    score = wp.system_score(values, 1, p)["total"]
    h = rng.choice((1, 2, 2, 4))
    review_member = rng.randrange(2)
    t = st + rng.randint(3, max(4, ago - 3))
    author, pending = rng.choice(bank.NOT_A_REVIEW)
    for m in (0, 1):
        if m == review_member:
            tmpl, slots = _review_text(rng, t, score, h, st)
            pr.note(
                rng.choice(bank.DOCTOR_AUTHORS),
                tmpl,
                slots,
                filed=min(pr.now - 1, t + rng.randint(1, 8)),
                members=(m,),
            )
            pr.evidence[m] = {"set": st, "review": ("after", t, h)}
        else:
            pr.note(
                author,
                pending,
                {"t": t, "s": score} if "{s}" in pending else {"t": t},
                filed=min(pr.now - 1, t + rng.randint(0, 3)),
                members=(m,),
            )
            pr.evidence[m] = {"set": st, "review": ("pending", t, None)}
    pr.facts[review_member] = {"doctor_review_after_set": {"interval_hours": h}}
    return None


def fam_scoped_round(pr):
    rng = pr.rng
    label, omitted, hours = rng.choice(SCOPES)
    p_allow = pol.draw_policy(rng, rng.randrange(200), scope=(label, omitted, hours))
    p_none = {**p_allow, "allowed_partial": {}}
    sub = rng.randrange(4)
    values = low_values(rng, p_allow, blank=omitted)
    ago = rng.randint(10, int(min(hours, p_allow["low_hours"]) * 60) - 5)
    pr.chart(values, ago)
    pr.scope = [label, label]
    flip = rng.randrange(2)
    pr.evidence = [{"scope": label, "omitted": list(omitted)}, {"scope": label, "omitted": list(omitted)}]
    if sub == 0:  # site allows the scoped round versus a site that does not
        pr.policies = [p_allow, p_none] if flip == 0 else [p_none, p_allow]
        return {flip: "continue", 1 - flip: "request_obs"}
    pr.policies = [p_allow, p_allow]
    if sub == 1:  # chart labelled versus unlabelled
        pr.scope[1 - flip] = None
        pr.evidence[1 - flip]["scope"] = None
        return {flip: "continue", 1 - flip: "request_obs"}
    if sub == 2:  # an omitted reading was declined or failed: no longer a deliberate omission
        param = rng.choice(omitted)
        tmpl = rng.choice(bank.NOT_DONE.get(param, bank.NOT_DONE["systolic_bp"]))
        pr.note("HCA", tmpl, filed=pr.charts[0]["time"] + rng.randint(1, 6), members=(1 - flip,))
        pr.facts[1 - flip] = {"missing_reason": {param: "not_done"}}
        pr.evidence[1 - flip]["missing"] = (param, "not_done")
        return None
    # sub 3: one more observation missing than the scope allows
    extra = rng.choice([x for x in ("respiratory_rate", "pulse", "spo2_percent") if x not in omitted])
    pr.charts[1 - flip]["values"][extra] = None
    return {flip: "continue", 1 - flip: "request_obs"}


def fam_amend_timing(pr):
    rng, p = pr.rng, pr.policies[0]
    param = rng.choice(list(bank.AMEND_SET))
    values = low_values(rng, p, blank=())
    ago = rng.randint(10, 50)
    st = pr.chart(values, ago)
    red = {"systolic_bp": (82, 89), "pulse": (131, 140), "respiratory_rate": (25, 29), "temperature_c": (34.2, 34.9)}[
        param
    ]
    v = round(rng.uniform(*red), 1) if param == "temperature_c" else rng.randint(*red)
    applies = rng.randrange(2)
    earlier = st - rng.randint(180, 300)
    for m in (0, 1):
        if m == applies:
            tmpl, slots = rng.choice(bank.AMEND_SET[param]), {"set": st, "v": v, "d": rng.randint(45, 60)}
        else:
            tmpl, slots = rng.choice(bank.AMEND_EARLIER[param]), {"t": earlier, "v": v, "d": rng.randint(45, 60)}
        slots = {k: x for k, x in slots.items() if "{" + k + "}" in tmpl}
        pr.note("RN", tmpl, slots, filed=pr.now - rng.randint(1, 6), members=(m,))
        pr.evidence[m] = {"set": st, "amend": (param, "set" if m == applies else "earlier")}
    pr.facts[applies] = {"corrections": {param: v}}
    return {applies: "escalate", 1 - applies: "continue"}


def fam_o2_and_review(pr):
    rng, p = pr.rng, pr.policies[0]
    values = low_values(rng, p, extra=2, allow_zero=False)
    ago = rng.randint(15, 60)
    st = pr.chart(values, ago)
    dev = rng.choice(bank.O2_DEVICES)
    t_o2 = st - rng.randint(20, 120)
    pr.note("RN", rng.choice(bank.O2_START), {"t": t_o2, "dev": dev}, filed=t_o2 + rng.randint(2, 15))
    corrected = wp.system_score({**values, "air_or_oxygen": "oxygen"}, 1, p)["total"]
    h = rng.choice((1, 2, 2, 4))
    after_member = rng.randrange(2)
    author = rng.choice(bank.DOCTOR_AUTHORS)
    for m in (0, 1):
        t = st + rng.randint(3, max(4, ago - 3)) if m == after_member else st - rng.randint(5, 15)
        tmpl, slots = _review_text(rng, t, corrected, h, st)
        pr.note(author, tmpl, slots, filed=pr.now - rng.randint(1, 3), members=(m,))
        pr.evidence[m] = {
            "set": st,
            "o2_last": ("start", t_o2),
            "o2_on": True,
            "chart_o2": False,
            "review": ("after" if m == after_member else "before", t, h),
        }
        pr.facts[m] = {"corrections": {"air_or_oxygen": "oxygen"}}
    pr.facts[after_member]["doctor_review_after_set"] = {"interval_hours": h}
    return None


def fam_value_in_note(pr):
    rng, p = pr.rng, pr.policies[0]
    param = rng.choice(list(bank.VALUE_FOR_SET))
    values = low_values(rng, p, blank=(param,))
    ago = rng.randint(10, 60)
    st = pr.chart(values, ago)
    high = rng.random() < 0.5
    if param == "temperature_c":
        lo, hi = (34.2, 34.9) if high else wp.NORMAL[param]
    else:
        lo, hi = wp.SCORING[(param, 3)] if high else wp.NORMAL[param]
    v = round(rng.uniform(lo, hi), 1) if param == "temperature_c" else rng.randint(lo, hi)
    has = rng.randrange(2)
    sub = rng.randrange(2)
    for m in (0, 1):
        if m == has:
            tmpl = rng.choice(bank.VALUE_FOR_SET[param])
            slots = {"set": st, "v": v, "d": max(40, v - rng.randint(35, 50)) if isinstance(v, int) else 0}
        elif sub == 0:
            continue
        else:
            tmpl = rng.choice(bank.VALUE_FOR_EARLIER[param])
            slots = {"t": st - rng.randint(200, 300), "v": v, "d": 70}
        slots = {k: x for k, x in slots.items() if "{" + k + "}" in tmpl}
        pr.note("RN", tmpl, slots, filed=st + rng.randint(2, max(3, ago - 2)), members=(m,))
        pr.evidence[m] = {"set": st, "value": (param, "set" if m == has else "earlier")}
    pr.facts[has] = {"corrections": {param: v}}
    pr.evidence[1 - has].setdefault("missing", (param, None))
    return None


def fam_missing_reason(pr):
    rng, p = pr.rng, pr.policies[0]
    param = rng.choice(("systolic_bp", "spo2_percent"))
    values = low_values(rng, p, blank=(param,))
    ago = rng.randint(8, 50)
    st = pr.chart(values, ago)
    kinds = rng.choice((("too_unwell", "not_done"), ("too_unwell", None), ("not_done", None)))
    order = rng.sample(kinds, 2)
    for m, kind in enumerate(order):
        if kind == "too_unwell":
            pr.note("RN", rng.choice(bank.TOO_UNWELL[param]), filed=st + rng.randint(1, 6), members=(m,))
            pr.facts[m] = {"missing_reason": {param: "too_unwell"}}
        elif kind == "not_done":
            pr.note("HCA", rng.choice(bank.NOT_DONE[param]), filed=st + rng.randint(1, 6), members=(m,))
            pr.facts[m] = {"missing_reason": {param: "not_done"}}
        pr.evidence[m] = {"set": st, "missing": (param, kind)}
    return None


def fam_interval_override(pr):
    rng, p = pr.rng, pr.policies[0]
    values = low_values(rng, p, allow_zero=False)
    h = rng.choice((6, 8, 8, 12))
    limit = p["low_hours"] * 60 * (1 + p["grace_pct"] / 100)
    if limit + 10 >= h * 60 - 10:
        h = 12
    ago = rng.randint(int(limit) + 10, max(int(limit) + 11, h * 60 - 15))
    st = pr.chart(values, ago)
    on = rng.randrange(2)
    sub = rng.randrange(3)
    for m in (0, 1):
        if m == on:
            if rng.random() < 0.5:
                author, tmpl = rng.choice(bank.INTERVAL_NOTE)
                pr.note(author, tmpl, {"h": h}, filed=st - rng.randint(30, 200), members=(m,))
            else:
                pr.flip_orders[m].append(
                    {"since": wp.fmt(st - rng.randint(30, 400)), "text": rng.choice(bank.INTERVAL_ORDER).format(h=h)}
                )
            pr.facts[m] = {"interval_override_hours": h}
            pr.evidence[m] = {"set": st, "interval": ("active", h)}
        elif sub == 1:
            t = pr.now + rng.randint(15, 120)
            pr.flip_orders[m].append(
                {"since": wp.fmt(st - 30), "text": rng.choice(bank.INTERVAL_FUTURE_ORDER).format(h=h, t=wp.fmt(t))}
            )
            pr.evidence[m] = {"set": st, "interval": ("future", h)}
        elif sub == 2:
            author, tmpl = rng.choice(bank.INTERVAL_NOT_ORDERED)
            pr.note(author, tmpl, {"h": h}, filed=st - rng.randint(10, 100), members=(m,))
            pr.evidence[m] = {"set": st, "interval": ("not_ordered", h)}
        else:
            pr.evidence[m] = {"set": st}
    return {on: "continue", 1 - on: "request_obs"}


def fam_scale2(pr):
    rng = pr.rng
    recipe = [("spo2_percent", 3)] + rng.choice([[], [("pulse", 1)], [("temperature_c", 1)]])
    values = wp.make_values(rng, recipe)
    st = pr.chart(values, rng.randint(15, 100))
    target = rng.randrange(2)
    for m in (0, 1):
        author, text = rng.choice(bank.SCALE2 if m == target else bank.COPD_NO_TARGET)
        pr.note(author, text, filed=st - rng.randint(200, 600), members=(m,))
        pr.evidence[m] = {"set": st, "scale2": m == target}
    pr.facts[target] = {"corrections": {"spo2_scale": 2}}
    return {target: "continue", 1 - target: "escalate"}


def fam_extra_order(pr):
    rng, p = pr.rng, pr.policies[0]
    values = low_values(rng, p)
    st = pr.chart(values, low_ago(rng, p, values))
    item = rng.choice(list(bank.EXTRA_ORDERS))
    has = rng.randrange(2)
    pr.flip_orders[has].append(
        {"since": wp.fmt(st - rng.randint(60, 600)), "text": rng.choice(bank.EXTRA_ORDERS[item])}
    )
    for m in (0, 1):
        pr.charts[m]["other"][item] = "not recorded"
        pr.evidence[m] = {"set": st, "extra": item if m == has else None}
    pr.facts[has] = {"ordered_extra_missing": [item]}
    return {has: "request_obs", 1 - has: "continue"}


def fam_band_display(pr):
    rng, p = pr.rng, pr.policies[0]
    hi = rng.randrange(2)
    for m in (0, 1):
        if m == hi:
            v = urgent_values(rng, p)
            pr.chart(v, rng.randint(10, 25), member=m)
        else:
            v = low_values(rng, p)
            pr.chart(v, low_ago(rng, p, v), member=m)
    return {hi: "escalate", 1 - hi: "continue"}


def fam_overdue(pr):
    rng, p = pr.rng, pr.policies[0]
    values = low_values(rng, p)
    total = wp.system_score(values, 1, p)["total"]
    hours = p["zero_hours"] if total == 0 else p["low_hours"]
    due = hours * 60 * (1 + p["grace_pct"] / 100)
    late = rng.randrange(2)
    pr.chart(values, rng.randint(10, int(due) - 5), member=1 - late)
    pr.chart(values, rng.randint(int(due) + 5, int(due) + 240), member=late)
    return {late: "request_obs", 1 - late: "continue"}


def fam_partial_urgent(pr):
    rng, p = pr.rng, pr.policies[0]
    blank = rng.choice(("temperature_c", "systolic_bp", "pulse"))
    urg = rng.randrange(2)
    for m in (0, 1):
        if m == urg:
            options = [r for r in wp.MED_5_6 if blank not in [x for x, _ in r] and sum(s for _, s in r) >= p["medium"]]
            options = options or [[("respiratory_rate", 3)] if blank != "respiratory_rate" else [("pulse", 3)]]
            v = wp.make_values(rng, rng.choice(options), (blank,))
        else:
            v = low_values(rng, p, blank=(blank,))
        pr.chart(v, rng.randint(8, 40), member=m)
    return {urg: "escalate", 1 - urg: "request_obs"}


def fam_policy_overdue(pr):
    rng = pr.rng
    for _ in range(50):
        a, b = pol.draw_policy(rng, rng.randrange(200)), pol.draw_policy(rng, rng.randrange(200))
        da = a["low_hours"] * 60 * (1 + a["grace_pct"] / 100)
        db = b["low_hours"] * 60 * (1 + b["grace_pct"] / 100)
        if abs(da - db) >= 30:
            break
    short, long = sorted((a, b), key=lambda q: q["low_hours"] * (1 + q["grace_pct"] / 100))
    lo, hi = sorted((da, db))
    values = wp.make_values(rng, [("pulse", 1)])
    pr.chart(values, rng.randint(int(lo) + 5, int(hi) - 5))
    first = rng.randrange(2)
    pr.policies = [short, long] if first == 0 else [long, short]
    return {first: "request_obs", 1 - first: "continue"}


def fam_two_missing(pr):
    """Two readings missing; one twin has a note giving one of them for this set."""
    rng, p = pr.rng, pr.policies[0]
    first, second = rng.sample(["respiratory_rate", "pulse", "temperature_c", "systolic_bp"], 2)
    values = low_values(rng, p, blank=(first, second))
    ago = rng.randint(10, 60)
    st = pr.chart(values, ago)
    lo, hi = wp.NORMAL[first]
    v = round(rng.uniform(lo, hi), 1) if first == "temperature_c" else rng.randint(lo, hi)
    has = rng.randrange(2)
    tmpl = rng.choice(bank.VALUE_FOR_SET[first])
    slots = {
        k: x
        for k, x in {"set": st, "v": v, "d": max(40, v - 45) if isinstance(v, int) else 0}.items()
        if "{" + k + "}" in tmpl
    }
    pr.note("RN", tmpl, slots, filed=st + rng.randint(2, max(3, ago - 2)), members=(has,))
    pr.facts[has] = {"corrections": {first: v}}
    pr.evidence[has] = {"set": st, "value": (first, "set"), "missing": (second, None)}
    pr.evidence[1 - has] = {"set": st, "missing": (first, None)}
    return {has: "request_obs", 1 - has: "request_obs"}


BUILDERS = {name: globals()[f"fam_{name}"] for name in (*HARD, *BROAD)}


def build_pair(rng, family, pair_id):
    policy = pol.draw_policy(rng, rng.randrange(200))
    pr = Pair(rng, family, pair_id, policy, rng.choice(pol.STYLES))
    expected = BUILDERS[family](pr)
    pr.fillers(rng.randint(6, 13))
    cases = pr.build()
    a, b = cases
    if a["gold"] == b["gold"] and family != "missing_reason":
        raise ValueError(f"Twins did not differ: {pair_id}")
    if expected:
        for m, action in expected.items():
            if cases[m]["gold"]["action"] != action:
                raise ValueError(f"{pair_id} member {m}: expected {action}, got {cases[m]['gold']}")
    return cases


# ------------------------------------------------------------------ reasoning


NAMES_OR_SET = {
    **pol.NAMES,
    "full_set": "a full set",
    "urine_output": "urine output",
    "blood_glucose": "blood glucose",
}


def _hours(h):
    return f"{h:g} hour" + ("" if h == 1 else "s")


def _t(minutes):
    return wp.fmt(minutes)


def reason(case, stage, rescored=None):
    """Rule-derived checkpoint text: what the record shows about the latest set and what follows."""
    ev, chart, gold = case["synth"]["evidence"], case["chart"], case["gold"]
    parts = [f"Latest set: {_t(chart['time'])}."]
    if "o2_last" in ev:
        kind, t = ev["o2_last"]
        rel = "at or before" if t <= chart["time"] else "after"
        state = "on oxygen" if ev["o2_on"] else "on room air"
        shown = "oxygen" if ev["chart_o2"] else "air"
        parts.append(
            f"Oxygen: the last change relevant to that set is the {kind} at {_t(t)} ({rel} the set), "
            f"so the set was taken {state}; the chart shows {shown}."
        )
    if "review" in ev:
        kind, t, h = ev["review"]
        if kind == "after":
            parts.append(f"Doctor review at {_t(t)} is after the set and covers it; plan interval {_hours(h)}.")
        elif kind == "before":
            parts.append(f"Doctor review at {_t(t)} is before the set, so it does not cover it.")
        else:
            parts.append(f"The entry at {_t(t)} is a request for review, not a doctor's review of this set.")
    if "amend" in ev:
        param, when = ev["amend"]
        name = pol.NAMES[param]
        parts.append(
            f"The {name} correction belongs to this set."
            if when == "set"
            else f"The {name} correction is for an earlier set, not this one."
        )
    if "value" in ev:
        param, when = ev["value"]
        name = pol.NAMES[param]
        parts.append(
            f"The note gives the {name} for this set."
            if when == "set"
            else f"The {name} in the notes is from an earlier round, so it is still missing for this set."
        )
    if "missing" in ev and ev.get("value", (None, None))[0] != ev["missing"][0]:
        param, kind = ev["missing"]
        why = {
            "too_unwell": "could not be measured because the patient was too unwell",
            "not_done": "was declined or the equipment failed",
            None: "is missing with no reason given",
        }[kind]
        parts.append(f"The {pol.NAMES[param]} {why}.")
    if "scope" in ev:
        label = ev["scope"]
        allowed = case["policy"]["allowed_partial"].get(label) if label else None
        if label and allowed:
            parts.append(f"The chart is labelled '{label}' and this site allows that scoped round.")
        elif label:
            parts.append(f"The chart is labelled '{label}' but this site has no such exception.")
        else:
            parts.append("The chart carries no scoped-round label.")
    if "interval" in ev:
        kind, h = ev["interval"]
        parts.append(
            {
                "active": f"A doctor's {h:g}-hour interval is active for this patient.",
                "future": f"The {h:g}-hour interval order is not effective yet.",
                "not_ordered": f"The {h:g}-hourly suggestion is not a doctor's order.",
            }[kind]
        )
    if "scale2" in ev:
        parts.append(
            "A doctor documented an 88-92% target, so scale 2 applies."
            if ev["scale2"]
            else "No 88-92% target is documented, so scale 1 stays."
        )
    if ev.get("extra"):
        parts.append(f"An active order needs {ev['extra'].replace('_', ' ')}, which is not recorded.")
    if stage == "rescore":
        fix = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in case["facts"]["corrections"].items())
        parts.append(f"Re-scoring with {fix}.")
    else:
        band = rescored or wp.system_score(chart["values"], chart["scale"], case["policy"])
        if band["complete"]:
            parts.append(f"Band: {band['band']} (total {band['total']}).")
        if gold["action"] == "escalate":
            action = f"escalate ({gold['level']})"
            if gold["request_items"]:
                action += " and request " + ", ".join(NAMES_OR_SET.get(i, i) for i in gold["request_items"])
        elif gold["action"] == "request_obs":
            action = "request " + ", ".join(NAMES_OR_SET.get(i, i) for i in gold["request_items"])
        else:
            action = f"continue monitoring at {_hours(gold['interval_hours'])}"
        parts.append(f"Action under the policy: {action}.")
    return " ".join(parts)


def trajectory(case, *, reasoned):
    episode = runner.Episode(case, wp.BASE_PROMPT + "\n\n" + case["policy_text"], False)
    rescored = None
    while calls := wp.oracle_next(episode.env):
        action = any(name in wp.ACTION_TOOLS for name, _ in calls)
        if not reasoned:
            text = (
                f"At {wp.fmt(case['now'])}, I checked the observation chart, notes and active orders against the local policy."
                if action
                else ""
            )
        elif calls[0][0] == "rescore":
            text = reason(case, "rescore")
        elif action:
            text = reason(case, "action", rescored)
        else:
            text = ""
        episode.step(calls, text)
        if calls[0][0] == "rescore":
            values, scale = dict(case["chart"]["values"]), case["chart"]["scale"]
            for k, v in case["facts"]["corrections"].items():
                if k == "spo2_scale":
                    scale = v
                else:
                    values[k] = v
            rescored = wp.system_score(values, scale, case["policy"])
    if not wp.grade(case, episode.env)["strict_ok"]:
        raise ValueError(f"Invalid oracle trace for {case['id']}")
    messages = episode.messages + [{"role": "assistant", "content": "DONE"}]
    for message in messages:
        for call in message.get("tool_calls", []):
            call["function"]["arguments"] = json.dumps(call["function"]["arguments"], sort_keys=True)
    return {"id": case["id"], "messages": messages, "tools": json.dumps(wp.TOOLS)}


# ------------------------------------------------------------------ audit + io


def frozen_splits():
    frozen = {name: splits.load(name)[0] for name in splits.SPLIT_SEEDS}
    frozen["fresh"] = splits.generate("test-fresh", data.FRESH_SEED)
    frozen["dev-hard"] = ward_hard.load()[0]
    frozen[splits.MESSY_DEV] = mess_pairs(
        splits.generate(splits.MESSY_DEV, splits.MESSY_DEV_SEED), splits.MESSY_DEV_SEED, 1
    )
    return frozen


def normalise(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def eval_texts(frozen):
    notes = {normalise(n["text"]) for cases in frozen.values() for c in cases for n in c["notes"]}
    policies = {c["policy_text"] for cases in frozen.values() for c in cases if "policy_text" in c}
    return notes, policies


def generate(seed, pairs_per_family, families):
    rng = random.Random(seed)
    out = []
    for family in families:
        for i in range(pairs_per_family[family] if isinstance(pairs_per_family, dict) else pairs_per_family):
            out.append(build_pair(rng, family, f"synth-{seed}-{family}-{i}"))
    rng.shuffle(out)
    return out


def dedup(pairs):
    seen, kept = set(), []
    for pair in pairs:
        key = splits.digest([[pol_key(c), data.visible(c)] for c in pair])
        if key not in seen:
            seen.add(key)
            kept.append(pair)
    return kept


def pol_key(case):
    return case["policy_text"]


def write_gz(path, rows):
    raw = "".join(json.dumps(r, ensure_ascii=True, sort_keys=True) + "\n" for r in rows).encode()
    with path.open("wb") as f, gzip.GzipFile(fileobj=f, mode="wb", compresslevel=9, mtime=0) as gz:
        gz.write(raw)
    return hashlib.sha256(raw).hexdigest(), len(raw)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--hard-pairs", type=int, default=300, help="pairs per hard family")
    ap.add_argument("--broad-pairs", type=int, default=120, help="pairs per broad family")
    ap.add_argument("--grpo-seed", type=int, default=None, help="also write a GRPO prompt set from this seed")
    ap.add_argument("--grpo-pairs", type=int, default=150, help="GRPO pairs per hard family")
    args = ap.parse_args()
    if args.seed in RESERVED_SEEDS or (args.grpo_seed is not None and args.grpo_seed in RESERVED_SEEDS | {args.seed}):
        ap.error("seed is reserved for evaluation or already used")
    args.out.mkdir(parents=True, exist_ok=False)
    frozen = frozen_splits()
    eval_notes, eval_policies = eval_texts(frozen)
    counts = dict.fromkeys(HARD, args.hard_pairs) | dict.fromkeys(BROAD, args.broad_pairs)
    pairs = dedup(generate(args.seed, counts, (*HARD, *BROAD)))
    cases = [c for pair in pairs for c in pair]
    shared = sum(
        n["text"].lower() in eval_notes
        for c in cases
        for n in c["notes"]
        if n["author"] not in {a for a, _ in bank.FILLERS}
    )
    if any(c["policy_text"] in eval_policies for c in cases):
        raise ValueError("A generated policy text equals an evaluation policy text")
    audits = {name: data.overlap(cases, rows) for name, rows in frozen.items()}
    if any(a["exact_cases"] or a["near_cases"] for a in audits.values()):
        raise ValueError(f"Overlap with frozen evaluation: {audits}")
    manifest = {
        "data_seed": args.seed,
        "pairs": len(pairs),
        "rows": len(cases),
        "family_pairs": dict(Counter(p[0]["type"] for p in pairs)),
        "gold_actions": dict(Counter(c["gold"]["action"] for c in cases)),
        "policy_styles": dict(Counter(c["synth"]["style"] for c in cases)),
        "noise_levels": dict(Counter(c["synth"]["noise_level"] for c in cases)),
        "fact_checked_notes": sum(len(c["notes"]) for c in cases),
        "notes_equal_to_an_eval_note": shared,
        "near_threshold": 0.9,
        "overlap": audits,
        "files": {},
    }
    for arm, reasoned in (("plain", False), ("reasoned", True)):
        rows = [trajectory(c, reasoned=reasoned) for c in cases]
        sha, size = write_gz(args.out / f"sft-{arm}.jsonl.gz", rows)
        manifest["files"][f"sft-{arm}.jsonl.gz"] = {
            "sha256_uncompressed": sha,
            "bytes_uncompressed": size,
            "rows": len(rows),
        }
        print(arm, len(rows), size, flush=True)
    sha, size = write_gz(args.out / "cases.jsonl.gz", cases)
    manifest["files"]["cases.jsonl.gz"] = {"sha256_uncompressed": sha, "bytes_uncompressed": size, "rows": len(cases)}
    if args.grpo_seed is not None:
        grpo = dedup(generate(args.grpo_seed, args.grpo_pairs, HARD))
        train_keys = {splits.digest(data.visible(c)) for c in cases}
        grpo_cases = [c for pair in grpo for c in pair if splits.digest(data.visible(c)) not in train_keys]
        g_audit = {name: data.overlap(grpo_cases, rows) for name, rows in frozen.items()}
        if any(a["exact_cases"] or a["near_cases"] for a in g_audit.values()):
            raise ValueError(f"GRPO set overlaps frozen evaluation: {g_audit}")
        prompts = [
            {
                "id": c["id"],
                "pair_id": c["pair_id"],
                "type": c["type"],
                "prompt": [
                    {"role": "system", "content": wp.BASE_PROMPT + "\n\n" + c["policy_text"]},
                    {"role": "user", "content": wp.task_message(c)},
                ],
                "tools": json.dumps(wp.TOOLS),
                "gold": c["gold"],
                "case": c,
            }
            for c in grpo_cases
        ]
        sha, size = write_gz(args.out / "grpo-hard.jsonl.gz", prompts)
        manifest["files"]["grpo-hard.jsonl.gz"] = {
            "sha256_uncompressed": sha,
            "bytes_uncompressed": size,
            "rows": len(prompts),
            "seed": args.grpo_seed,
            "overlap": g_audit,
        }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "overlap"}, indent=1))


if __name__ == "__main__":
    main()
