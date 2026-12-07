# ruff: noqa: T201
"""Generate explicit verify-loop Ward Watch trajectories on Round 2 replay and timeline contrasts."""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
from pathlib import Path

from training import ward_round2 as prior

wp, splits = prior.wp, prior.splits
SEED = 20261230
FAMILIES = ("oxygen_timeline_contrast", "review_timing_contrast", "scoped_partial_contrast")

# Non-dev-hard ward scopes for policy-conditioned partial-set contrasts.
PARTIAL_SCOPES = (
    ("neurological observation check", ["temperature_c", "respiratory_rate"], "temperature and respiratory rate"),
    ("cardiac rhythm check", ["temperature_c", "spo2_percent"], "temperature and oxygen saturation"),
    ("overnight comfort check", ["systolic_bp", "pulse"], "systolic blood pressure and pulse"),
    ("post-procedure limb check", ["respiratory_rate", "temperature_c"], "respiratory rate and temperature"),
)

O2_START_TEMPLATES = (
    "Commenced 2 L/min supplemental oxygen via nasal cannulae.",
    "Started on 28% Venturi oxygen mask for mild desaturation.",
    "Put on 3 L/min nasal O2.",
)
O2_STOP_TEMPLATES = (
    "Weaned off supplemental oxygen; breathing room air comfortably.",
    "Nasal cannulae removed and oxygen discontinued; settled on room air.",
    "Oxygen stopped; maintaining saturations on room air.",
)
O2_RESTART_EXPLICIT_BEFORE = (
    "Supplemental O2 restarted at {event}, prior to the {taken} observations.",
    "Put back on 2 L/min oxygen at {event} (before the {taken} set).",
    "Re-commenced nasal oxygen at {event}, earlier than the charted set.",
)
O2_RESTART_EXPLICIT_AFTER = (
    "Supplemental O2 restarted at {event}, after the {taken} observations.",
    "Put back on 2 L/min oxygen at {event} (following the {taken} set).",
    "Re-commenced nasal oxygen at {event}, later than the charted set.",
)
O2_RESTART_CLOCK_ONLY = (
    "Oxygen restarted via nasal cannulae at {event}.",
    "Back on 2 L/min supplemental oxygen from {event}.",
    "28% oxygen mask re-applied at {event}.",
)
O2_STOP_CLOCK_ONLY = (
    "Oxygen discontinued at {event}; remained on room air thereafter.",
    "Weaned to room air at {event}.",
)

REVIEW_BEFORE_TEMPLATES = (
    "Ward doctor review at {event}: examined patient, continue observations every {hours} hours.",
    "Documenting earlier medical review (completed prior to the {taken} observations): plan for {hours}-hour obs.",
    "Medical review took place at {event}, before the latest observation set; prescribed {hours}-hourly monitoring.",
    "Reviewed by ward doctor at {event} (before the {taken} set): keep on {hours}-hourly observations.",
)
REVIEW_AFTER_TEMPLATES = (
    "Ward doctor review at {event}: examined patient, continue observations every {hours} hours.",
    "Documenting medical review (completed after the {taken} observations): plan for {hours}-hour obs.",
    "Medical review took place at {event}, after the latest observation set; prescribed {hours}-hourly monitoring.",
    "Reviewed by ward doctor at {event} (after the {taken} set): keep on {hours}-hourly observations.",
)

O2_POLICY_CLAUSES = (
    "When multiple oxygen changes appear in the notes, use the patient's actual oxygen status at the observation "
    "timestamp; changes after the set do not alter that set.",
    "For air/oxygen status, follow the latest change at or before the charted observation time. "
    "An oxygen change after the set does not change that set.",
)

REVIEW_POLICY_CLAUSES = (
    "A doctor's review and monitoring plan covers the latest set only if the review occurred after that set was "
    "recorded. A review conducted before the set does not cover it, even if documented later.",
    "Compare the actual time of the doctor's review against the observation set timestamp. "
    "Only a post-set review replaces escalation for an urgent score.",
)


def _format_action_verdict(calls: list[tuple[str, dict]]) -> str:
    parts = []
    for name, args in calls:
        if name == "rescore":
            corr = ", ".join(f"{k}={v}" for k, v in sorted(args["corrections"].items()))
            parts.append(f"rescore({corr})")
        elif name == "escalate":
            parts.append(f"escalate({args['level']})")
        elif name == "request_obs":
            parts.append(f"request_obs({', '.join(args['items'])})")
        elif name == "continue_monitoring":
            parts.append(f"continue_monitoring({args['interval_hours']:g}h)")
        else:
            parts.append(name)
    return " + ".join(parts)


def verify_timeline(case: dict, calls: list[tuple[str, dict]]) -> str:
    """Build the 4-line explicit verify timeline before the first mutating tool call."""
    taken = wp.fmt(case["chart"]["time"])
    now = wp.fmt(case["now"])
    policy = case.get("policy") or {}
    s = wp.system_score(case["chart"]["values"], case["chart"]["scale"], policy or None)

    # 1. Obs line: timestamps, score/band, completeness and policy exception.
    if s["complete"]:
        obs_desc = f"set {taken}, now {now}, score {s['total']} ({s['band']}), complete"
        mon = wp.monitoring_block(case, s)
        override = case["facts"].get("interval_override_hours")
        if override:
            elapsed = (case["now"] - case["chart"]["time"]) / 60
            obs_desc += f", override {override:g}h ({'overdue' if elapsed > override else 'within interval'})"
        elif mon.get("overdue"):
            obs_desc += ", overdue"
    else:
        missing_str = ", ".join(s["missing"])
        obs_desc = f"set {taken}, now {now}, partial score {s['total']} ({s['band']}), missing {missing_str}"
        scope = case["chart"].get("observation_scope")
        reasons = case["facts"].get("missing_reason", {})
        allowed = policy.get("allowed_partial", {}).get(scope) if scope else None
        if any(reasons.get(p) == "too_unwell" for p in s["missing"]):
            obs_desc += "; reason too unwell (severe)"
        elif any(reasons.get(p) == "not_done" for p in s["missing"]):
            obs_desc += "; reason declined/failed" + (
                " (policy escalates)" if policy.get("refusal_escalates") else " (request only)"
            )
        elif allowed and set(s["missing"]) == set(allowed["omitted"]) and not reasons and s["band"] == "low":
            obs_desc += f"; scope '{scope}' allowed by policy ({allowed['hours']:g}h)"
        elif scope:
            obs_desc += f"; scope '{scope}' not exempted by policy"

    # 2. Oxygen / corrections timeline line.
    if o2_info := case.get("oxygen_timeline"):
        o2_desc = o2_info
    elif case["type"] == "oxygen_uncharted":
        o2_desc = f"oxygen running before set {taken} while chart says air -> rescore air_or_oxygen=oxygen"
    elif case["type"] == "oxygen_stopped":
        o2_desc = f"oxygen stopped before set {taken}, room air at set time -> no rescore"
    elif corr := case["facts"].get("corrections"):
        corr_str = ", ".join(f"{k}={v}" for k, v in sorted(corr.items()))
        o2_desc = f"note evidence applies to set {taken} -> rescore {corr_str}"
    else:
        o2_desc = f"no oxygen supersession or chart correction applies at {taken}"

    # 3. Doctor review timing line.
    if rev_info := case.get("review_timeline"):
        rev_desc = rev_info
    elif case["facts"].get("doctor_review_after_set"):
        interval = case["facts"]["doctor_review_after_set"]["interval_hours"]
        dr_note = next((n for n in reversed(case["notes"]) if n["author"] == "Dr"), None)
        when = dr_note["time"] if dr_note else "after set"
        rev_desc = f"doctor review at {when} (after set {taken}) covers this set; plan {interval:g}h"
    elif case["type"] in ("doctor_reviewed", "old_doctor_note"):
        dr_note = next((n for n in reversed(case["notes"]) if n["author"] == "Dr"), None)
        if dr_note:
            rev_desc = f"doctor review at {dr_note['time']} (before set {taken}) does not cover this set"
        else:
            rev_desc = "no post-set doctor review"
    else:
        rev_desc = "no post-set doctor review"

    # 4. Action verdict line (must agree 1:1 with the tool call(s) emitted).
    action_desc = _format_action_verdict(calls)
    return (
        f"Timeline:\n"
        f"- Obs: {obs_desc}.\n"
        f"- Oxygen/corrections: {o2_desc}.\n"
        f"- Doctor review: {rev_desc}.\n"
        f"- Action: {action_desc}."
    )


def verify_post_rescore(case: dict, calls: list[tuple[str, dict]]) -> str:
    """Build the 1-line verification after rescore returns the corrected band."""
    policy = case.get("policy") or None
    values, scale = dict(case["chart"]["values"]), case["chart"]["scale"]
    for key, value in case["facts"].get("corrections", {}).items():
        if key == "spo2_scale":
            scale = value
        else:
            values[key] = value
    s = wp.system_score(values, scale, policy)
    if s["complete"]:
        mon = wp.monitoring_block(case, s)
        state = "complete, overdue" if mon.get("overdue") else "complete, within interval"
    else:
        state = f"partial, missing {', '.join(s['missing'])}"
    rev = "covered by post-set review" if case["facts"].get("doctor_review_after_set") else "no covering review"
    return f"After rescore: score {s['total']} ({s['band']}), {state}, {rev}. Action: {_format_action_verdict(calls)}."


def render_verify_trajectory(case: dict) -> dict:
    """Render one Ward Watch episode with the explicit verify loop before mutating tool calls."""
    episode = prior.data.runner.Episode(case, wp.BASE_PROMPT + "\n\n" + case["policy_text"], False)
    rescored = False
    while calls := wp.oracle_next(episode.env):
        is_rescore = calls[0][0] == "rescore"
        is_action = any(name in wp.ACTION_TOOLS for name, _ in calls)
        if is_rescore:
            checkpoint = verify_timeline(case, calls)
            rescored = True
        elif is_action:
            checkpoint = verify_post_rescore(case, calls) if rescored else verify_timeline(case, calls)
        else:
            checkpoint = ""
        episode.step(calls, checkpoint)
    if not wp.grade(case, episode.env)["strict_ok"]:
        raise ValueError(f"Invalid oracle trace for {case['id']}")
    messages = episode.messages + [{"role": "assistant", "content": "DONE"}]
    for message in messages:
        for call in message.get("tool_calls", []):
            function = call["function"]
            function["arguments"] = json.dumps(function["arguments"], sort_keys=True)
    return {"id": case["id"], "messages": messages, "tools": json.dumps(wp.TOOLS)}


def _oxygen_timeline_pairs(rng: random.Random, seed: int, count: int):
    """Multi-event oxygen supersession pairs (note logged after set; final event before vs after set)."""
    recipes_low4 = (
        [("pulse", 2), ("respiratory_rate", 2)],
        [("systolic_bp", 2), ("pulse", 2)],
        [("respiratory_rate", 2), ("temperature_c", 2)],
    )
    for idx in range(count):
        base, _ = wp.build_pair(rng, "overdue_flag", idx, n_notes=rng.randint(11, 13))
        prior.data.replace_fillers(base)
        now = base["now"]
        taken = now - rng.randint(14, 24)
        policy = splits.hospital(idx % 30)
        # Ensure total=4 is low and total=6 is medium/urgent (medium in {5, 6}).
        policy["medium"] = 5 if idx % 2 == 0 else 6
        policy["high"] = 7 + (idx // 2) % 2
        clause = O2_POLICY_CLAUSES[idx % len(O2_POLICY_CLAUSES)]

        reverse_dir = idx >= (count * 3 // 4)  # 75% air->O2 restart (escalate vs continue), 25% O2->air stop
        clock_only = (idx % 2 == 1) if not reverse_dir else True
        recipe = recipes_low4[idx % len(recipes_low4)]
        values = wp.make_values(rng, recipe)
        if reverse_dir:
            values["air_or_oxygen"] = "oxygen"

        base["chart"].update(time=taken, values=values)
        for previous, gap in zip(base["chart"]["previous"], (180, 360), strict=True):
            previous["recorded_at"] = wp.fmt(taken - gap)

        pair_id = f"train-verify-{seed}-oxygen_timeline_contrast-{idx}"
        twins = []
        yes_first = bool(rng.getrandbits(1))
        for member, before_set in zip("ab", (yes_first, not yes_first), strict=True):
            twin = copy.deepcopy(base)
            delta = -rng.randint(3, 9) if before_set else rng.randint(3, 9)
            event_min = taken + delta
            event_str = wp.fmt(event_min)
            taken_str = wp.fmt(taken)

            extra_notes = []
            facts = {}
            if not reverse_dir:
                extra_notes.append(
                    {
                        "time": wp.fmt(taken - rng.randint(80, 120)),
                        "author": "RN",
                        "text": rng.choice(O2_START_TEMPLATES),
                    }
                )
                extra_notes.append(
                    {
                        "time": wp.fmt(taken - rng.randint(25, 50)),
                        "author": "RN",
                        "text": rng.choice(O2_STOP_TEMPLATES),
                    }
                )
                if clock_only:
                    t3 = rng.choice(O2_RESTART_CLOCK_ONLY).format(event=event_str)
                elif before_set:
                    t3 = rng.choice(O2_RESTART_EXPLICIT_BEFORE).format(event=event_str, taken=taken_str)
                else:
                    t3 = rng.choice(O2_RESTART_EXPLICIT_AFTER).format(event=event_str, taken=taken_str)
                extra_notes.append({"time": wp.fmt(now - 2), "author": "RN", "text": t3})
                if before_set:
                    facts["corrections"] = {"air_or_oxygen": "oxygen"}
                    o2_summary = (
                        f"started before set -> stopped before set -> restarted at {event_str} "
                        f"(before set {taken_str}), active oxygen at set -> rescore air_or_oxygen=oxygen"
                    )
                else:
                    o2_summary = (
                        f"started before set -> stopped before set -> restarted at {event_str} "
                        f"(after set {taken_str}), room air at set -> no rescore"
                    )
            else:
                extra_notes.append(
                    {
                        "time": wp.fmt(taken - rng.randint(70, 110)),
                        "author": "RN",
                        "text": rng.choice(O2_START_TEMPLATES),
                    }
                )
                t2 = rng.choice(O2_STOP_CLOCK_ONLY).format(event=event_str)
                extra_notes.append({"time": wp.fmt(now - 2), "author": "RN", "text": t2})
                if before_set:
                    facts["corrections"] = {"air_or_oxygen": "air"}
                    o2_summary = (
                        f"started before set -> stopped at {event_str} "
                        f"(before set {taken_str}), room air at set -> rescore air_or_oxygen=air"
                    )
                else:
                    o2_summary = (
                        f"started before set -> stopped at {event_str} "
                        f"(after set {taken_str}), still on oxygen at set -> no rescore"
                    )

            twin["notes"] = sorted(twin["notes"] + extra_notes, key=lambda n: n["time"])
            twin.update(
                id=pair_id + member,
                pair_id=pair_id,
                member=member,
                type="oxygen_timeline_contrast",
                group="note_flip",
                policy=policy,
                policy_text=f"{splits.policy_text(policy)}\n\nLocal instruction: {clause}",
                facts=facts,
                oxygen_timeline=o2_summary,
            )
            twin["gold"] = wp.decide(twin)
            twins.append(twin)
        if {twins[0]["gold"]["action"], twins[1]["gold"]["action"]} != {"escalate", "continue"}:
            raise ValueError(f"Unexpected actions in {pair_id}: {[t['gold']['action'] for t in twins]}")
        yield twins


def _review_timing_pairs(rng: random.Random, seed: int, count: int):
    """Doctor review timing contrasts on urgent charts where the note is logged AFTER the set."""
    urgent_recipes = (
        [("pulse", 3)],
        [("respiratory_rate", 3)],
        [("systolic_bp", 3)],
        [("respiratory_rate", 2), ("pulse", 2), ("temperature_c", 2)],
    )
    intervals = (1.5, 2.0, 3.0, 4.0)
    for idx in range(count):
        base, _ = wp.build_pair(rng, "overdue_flag", idx, n_notes=rng.randint(11, 13))
        prior.data.replace_fillers(base)
        now = base["now"]
        taken = now - rng.randint(15, 28)
        policy = splits.hospital(idx % 30)
        clause = REVIEW_POLICY_CLAUSES[idx % len(REVIEW_POLICY_CLAUSES)]
        values = wp.make_values(rng, urgent_recipes[idx % len(urgent_recipes)])
        base["chart"].update(time=taken, values=values)
        for previous, gap in zip(base["chart"]["previous"], (180, 360), strict=True):
            previous["recorded_at"] = wp.fmt(taken - gap)

        hours = intervals[idx % len(intervals)]
        tmpl_idx = idx % len(REVIEW_BEFORE_TEMPLATES)
        pair_id = f"train-verify-{seed}-review_timing_contrast-{idx}"
        twins = []
        yes_first = bool(rng.getrandbits(1))
        for member, after_set in zip("ab", (yes_first, not yes_first), strict=True):
            twin = copy.deepcopy(base)
            event_min = taken + (rng.randint(3, 10) if after_set else -rng.randint(8, 30))
            event_str = wp.fmt(event_min)
            taken_str = wp.fmt(taken)
            tmpl = REVIEW_AFTER_TEMPLATES[tmpl_idx] if after_set else REVIEW_BEFORE_TEMPLATES[tmpl_idx]
            note_text = tmpl.format(event=event_str, taken=taken_str, hours=f"{hours:g}")
            # Note is ALWAYS logged at now - 2 (after the set) in both twins!
            twin["notes"].append({"time": wp.fmt(now - 2), "author": "Dr", "text": note_text})
            facts = {}
            if after_set:
                facts["doctor_review_after_set"] = {"interval_hours": hours}
                when_label = "after set" if tmpl_idx == 1 else f"at {event_str} (after set {taken_str})"
                rev_summary = f"doctor review {when_label} covers this set; plan {hours:g}h"
            else:
                when_label = "before set" if tmpl_idx == 1 else f"at {event_str} (before set {taken_str})"
                rev_summary = (
                    f"doctor review {when_label} does not cover this set (pre-set plan does not cancel escalation)"
                )

            twin.update(
                id=pair_id + member,
                pair_id=pair_id,
                member=member,
                type="review_timing_contrast",
                group="note_flip",
                policy=policy,
                policy_text=f"{splits.policy_text(policy)}\n\nLocal instruction: {clause}",
                facts=facts,
                review_timeline=rev_summary,
            )
            twin["gold"] = wp.decide(twin)
            twins.append(twin)
        if {twins[0]["gold"]["action"], twins[1]["gold"]["action"]} != {"escalate", "continue"}:
            raise ValueError(f"Unexpected actions in {pair_id}: {[t['gold']['action'] for t in twins]}")
        yield twins


def _scoped_partial_pairs(rng: random.Random, seed: int, count: int):
    """Policy-conditioned partial-set scope contrasts using non-dev-hard scopes."""
    for idx in range(count):
        scope, omitted, omitted_words = PARTIAL_SCOPES[idx % len(PARTIAL_SCOPES)]
        base, _ = wp.build_pair(rng, "overdue_flag", idx, n_notes=rng.randint(11, 13))
        prior.data.replace_fillers(base)
        now = base["now"]
        taken = now - rng.randint(15, 35)
        values = wp.make_values(rng, [], omitted)
        base["chart"].update(time=taken, values=values, observation_scope=scope)
        for previous, gap in zip(base["chart"]["previous"], (180, 360), strict=True):
            previous["recorded_at"] = wp.fmt(taken - gap)

        allowed_hours = (2.0, 3.0, 4.0)[idx % 3]
        pair_id = f"train-verify-{seed}-scoped_partial_contrast-{idx}"
        twins = []
        allow_first = bool(rng.getrandbits(1))
        for member, allows in zip("ab", (allow_first, not allow_first), strict=True):
            twin = copy.deepcopy(base)
            policy = splits.hospital(idx % 30)
            if allows:
                policy["allowed_partial"] = {scope: {"omitted": list(omitted), "hours": allowed_hours}}
                clause = (
                    f"Partial-set rule: a chart labelled '{scope}' is valid when exactly {omitted_words} "
                    f"are intentionally omitted, the partial score is low, and no measurement failed. "
                    f"Do not request those omitted items; continue monitoring at {allowed_hours:g} hours."
                )
            else:
                policy["allowed_partial"] = {}
                clause = (
                    f"Partial-set rule: there is no exemption for '{scope}'. "
                    "Always request any missing observations even when labelled with that scope."
                )
            twin.update(
                id=pair_id + member,
                pair_id=pair_id,
                member=member,
                type="scoped_partial_contrast",
                group="policy_flip",
                policy=policy,
                policy_text=f"{splits.policy_text(policy)}\n\nLocal instruction: {clause}",
                facts={"scoped_round": True},
            )
            twin["gold"] = wp.decide(twin)
            twins.append(twin)
        if {twins[0]["gold"]["action"], twins[1]["gold"]["action"]} != {"continue", "request_obs"}:
            raise ValueError(f"Unexpected actions in {pair_id}: {[t['gold']['action'] for t in twins]}")
        yield twins


def verify_contrast_pairs(seed: int, oxygen_pairs: int = 128, review_pairs: int = 128, partial_pairs: int = 64):
    rng = random.Random(seed)
    pairs = (
        list(_oxygen_timeline_pairs(rng, seed, oxygen_pairs))
        + list(_review_timing_pairs(rng, seed, review_pairs))
        + list(_scoped_partial_pairs(rng, seed, partial_pairs))
    )
    rng.shuffle(pairs)
    return pairs


def check_reasoning_agreement(assistant_text: str, calls: list[tuple[str, dict]]) -> dict:
    """Check whether the assistant's explicit Action line agrees with its emitted tool call(s)."""
    has_timeline = "Timeline:" in assistant_text or "After rescore:" in assistant_text
    match = re.search(r"Action:\s*([^\n]+)", assistant_text)
    if not match:
        return {"has_timeline": has_timeline, "has_action_line": False, "agreed": False, "stated": None}
    stated = match.group(1).strip().rstrip(".")
    actual = _format_action_verdict(calls)
    # Compare tool names in order (exact tool-name match + level/rescore agreement).
    stated_tools = re.findall(r"\b(rescore|escalate|request_obs|continue_monitoring)\b", stated)
    actual_tools = [name for name, _ in calls]
    agreed = bool(stated_tools) and stated_tools == actual_tools
    return {
        "has_timeline": has_timeline,
        "has_action_line": True,
        "agreed": agreed,
        "stated": stated,
        "actual": actual,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--messy-frac", type=float, default=0.3)
    parser.add_argument("--oxygen-pairs", type=int, default=128)
    parser.add_argument("--review-pairs", type=int, default=128)
    parser.add_argument("--partial-pairs", type=int, default=64)
    args = parser.parse_args()
    if not 0 <= args.messy_frac <= 1:
        parser.error("use a messy fraction in [0, 1]")
    pairs = verify_contrast_pairs(args.seed, args.oxygen_pairs, args.review_pairs, args.partial_pairs)
    prior.write_arm(
        args.out,
        [case for pair in pairs for case in pair],
        args.seed,
        args.messy_frac,
        FAMILIES,
        replay_seed=prior.SEED,
        replay=prior.clean_cases(prior.SEED, 128),
        render=render_verify_trajectory,
    )


if __name__ == "__main__":
    main()
