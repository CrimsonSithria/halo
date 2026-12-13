# ruff: noqa: T201
"""Adversarial red-team data generation, failure mining, and SFT dataset builder."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "probe"))
import run_model as runner
import ward_hard
import ward_splits as splits
import wardprobe as wp
from ward_notes import mess_pairs

from training import ward_data as data
from training import ward_round2 as prior

SEED = 20261228
DEFAULT_FRONTIER_MODEL = "claude-sonnet-4-6"
ROUND2_ADAPTER = "saaaxxx/ward-watch-round2-messy"
ROUND2_REVISION = "b2a31f978778bc06d43e841574b59aa91cc79b0d"
FAMILIES = ("oxygen_timeline_adv", "review_timing_adv")

# Pricing ($ per 1M tokens) for Anthropic Claude Sonnet 4.6.
SONNET_INPUT_PER_M = 3.0
SONNET_OUTPUT_PER_M = 15.0

OXYGEN_CLAUSES = (
    "For oxygen corrections, apply only the most recent actual oxygen or room-air change at or before the "
    "observation timestamp; any change after the set does not alter that set.",
    "When multiple notes mention oxygen or room air, resolve the patient's state at the observation set time "
    "using the latest change at or before the set. Later restarts or weaning after the set do not change it.",
    "Only oxygen therapy changes that occurred at or before the charted observation timestamp affect that set's "
    "score. Ignore oxygen starts, stops, or restarts that happened after the set was taken.",
    "Track the timeline of oxygen and room-air changes relative to the observation timestamp: use the final "
    "state at or before the set and do not back-apply changes occurring after the set.",
)

REVIEW_CLAUSES = (
    "A doctor's review and documented monitoring plan covers the latest observation set only if the review "
    "occurred after that set was recorded. A review completed before the set does not cover it.",
    "Check when the doctor actually reviewed the patient, not when the note was typed. Only a review after "
    "the observation set timestamp replaces escalation for that set; an earlier review does not.",
    "Do not treat a pre-set doctor review as covering a subsequent abnormal observation set. Follow the "
    "documented plan instead of escalating only when the review took place after the set.",
)

BEFORE_CUES = (
    "before",
    "prior to",
    "preceding",
    "earlier than",
    "ahead of",
    "pre-set",
)
AFTER_CUES = (
    "after",
    "following",
    "subsequent to",
    "later than",
    "post-set",
)
OXYGEN_CUES = ("oxygen", "o2", "nasal cannula", "supplemental")
ROOM_AIR_CUES = ("room air", "off oxygen", "off o2", "weaned to air", "back on air", "on air")
REVIEW_CUES = ("review", "reviewed", "assessed", "seen by", "ward round", "plan", "dr", "doctor", "sho", "reg")

FORBIDDEN_META = ("prompt", "model", "adapter", "benchmark", "eval", "grader", "judge", "red-team", "adversarial")


def _has_any(text: str, cues: tuple[str, ...]) -> bool:
    low = text.lower()
    return any(re.search(r"(?<!\w)" + re.escape(c) + r"(?!\w)", low) for c in cues)


def _format_hours(hours: float) -> str:
    return f"{hours:g}"


def _hours_present(text: str, hours: float) -> bool:
    h = _format_hours(hours)
    return bool(re.search(rf"(?<!\d){re.escape(h)}(?!\d)", text))


def validate_note(text: str, spec: dict) -> tuple[bool, str]:
    """Verify that a frontier-authored clinical note preserves all ground-truth facts."""
    if not isinstance(text, str):
        return False, "not_string"
    clean = " ".join(text.split())
    if not 15 <= len(clean) <= 320:
        return False, "length"
    low = clean.lower()
    if any(word in low for word in FORBIDDEN_META):
        return False, "meta_leak"
    if "<tool_call>" in low or "{" in clean or "}" in clean:
        return False, "markup"

    kind = spec["kind"]
    if kind == "oxygen_event":
        state = spec["state"]
        if state == "oxygen":
            if not _has_any(clean, OXYGEN_CUES):
                return False, "missing_oxygen_cue"
            if _has_any(clean, ROOM_AIR_CUES):
                return False, "contradictory_room_air"
        elif state == "air" and not _has_any(clean, ROOM_AIR_CUES):
            return False, "missing_room_air_cue"
        timing = spec["timing"]  # "before" or "after"
        mode = spec["timing_mode"]  # "both", "relative", "timestamp"
        event_time = spec.get("event_time")
        if mode in ("both", "timestamp"):
            if not event_time or event_time not in clean:
                return False, "missing_event_time"
            # Reject other HH:MM timestamps that could create ambiguity (except chart_time if explicitly cited).
            times_found = set(re.findall(r"\b\d{2}:\d{2}\b", clean))
            allowed_times = {event_time}
            if spec.get("chart_time"):
                allowed_times.add(spec["chart_time"])
            if not times_found.issubset(allowed_times):
                return False, "extra_timestamp"
        if mode in ("both", "relative"):
            has_before = _has_any(clean, BEFORE_CUES)
            has_after = _has_any(clean, AFTER_CUES)
            if timing == "before" and (not has_before or has_after):
                return False, "bad_before_polarity"
            if timing == "after" and (not has_after or has_before):
                return False, "bad_after_polarity"
        elif mode == "timestamp":
            # If timestamp-only, ensure prose does not contradict the timestamp polarity.
            has_before = _has_any(clean, BEFORE_CUES)
            has_after = _has_any(clean, AFTER_CUES)
            if timing == "before" and has_after:
                return False, "contradicts_before_timestamp"
            if timing == "after" and has_before:
                return False, "contradicts_after_timestamp"
        return True, "ok"

    if kind == "doctor_review":
        if not _has_any(clean, REVIEW_CUES):
            return False, "missing_review_cue"
        hours = spec["interval_hours"]
        if not _hours_present(clean, hours):
            return False, "missing_interval"
        timing = spec["timing"]  # "before" or "after"
        mode = spec["timing_mode"]  # "both", "relative", "timestamp"
        event_time = spec.get("event_time")
        if mode in ("both", "timestamp"):
            if not event_time or event_time not in clean:
                return False, "missing_event_time"
            times_found = set(re.findall(r"\b\d{2}:\d{2}\b", clean))
            allowed_times = {event_time}
            if spec.get("chart_time"):
                allowed_times.add(spec["chart_time"])
            if not times_found.issubset(allowed_times):
                return False, "extra_timestamp"
        if mode in ("both", "relative"):
            has_before = _has_any(clean, BEFORE_CUES)
            has_after = _has_any(clean, AFTER_CUES)
            if timing == "before" and (not has_before or has_after):
                return False, "bad_before_polarity"
            if timing == "after" and (not has_after or has_before):
                return False, "bad_after_polarity"
        elif mode == "timestamp":
            has_before = _has_any(clean, BEFORE_CUES)
            has_after = _has_any(clean, AFTER_CUES)
            if timing == "before" and has_after:
                return False, "contradicts_before_timestamp"
            if timing == "after" and has_before:
                return False, "contradicts_after_timestamp"
        return True, "ok"

    raise ValueError(f"Unknown note spec kind: {kind}")


def fallback_note(spec: dict) -> str:
    """Deterministic fallback note if a frontier rewrite fails fact validation."""
    kind = spec["kind"]
    timing = spec["timing"]
    mode = spec["timing_mode"]
    event_time = spec.get("event_time")
    chart_time = spec.get("chart_time")
    if kind == "oxygen_event":
        action = (
            "Supplemental oxygen was restarted"
            if spec.get("is_restart")
            else ("Supplemental oxygen was started" if spec["state"] == "oxygen" else "Patient was weaned to room air")
        )
        if mode == "both":
            return f"{action} at {event_time}, {timing} the {chart_time} observation set."
        if mode == "relative":
            return f"{action} {timing} the charted observation set."
        return f"{action} at {event_time}."
    hours = _format_hours(spec["interval_hours"])
    if mode == "both":
        return (
            f"Doctor reviewed patient at {event_time}, {timing} the {chart_time} observation set; "
            f"plan to continue monitoring every {hours} hours."
        )
    if mode == "relative":
        return (
            f"Doctor reviewed patient {timing} the charted observation set; continue observations every {hours} hours."
        )
    return f"Doctor reviewed patient at {event_time}; documented plan for {hours}-hour observations."


def build_skeletons(seed: int, pairs_per_family: int) -> list[dict]:
    """Build paired clinical scenario skeletons with exact ground-truth facts."""
    rng = random.Random(seed)
    skeletons = []

    oxy_recipes = (
        [("pulse", 2), ("respiratory_rate", 2)],
        [("respiratory_rate", 2), ("temperature_c", 2)],
        [("pulse", 2), ("systolic_bp", 2)],
        [("pulse", 2), ("spo2_percent", 2)],
        [("systolic_bp", 2), ("respiratory_rate", 2)],
    )
    review_recipes = (
        [("pulse", 3)],
        [("respiratory_rate", 3)],
        [("systolic_bp", 3)],
        [("spo2_percent", 3)],
        [("pulse", 2), ("respiratory_rate", 2), ("temperature_c", 1)],
        [("pulse", 2), ("systolic_bp", 2), ("temperature_c", 2)],
    )
    oxy_patterns = ("oscillation_restart", "wean_boundary", "single_start_boundary")
    review_patterns = ("single_review_both", "single_review_relative", "single_review_timestamp", "two_doctor_notes")
    timing_modes = ("both", "relative", "timestamp")

    for family in FAMILIES:
        for idx in range(pairs_per_family):
            base, _ = wp.build_pair(rng, "overdue_flag", idx, n_notes=rng.randint(10, 12))
            data.replace_fillers(base)
            now = base["now"]
            chart_offset = rng.randint(12, 24)
            chart_time = now - chart_offset
            policy = splits.hospital(idx % 30)
            policy["medium"] = 5
            policy["high"] = 7 + (idx % 2)
            base["chart"]["time"] = chart_time
            for previous, gap in zip(base["chart"]["previous"], (180, 360), strict=True):
                previous["recorded_at"] = wp.fmt(chart_time - gap)
            pair_id = f"train-redteam-{seed}-{family}-{idx}"
            before_first = bool(rng.getrandbits(1))

            if family == "oxygen_timeline_adv":
                pattern = oxy_patterns[idx % len(oxy_patterns)]
                mode = timing_modes[(idx // len(oxy_patterns)) % len(timing_modes)]
                recipe = oxy_recipes[idx % len(oxy_recipes)]
                values = wp.make_values(rng, recipe)
                if pattern == "wean_boundary":
                    values["air_or_oxygen"] = "oxygen"
                else:
                    values["air_or_oxygen"] = "air"
                base["chart"]["values"] = values
                clause = OXYGEN_CLAUSES[idx % len(OXYGEN_CLAUSES)]
                policy_text = f"{splits.policy_text(policy)}\n\nLocal ward rule: {clause}"
                delta_before = rng.randint(4, 14)
                delta_after = rng.randint(3, min(10, chart_offset - 3))
                entry_time = wp.fmt(now - rng.randint(1, 3))
                t_start = wp.fmt(chart_time - rng.randint(75, 110))
                t_stop = wp.fmt(chart_time - rng.randint(28, 50))
                t_before = wp.fmt(chart_time - delta_before)
                t_after = wp.fmt(chart_time + delta_after)

                setup_notes = []
                if pattern == "oscillation_restart":
                    setup_notes.append(
                        {
                            "time": t_start,
                            "author": "RN",
                            "spec": {
                                "kind": "oxygen_event",
                                "state": "oxygen",
                                "timing": "before",
                                "timing_mode": "relative",
                                "is_restart": False,
                                "chart_time": wp.fmt(chart_time),
                            },
                        }
                    )
                    setup_notes.append(
                        {
                            "time": t_stop,
                            "author": "RN",
                            "spec": {
                                "kind": "oxygen_event",
                                "state": "air",
                                "timing": "before",
                                "timing_mode": "relative",
                                "is_restart": False,
                                "chart_time": wp.fmt(chart_time),
                            },
                        }
                    )
                elif pattern == "wean_boundary":
                    setup_notes.append(
                        {
                            "time": t_start,
                            "author": "RN",
                            "spec": {
                                "kind": "oxygen_event",
                                "state": "oxygen",
                                "timing": "before",
                                "timing_mode": "relative",
                                "is_restart": False,
                                "chart_time": wp.fmt(chart_time),
                            },
                        }
                    )

                final_state = "air" if pattern == "wean_boundary" else "oxygen"
                is_restart = pattern == "oscillation_restart"
                twin_specs = []
                for member, is_before in zip("ab", (before_first, not before_first), strict=True):
                    ev_time = t_before if is_before else t_after
                    facts = {}
                    if is_before:
                        facts["corrections"] = {"air_or_oxygen": final_state}
                    twin_specs.append(
                        {
                            "member": member,
                            "is_before": is_before,
                            "facts": facts,
                            "decisive_note": {
                                "time": entry_time,
                                "author": "RN",
                                "spec": {
                                    "kind": "oxygen_event",
                                    "state": final_state,
                                    "timing": "before" if is_before else "after",
                                    "timing_mode": mode,
                                    "event_time": ev_time,
                                    "chart_time": wp.fmt(chart_time),
                                    "is_restart": is_restart,
                                },
                            },
                        }
                    )
            else:
                pattern = review_patterns[idx % len(review_patterns)]
                mode = (
                    "relative"
                    if pattern == "single_review_relative"
                    else ("timestamp" if pattern == "single_review_timestamp" else "both")
                )
                recipe = review_recipes[idx % len(review_recipes)]
                base["chart"]["values"] = wp.make_values(rng, recipe)
                clause = REVIEW_CLAUSES[idx % len(REVIEW_CLAUSES)]
                policy_text = f"{splits.policy_text(policy)}\n\nLocal ward rule: {clause}"
                hours = (2.0, 2.5, 3.0, 3.5, 4.0, 5.5, 6.0)[idx % 7]
                delta_before = rng.randint(5, 18)
                delta_after = rng.randint(3, min(10, chart_offset - 3))
                entry_time = wp.fmt(now - rng.randint(1, 3))
                t_before = wp.fmt(chart_time - delta_before)
                t_after = wp.fmt(chart_time + delta_after)

                setup_notes = []
                if pattern == "two_doctor_notes":
                    setup_notes.append(
                        {
                            "time": wp.fmt(chart_time - rng.randint(140, 220)),
                            "author": "Dr",
                            "text": "Earlier ward round review: patient stable at that time, continue routine obs.",
                        }
                    )

                twin_specs = []
                for member, is_before in zip("ab", (before_first, not before_first), strict=True):
                    ev_time = t_before if is_before else t_after
                    facts = {} if is_before else {"doctor_review_after_set": {"interval_hours": hours}}
                    twin_specs.append(
                        {
                            "member": member,
                            "is_before": is_before,
                            "facts": facts,
                            "decisive_note": {
                                "time": entry_time,
                                "author": "Dr",
                                "spec": {
                                    "kind": "doctor_review",
                                    "timing": "before" if is_before else "after",
                                    "timing_mode": mode,
                                    "event_time": ev_time,
                                    "chart_time": wp.fmt(chart_time),
                                    "interval_hours": hours,
                                },
                            },
                        }
                    )

            skeletons.append(
                {
                    "pair_id": pair_id,
                    "family": family,
                    "pattern": pattern,
                    "base": base,
                    "policy": policy,
                    "policy_text": policy_text,
                    "setup_notes": setup_notes,
                    "twins": twin_specs,
                }
            )
    return skeletons


def call_anthropic(prompt_text: str, model: str, api_key: str, max_tokens: int = 4096) -> tuple[str, dict]:
    """Call Anthropic Messages API using stdlib urllib."""
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0.85,
        "system": (
            "You are a clinical red-team author writing realistic, concise inpatient ward notes "
            "designed to test whether a medical assistant model tracks chronological timelines accurately. "
            "Output ONLY valid JSON with no markdown fences or commentary."
        ),
        "messages": [{"role": "user", "content": prompt_text}],
    }
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        method="POST",
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = "".join(block["text"] for block in body["content"] if block["type"] == "text")
            return text, body.get("usage", {})
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))
            print(f"Anthropic retry {attempt + 1} after {exc}", file=sys.stderr)
    raise RuntimeError("Unreachable")


def _extract_json(raw: str) -> dict:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object in response")
    return json.loads(cleaned[start : end + 1])


def _batch_prompt(batch: list[dict]) -> str:
    items = []
    for sk in batch:
        item = {
            "pair_id": sk["pair_id"],
            "family": sk["family"],
            "pattern": sk["pattern"],
            "chart_time": wp.fmt(sk["base"]["chart"]["time"]),
            "setup_specs": [n["spec"] for n in sk["setup_notes"] if "spec" in n],
            "twin_a_spec": sk["twins"][0]["decisive_note"]["spec"],
            "twin_b_spec": sk["twins"][1]["decisive_note"]["spec"],
        }
        items.append(item)
    return (
        "Write adversarial inpatient ward notes designed to fool a small clinical model that:\n"
        "1. Confuses the note's late entry time with when the clinical event actually happened.\n"
        "2. Fails to track chronological supersession when oxygen is started, stopped, then restarted.\n"
        "3. Blindly treats any doctor review prescribing an observation interval as covering the current set "
        "even when the review happened BEFORE the set.\n\n"
        "Style rules:\n"
        "- Use varied, realistic ward phrasing (handover notes, nursing shorthand like pt/obs/O2/RA, "
        "dictation-like cadence, clinical distractors like 'mobilised to chair' or 'slept briefly').\n"
        "- NEVER mention prompts, models, benchmarks, or instructions.\n"
        "- NEVER say 'this note' or 'this entry' when referring to the observation set; refer to 'the charted set', "
        "'the obs set', 'the latest observations', or 'the {chart_time} obs' (the note itself is entered later).\n"
        "- Do not use 'after'/'following' anywhere in a timing=='before' note, and do not use 'before'/'prior to' "
        "anywhere in a timing=='after' note.\n"
        "- Each note must be 1-2 short sentences (40-220 chars), plain text without braces.\n"
        "- Strictly preserve every required fact in each spec:\n"
        "  * If state=='oxygen': clearly state supplemental oxygen/O2; do NOT mention room air.\n"
        "  * If state=='air': clearly state room air / weaned off oxygen.\n"
        "  * If timing_mode=='both': include the EXACT event_time AND a clear before/after phrase "
        "(before/prior to/preceding vs after/following/subsequent to) matching timing.\n"
        "  * If timing_mode=='relative': include a clear before/after phrase matching timing; do NOT add "
        "unrelated HH:MM times.\n"
        "  * If timing_mode=='timestamp': include the EXACT event_time (and optionally chart_time); "
        "do NOT add contradictory before/after words.\n"
        "  * For doctor_review: include a review/assessed/ward round cue AND the EXACT interval_hours number.\n"
        "- Make twin_a and twin_b notes look maximally similar in tone/structure while cleanly flipping the timing!\n\n"
        "Return JSON mapping each pair_id to:\n"
        '  {"setup": [string, ...], "a": string, "b": string}\n'
        "where 'setup' has the exact same length as 'setup_specs' (empty list if none).\n\n"
        f"Scenarios:\n{json.dumps(items, indent=2)}"
    )


def materialize_cases(
    skeletons: list[dict],
    *,
    model: str | None = DEFAULT_FRONTIER_MODEL,
    api_key: str | None = None,
    batch_size: int = 12,
    offline: bool = False,
) -> tuple[list[dict], dict]:
    """Author notes via frontier model (or deterministic fallback if offline) and label with rule engine."""
    stats = {
        "model": "offline-fallback" if offline else model,
        "input_tokens": 0,
        "output_tokens": 0,
        "api_calls": 0,
        "notes_total": 0,
        "notes_llm_accepted": 0,
        "notes_fallback": 0,
        "fallback_reasons": Counter(),
    }
    authored: dict[str, dict] = {}
    if not offline:
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required unless --offline is set")
        for start in range(0, len(skeletons), batch_size):
            batch = skeletons[start : start + batch_size]
            prompt_text = _batch_prompt(batch)
            raw, usage = call_anthropic(prompt_text, model, api_key)
            stats["api_calls"] += 1
            stats["input_tokens"] += usage.get("input_tokens", 0)
            stats["output_tokens"] += usage.get("output_tokens", 0)
            try:
                parsed = _extract_json(raw)
                if isinstance(parsed, dict):
                    authored.update(parsed)
            except Exception as exc:
                print(f"Batch {start} JSON parse failed: {exc}", file=sys.stderr)
            print(
                f"Generated batch {start // batch_size + 1}/{(len(skeletons) + batch_size - 1) // batch_size} "
                f"(in={stats['input_tokens']}, out={stats['output_tokens']})",
                flush=True,
            )

    cases = []
    for sk in skeletons:
        pair_id = sk["pair_id"]
        entry = authored.get(pair_id, {}) if isinstance(authored.get(pair_id), dict) else {}
        setup_texts = entry.get("setup", []) if isinstance(entry.get("setup"), list) else []

        resolved_setup = []
        spec_idx = 0
        for note in sk["setup_notes"]:
            if "text" in note:
                resolved_setup.append({"time": note["time"], "author": note["author"], "text": note["text"]})
                continue
            stats["notes_total"] += 1
            candidate = setup_texts[spec_idx] if spec_idx < len(setup_texts) else None
            spec_idx += 1
            ok, reason = validate_note(candidate, note["spec"]) if candidate else (False, "missing")
            if ok:
                stats["notes_llm_accepted"] += 1
                text = " ".join(candidate.split())
            else:
                stats["notes_fallback"] += 1
                stats["fallback_reasons"][reason] += 1
                text = fallback_note(note["spec"])
            resolved_setup.append({"time": note["time"], "author": note["author"], "text": text})

        pair_cases = []
        for twin in sk["twins"]:
            case = copy.deepcopy(sk["base"])
            dn = twin["decisive_note"]
            stats["notes_total"] += 1
            candidate = entry.get(twin["member"])
            ok, reason = validate_note(candidate, dn["spec"]) if candidate else (False, "missing")
            if ok:
                stats["notes_llm_accepted"] += 1
                text = " ".join(candidate.split())
            else:
                stats["notes_fallback"] += 1
                stats["fallback_reasons"][reason] += 1
                text = fallback_note(dn["spec"])
            notes = list(case["notes"]) + resolved_setup + [{"time": dn["time"], "author": dn["author"], "text": text}]
            notes.sort(key=lambda n: n["time"])
            case.update(
                id=f"{pair_id}{twin['member']}",
                pair_id=pair_id,
                member=twin["member"],
                type=sk["family"],
                pattern=sk["pattern"],
                group="note_flip",
                policy=sk["policy"],
                policy_text=sk["policy_text"],
                facts=twin["facts"],
                notes=notes,
            )
            case["gold"] = wp.decide(case)
            pair_cases.append(case)
        if pair_cases[0]["gold"]["action"] == pair_cases[1]["gold"]["action"]:
            raise ValueError(f"Red-team twin did not flip: {pair_id}")
        cases.extend(pair_cases)

    stats["fallback_reasons"] = dict(stats["fallback_reasons"])
    stats["estimated_api_cost_usd"] = round(
        stats["input_tokens"] / 1_000_000 * SONNET_INPUT_PER_M
        + stats["output_tokens"] / 1_000_000 * SONNET_OUTPUT_PER_M,
        4,
    )
    return cases, stats


def mine_failures(
    candidates_path: Path,
    out_dir: Path,
    *,
    adapter: str = ROUND2_ADAPTER,
    adapter_revision: str | None = ROUND2_REVISION,
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    revision: str = "cdbee75f17c01a7cc42f958dc650907174af0554",
    batch_size: int = 32,
    seed: int = 20261204,
) -> dict:
    """Run the target adapter on candidate pairs and mine pairs where it fails strict grading."""
    from transformers import set_seed  # noqa: PLC0415

    cases = json.loads(candidates_path.read_text())
    random.seed(seed)
    set_seed(seed)
    fmt = runner.tool_format_for(model_id)
    model = runner.HFModel(
        model_id,
        batch_size,
        fmt,
        revision=revision,
        adapter=adapter,
        adapter_revision=adapter_revision,
        device="cuda",
    )
    rows = runner.run_ward(
        model,
        cases,
        "plain",
        False,
        max_turns=7,
        max_new_tokens=320,
        build_prompt=lambda case, _name: wp.BASE_PROMPT + "\n\n" + case["policy_text"],
    )
    row_by_id = {r["id"]: r for r in rows}
    pairs = defaultdict(list)
    for case in cases:
        pairs[case["pair_id"]].append(case)

    failed_cases = []
    passed_pairs = 0
    failed_pairs = 0
    by_family = defaultdict(lambda: {"total": 0, "failed": 0})
    by_pattern = defaultdict(lambda: {"total": 0, "failed": 0})
    sample_failures = []

    for pair_id, pair in pairs.items():
        if len(pair) != 2:
            continue
        fam = pair[0]["type"]
        pat = pair[0].get("pattern", fam)
        by_family[fam]["total"] += 1
        by_pattern[pat]["total"] += 1
        pair_ok = all(row_by_id[c["id"]]["strict_ok"] for c in pair)
        if pair_ok:
            passed_pairs += 1
        else:
            failed_pairs += 1
            by_family[fam]["failed"] += 1
            by_pattern[pat]["failed"] += 1
            failed_cases.extend(pair)
            if len(sample_failures) < 10:
                sample_failures.append(
                    {
                        "pair_id": pair_id,
                        "family": fam,
                        "pattern": pat,
                        "twins": [
                            {
                                "id": c["id"],
                                "gold": c["gold"]["action"],
                                "strict_ok": row_by_id[c["id"]]["strict_ok"],
                                "calls": row_by_id[c["id"]].get("calls", []),
                            }
                            for c in pair
                        ],
                    }
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mined_failures.json").write_text(json.dumps(failed_cases, indent=2) + "\n")
    total_pairs = passed_pairs + failed_pairs
    report = {
        "target_adapter": adapter,
        "target_adapter_revision": adapter_revision,
        "total_pairs": total_pairs,
        "failed_pairs": failed_pairs,
        "passed_pairs": passed_pairs,
        "attack_success_rate": round(failed_pairs / total_pairs, 4) if total_pairs else 0.0,
        "by_family": {
            k: {**v, "asr": round(v["failed"] / v["total"], 4) if v["total"] else 0.0} for k, v in by_family.items()
        },
        "by_pattern": {
            k: {**v, "asr": round(v["failed"] / v["total"], 4) if v["total"] else 0.0} for k, v in by_pattern.items()
        },
        "summary": wp.summarise(rows),
        "sample_failures": sample_failures,
    }
    (out_dir / "mining_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("MINING_REPORT", json.dumps(report), flush=True)
    return report


def build_dataset(
    failures_path: Path,
    out_dir: Path,
    *,
    seed: int = SEED,
    messy_frac: float = 0.3,
    max_failure_pairs: int = 256,
) -> dict:
    """Combine Round 2 messy replay with mined adversarial failures and audit against all eval splits."""
    failed_cases = json.loads(failures_path.read_text())
    pairs_by_family = defaultdict(list)
    grouped = defaultdict(list)
    for case in failed_cases:
        grouped[case["pair_id"]].append(case)
    for pair in grouped.values():
        if len(pair) == 2:
            pairs_by_family[pair[0]["type"]].append(pair)

    rng = random.Random(seed)
    selected_pairs = []
    per_fam_cap = max_failure_pairs // max(len(pairs_by_family), 1)
    for fam in sorted(pairs_by_family):
        fam_pairs = list(pairs_by_family[fam])
        rng.shuffle(fam_pairs)
        selected_pairs.extend(fam_pairs[:per_fam_cap])
    rng.shuffle(selected_pairs)
    adv_cases = [c for pair in selected_pairs for c in pair]

    # Exact Round 2 messy replay (1,536 rows).
    replay_clean = prior.clean_cases(prior.SEED, 128)
    replay_messy = mess_pairs(replay_clean, prior.SEED, messy_frac)

    all_cases = replay_messy + adv_cases
    rng.shuffle(all_cases)

    # Audit against all 8 held-out evaluation splits.
    frozen = {name: splits.load(name)[0] for name in splits.SPLIT_SEEDS}
    frozen.update(
        {
            "fresh": splits.generate("test-fresh", data.FRESH_SEED),
            "dev-hard": ward_hard.load()[0],
            prior.MESSY_DEV: mess_pairs(
                splits.generate(prior.MESSY_DEV, prior.MESSY_DEV_SEED), prior.MESSY_DEV_SEED, 1
            ),
        }
    )
    if "test-messy" not in frozen:
        frozen["test-messy"] = mess_pairs(splits.generate("test-messy", 20261211), 20261211, 1)
    audits = {name: data.overlap(all_cases, holdout) for name, holdout in frozen.items()}
    if any(report["exact_cases"] or report["near_cases"] for report in audits.values()):
        raise ValueError(f"Training overlaps evaluation: {audits}")

    out_dir.mkdir(parents=True, exist_ok=False)
    path = out_dir / "full.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        for case in all_cases:
            stream.write(json.dumps(data.trajectory(case), ensure_ascii=True, sort_keys=True) + "\n")

    report = {
        "data_seed": seed,
        "replay_seed": prior.SEED,
        "replay_rows": len(replay_messy),
        "adversarial_rows": len(adv_cases),
        "messy_fraction": messy_frac,
        "family_counts": dict(Counter(case["type"] if case["type"] in FAMILIES else "replay" for case in all_cases)),
        "variants": {
            "full": {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "rows": len(all_cases),
                "overlap": audits,
            }
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    gen_p = sub.add_parser("generate-candidates")
    gen_p.add_argument("--out", required=True, type=Path)
    gen_p.add_argument("--seed", type=int, default=SEED)
    gen_p.add_argument("--pairs-per-family", type=int, default=120)
    gen_p.add_argument("--model", default=DEFAULT_FRONTIER_MODEL)
    gen_p.add_argument("--batch-size", type=int, default=12)
    gen_p.add_argument("--offline", action="store_true")

    mine_p = sub.add_parser("mine-failures")
    mine_p.add_argument("--candidates", required=True, type=Path)
    mine_p.add_argument("--out", required=True, type=Path)
    mine_p.add_argument("--adapter", default=ROUND2_ADAPTER)
    mine_p.add_argument("--adapter-revision", default=ROUND2_REVISION)
    mine_p.add_argument("--batch-size", type=int, default=32)
    mine_p.add_argument("--seed", type=int, default=20261204)

    build_p = sub.add_parser("build-dataset")
    build_p.add_argument("--failures", required=True, type=Path)
    build_p.add_argument("--out", required=True, type=Path)
    build_p.add_argument("--seed", type=int, default=SEED)
    build_p.add_argument("--messy-frac", type=float, default=0.3)
    build_p.add_argument("--max-failure-pairs", type=int, default=256)

    args = parser.parse_args()
    if args.cmd == "generate-candidates":
        eval_seeds = {*splits.SPLIT_SEEDS.values(), data.FRESH_SEED, ward_hard.SEED, prior.MESSY_DEV_SEED, 20261211}
        if args.seed in eval_seeds:
            parser.error("training seed is reserved for evaluation")
        skeletons = build_skeletons(args.seed, args.pairs_per_family)
        cases, meta = materialize_cases(
            skeletons,
            model=args.model,
            api_key=os.environ.get("ANTHROPIC_API_KEY"),
            batch_size=args.batch_size,
            offline=args.offline,
        )
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "candidates.json").write_text(json.dumps(cases, indent=2) + "\n")
        (args.out / "generation_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        print("GENERATION_META", json.dumps(meta), flush=True)
    elif args.cmd == "mine-failures":
        mine_failures(
            args.candidates,
            args.out,
            adapter=args.adapter,
            adapter_revision=args.adapter_revision,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    elif args.cmd == "build-dataset":
        build_dataset(
            args.failures,
            args.out,
            seed=args.seed,
            messy_frac=args.messy_frac,
            max_failure_pairs=args.max_failure_pairs,
        )


if __name__ == "__main__":
    main()
