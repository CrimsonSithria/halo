# ruff: noqa: T201
"""Generate auditable SFT examples and the four controlled Ward Watch ablations."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "probe"))
import run_model as runner
import ward_hard
import ward_splits as splits
import wardprobe as wp
from ward_notes import mess_pairs

TRAIN_SEED = 20261209
FRESH_SEED = 20261210
VARIANTS = ("full", "single-policy", "no-twins", "complete-charts", "no-notes")
FILLER = (
    ("crossword", "A crossword was requested by the patient."),
    ("half of breakfast", "The patient completed half of breakfast."),
    ("newspaper|volunteer", "A newspaper was brought by the volunteer."),
    ("headphones", "Headphones were borrowed by the patient."),
    ("clean cardigan|family", "A clean cardigan was delivered by family."),
    ("ten minutes|photo album", "The patient spent ten minutes viewing a photo album."),
    ("library cart|this morning", "The library cart came by this morning."),
    ("birthday card|bedside", "A birthday card was placed at the bedside."),
    ("puzzle book|from home", "A puzzle book was brought from home."),
    ("new pillowcase", "A request for a new pillowcase was made by the patient."),
    ("listened|radio", "The patient listened to the radio."),
    ("prefers|curtain open", "The patient prefers the curtain open."),
    ("moved|book|bedside table", "The book was moved to the bedside table by the patient."),
    ("bag of clothes|relative", "A bag of clothes was left by a relative."),
)
NEUTRAL_FILLER = {original[1]: text for original, (_, text) in zip(wp.FILLER_NOTES, FILLER, strict=False)}


def replace_fillers(case):
    for anchors, text in FILLER:
        if not all(part in text.lower() for part in anchors.split("|")):
            raise ValueError(f"Missing protected filler fact: {anchors}")
    before = [(n["time"], n["author"], n["text"]) for n in case["notes"] if n["text"] not in NEUTRAL_FILLER]
    case["notes"] = [{**n, "text": NEUTRAL_FILLER.get(n["text"], n["text"])} for n in case["notes"]]
    after = [(n["time"], n["author"], n["text"]) for n in case["notes"] if n["text"] not in NEUTRAL_FILLER.values()]
    if before != after:
        raise ValueError("A clinical evidence note or timestamp changed")


def train_cases(seed):
    rng = random.Random(seed)
    for hospital in range(30):
        policy = splits.hospital(hospital)
        for ptype in wp.TYPE_GROUP:
            if ptype in splits.HELD_OUT:
                continue
            for index in range(4):
                pair_id = f"train-{seed}-{hospital}-{ptype}-{index}"
                for case in wp.build_pair(rng, ptype, index, n_notes=rng.randint(12, 14)):
                    replace_fillers(case)
                    case.update(id=f"{pair_id}{case['member']}", pair_id=pair_id, policy=policy)
                    yield case
    for index in range(120):
        a = wp.build_pair(rng, "overdue_flag", index, n_notes=rng.randint(12, 14))[0]
        replace_fillers(a)
        a["chart"]["values"] = wp.make_values(rng, [("pulse", 1)])
        a["chart"]["time"] = a["now"] - rng.randint(215, 285)
        b = copy.deepcopy(a)
        pair_id = f"train-{seed}-policy-{index}"
        for case, member, policy in ((a, "a", splits.hospital(0)), (b, "b", splits.hospital(8))):
            case.update(
                id=f"{pair_id}{member}",
                pair_id=pair_id,
                member=member,
                type="policy_overdue",
                group="policy_flip",
                policy=policy,
            )
            yield case


def visible(case):
    return [wp.task_message(case), wp.obs_view(case), case["orders"], case["notes"]]


def unique(candidates):
    seen = set()
    for case in candidates:
        key = splits.digest([splits.policy_text(case["policy"]), visible(case)])
        if key not in seen:
            seen.add(key)
            yield case


def choose(candidates, variant, seed):
    rng = random.Random(seed)
    candidates = copy.deepcopy(candidates)
    rng.shuffle(candidates)
    selected_pairs = set()
    for case in candidates:
        if variant == "no-twins":
            if case["pair_id"] in selected_pairs:
                continue
            selected_pairs.add(case["pair_id"])
        if variant == "single-policy":
            if case["group"] == "policy_flip":
                continue
            case["policy"] = splits.hospital(0)
        if variant == "complete-charts" and any(v is None for v in case["chart"]["values"].values()):
            continue
        if variant == "no-notes":
            case["notes"] = []
            case["facts"] = {
                k: v
                for k, v in case["facts"].items()
                if k == "ordered_extra_missing"
                or (k == "interval_override_hours" and any(o["text"] == wp.INTERVAL_ORDER for o in case["orders"]))
            }
        case["policy_text"] = splits.policy_text(case["policy"])
        case["gold"] = wp.decide(case)
        yield case


def trajectory(case, *, reason=None):
    episode = runner.Episode(case, wp.BASE_PROMPT + "\n\n" + case["policy_text"], False)
    while calls := wp.oracle_next(episode.env):
        action = any(name in wp.ACTION_TOOLS for name, _ in calls)
        if reason is not None:
            checkpoint = reason(case) if action or calls[0][0] == "rescore" else ""
        else:
            checkpoint = (
                f"At {wp.fmt(case['now'])}, I checked the observation chart, notes and active orders against the local policy."
                if action
                else ""
            )
        episode.step(calls, checkpoint)
    if not wp.grade(case, episode.env)["strict_ok"]:
        raise ValueError(f"Invalid oracle trace for {case['id']}")
    messages = episode.messages + [{"role": "assistant", "content": "DONE"}]
    for message in messages:
        for call in message.get("tool_calls", []):
            function = call["function"]
            function["arguments"] = json.dumps(function["arguments"], sort_keys=True)
    return {"id": case["id"], "messages": messages, "tools": json.dumps(wp.TOOLS)}


def shingles(view):
    words = []
    for field in view:
        tokens = re.findall(r"[\w.]+", json.dumps(field, sort_keys=True).lower())
        words.extend(zip(tokens, tokens[1:], tokens[2:], strict=False))
    return set(words)


def overlap(train, other, threshold=0.9):
    train_views = [visible(c) for c in train]
    keys = {splits.digest(v) for v in train_views}
    note_keys = {n["text"] for c in train for n in c["notes"]}
    train_grams = [shingles(v) for v in train_views]
    index = defaultdict(list)
    for i, grams in enumerate(train_grams):
        for gram in grams:
            index[gram].append(i)
    exact = near = shared_notes = note_count = 0
    max_similarity = 0.0
    for case in other:
        v = visible(case)
        exact += splits.digest(v) in keys
        grams = shingles(v)
        common = Counter(i for gram in grams for i in index.get(gram, ()))
        score = max((n / (len(grams) + len(train_grams[i]) - n) for i, n in common.items()), default=0.0)
        near += score >= threshold
        max_similarity = max(max_similarity, score)
        shared_notes += sum(n["text"] in note_keys for n in case["notes"])
        note_count += len(case["notes"])
    return {
        "eval_cases": len(other),
        "exact_cases": exact,
        "near_cases": near,
        "max_similarity": round(max_similarity, 4),
        "shared_note_occurrences": shared_notes,
        "note_occurrences": note_count,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=TRAIN_SEED)
    ap.add_argument("--rows", type=int, default=1536)
    ap.add_argument(
        "--messy-frac",
        type=float,
        default=0,
        help="Generate full-messy only, changing this fraction of whole twin pairs (0–1).",
    )
    args = ap.parse_args()
    eval_seeds = {*splits.SPLIT_SEEDS.values(), FRESH_SEED, ward_hard.SEED, splits.MESSY_DEV_SEED}
    if args.seed in eval_seeds or args.rows <= 0 or args.rows % 2:
        ap.error("choose a non-eval data seed and a positive even row count")
    if not 0 <= args.messy_frac <= 1:
        ap.error("--messy-frac must be between 0 and 1")
    args.out.mkdir(parents=True, exist_ok=True)
    pool = list(train_cases(args.seed))
    report = {"data_seed": args.seed, "near_threshold": 0.9, "variants": {}}
    frozen = {
        name: splits.load(name)[0] for name in splits.SPLIT_SEEDS if args.messy_frac or name != splits.MESSY_TEST
    }
    frozen[f"fresh-{FRESH_SEED}"] = splits.generate("test-fresh", FRESH_SEED)
    if args.messy_frac:
        frozen[ward_hard.SPLIT] = ward_hard.load()[0]
        dev_seed = splits.MESSY_DEV_SEED
        frozen[splits.MESSY_DEV] = mess_pairs(splits.generate(splits.MESSY_DEV, dev_seed), dev_seed, fraction=1)
    for name in ("full",) if args.messy_frac else VARIANTS:
        candidates = list(unique(choose(pool, name, args.seed)))
        if name not in {"no-twins", "no-notes"}:
            pairs = defaultdict(list)
            for case in candidates:
                pairs[case["pair_id"]].append(case)
            cases = [c for pair in pairs.values() if len(pair) == 2 for c in pair][: args.rows]
        else:
            cases = candidates[: args.rows]
        if len(cases) != args.rows:
            raise ValueError(f"{name} has only {len(cases)} eligible examples")
        if args.messy_frac:
            name = "full-messy"
            messy_cases = mess_pairs(cases, args.seed, args.messy_frac)
            checked = [noisy for clean, noisy in zip(cases, messy_cases, strict=True) if clean is not noisy]
            report.update(
                messy_fraction=args.messy_frac,
                messy_rows=len(checked),
                fact_checked_notes=sum(len(case["notes"]) for case in checked),
            )
            cases = messy_cases
        path = args.out / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for case in cases:
                stream.write(json.dumps(trajectory(case), ensure_ascii=True, sort_keys=True) + "\n")
        audits = {s: overlap(cases, rows) for s, rows in frozen.items()}
        if any(a["exact_cases"] or a["near_cases"] for a in audits.values()):
            raise ValueError(f"{name} overlaps frozen eval: {audits}")
        report["variants"][name] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "rows": len(cases),
            "hospital_count": len({c["policy"]["id"] for c in cases}),
            "pair_count": len({c["pair_id"] for c in cases}),
            "overlap": audits,
        }
        print(name, json.dumps(report["variants"][name]), flush=True)
    manifest = "messy-manifest.json" if args.messy_frac else "manifest.json"
    (args.out / manifest).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
