"""Seeded surface noise for synthetic Ward Watch notes."""

from __future__ import annotations

import random
import re

WRITTEN = (
    ("blood pressure", "bp"),
    ("respiratory rate", "rr"),
    ("room air", "ra"),
    ("observations", "obs"),
    ("patient", "pt"),
    ("saturation", "sat"),
    ("temperature", "temp"),
    ("dressing", "drssg"),
    ("comfortable", "comfortble"),
    ("regular paracetamol", "reg paracetamol"),
    ("wound clean", "clean wound"),
)
DICTATION = (
    ("to the chart", "too the chart"),
    ("by hand", "buy hand"),
    ("at first", "atfirst"),
    ("as per", "asper"),
    ("at any point", "any point"),
    ("pressure areas", "pressure uh areas"),
    ("the chart", "the um chart"),
    ("by the patient", "buy the patient"),
    ("from home", "fromhome"),
    ("this morning", "this uh morning"),
    ("still to be", "still to uh be"),
    ("call bell", "callbell"),
    ("saturations", "sat urations"),
    ("three attempts", "3 attempts"),
)
TOKEN = re.compile(r"\d+(?:[.:]\d+)*|[^\W\d_]+|[^\s.,:;]")
PROSE_PUNCTUATION = re.compile(r"[,;]|[.:](?!\d)|(?<!\d):")


def _phrase(text):
    return r"(?<!\w)" + re.escape(text) + r"(?!\w)"


ALIASES = {form: clear for clear, noisy in WRITTEN + DICTATION for form in (clear, noisy)}
ALIAS_PATTERN = re.compile("|".join(map(_phrase, sorted(ALIASES, key=len, reverse=True))))


def _fact_tokens(text):
    canonical = ALIAS_PATTERN.sub(lambda m: ALIASES[m.group()], text.lower())
    return TOKEN.findall(canonical)


def verify_note_facts(clean, noisy):
    """Require all content tokens, including negations, values and units, to survive."""
    if _fact_tokens(clean) != _fact_tokens(noisy):
        raise ValueError(f"Note content changed: {clean!r} -> {noisy!r}")


def mess_note(text, style, rng):
    """Render written shorthand or dictation errors without changing clinical content."""
    if style == "written":
        rules = WRITTEN
        noisy = text.lower()
    elif style == "dictation":
        rules = DICTATION
        noisy = text
    else:
        raise ValueError(f"Unknown note style: {style}")
    for clear, replacement in rules:
        match = re.search(_phrase(clear), noisy, re.IGNORECASE)
        if not match or rng.random() >= 0.65:
            continue
        # Apply at most one phrase edit, so aliases cannot overlap or cascade.
        if match.group()[0].isupper():
            replacement = replacement[0].upper() + replacement[1:]
        noisy = noisy[: match.start()] + replacement + noisy[match.end() :]
        break
    noisy = " ".join(PROSE_PUNCTUATION.sub(" ", noisy).split())
    verify_note_facts(text, noisy)
    return noisy


def mess_case_notes(case, seed, style):
    """Change text alone; twins share a noise seed for each timestamp."""
    return {
        **case,
        "notes": [
            {**note, "text": mess_note(note["text"], style, random.Random(f"{seed}:{case['pair_id']}:{note['time']}"))}
            for note in case["notes"]
        ],
    }


def mess_pairs(cases, seed, fraction):
    """Perturb a seeded fraction of whole pairs, balanced between note styles."""
    pair_ids = list(dict.fromkeys(case["pair_id"] for case in cases))
    random.Random(f"ward-note-pairs:{seed}").shuffle(pair_ids)
    count = int(len(pair_ids) * fraction + 0.5)
    styles = {pair_id: ("written", "dictation")[i % 2] for i, pair_id in enumerate(pair_ids[:count])}
    return [
        mess_case_notes(case, seed, styles[case["pair_id"]]) if case["pair_id"] in styles else case for case in cases
    ]
