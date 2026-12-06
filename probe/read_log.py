#!/usr/bin/env python3
# ruff: noqa: T201
"""Print a short summary of a run_model.py log read from standard input."""

import json
import sys

for line in sys.stdin:
    line = line.strip()
    if line.startswith("WARD_SUMMARY"):
        _, run, payload = line.split(" ", 2)
        d = json.loads(payload)
        p = d["paired_accuracy"]
        print(
            f"ward {run}: cases {d['case_accuracy']} | pairs all {p['all']}, note-flip {p['note_flip']}, "
            f"distractor {p['distractor']}, display {p['display']} | missed escalation {d['missed_escalation']}, "
            f"false alarm {d['false_alarm']}, no decision {d['no_decision']} | read notes {d['read_notes_before_acting']}, "
            f"re-scored when needed {d['rescored_when_needed']}, invented correction {d['invented_correction']} | "
            f"turns {d['mean_turns']}, malformed calls {d['malformed_tool_calls']}, turn limit {d['hit_turn_limit']}"
        )
        print("   pairs right by type:", d["pairs_right_by_type"])
        print("   gold -> predicted:", d["confusion_gold_to_pred"])
    elif line.startswith("HEB_SUMMARY"):
        d = json.loads(line.split(" ", 1)[1])
        print(
            f"public benchmark, {d['condition']} prompt: n {d['n']} | right decision {d['decision_accuracy']} | "
            f"escalations caught {d['esc_sensitivity']} | unparsed {d['unparsed']} | by variant {d['by_variant']}"
        )
    elif line.startswith("FINAL_JSON"):
        d = json.loads(line.split(" ", 1)[1])
        extra = f" | longest prompt {d['longest_prompt_tokens']} tokens" if "longest_prompt_tokens" in d else ""
        print(
            f"model {d['model']} | format {d['tool_format']} | {d['seconds']} s | generated tokens {d['generated_tokens']}{extra}"
        )
    elif "round trip" in line or "model loaded" in line or "Traceback" in line or "Error" in line:
        print(line)
