import json
import re
import unittest

import run_model
import ward_hard

from training import ward_round5 as reasoning


class WardReasoningTests(unittest.TestCase):
    def test_targeted_twins_differ_only_in_one_visible_time(self):
        self.assertTrue(set(reasoning.FAMILIES).isdisjoint(ward_hard.FAMILIES))
        for a, b in reasoning.contrast_pairs(reasoning.SEED, 8):
            for key in ("patient", "chart", "orders", "policy_text", "now"):
                self.assertEqual(a[key], b[key])
            self.assertEqual(a["notes"][:-1], b["notes"][:-1])
            x, y = a["notes"][-1], b["notes"][-1]
            self.assertNotEqual(x, y)
            self.assertEqual((x["author"], x["time"]), (y["author"], y["time"]))
            self.assertEqual(re.sub(r"\d\d:\d\d", "@", x["text"]), re.sub(r"\d\d:\d\d", "@", y["text"]))
            if a["type"] in reasoning.REVIEW_ITEMS:
                self.assertEqual({a["gold"]["action"], b["gold"]["action"]}, {"continue", "request_obs"})
                self.assertEqual(sum("does not cover" in reasoning.reason(twin) for twin in (a, b)), 1)
            else:
                self.assertEqual({a["gold"]["action"], b["gold"]["action"]}, {"continue", "escalate"})
                self.assertEqual(sum(twin["gold"]["rescore"] for twin in (a, b)), 1)
                self.assertEqual(sum("does not apply" in reasoning.reason(twin) for twin in (a, b)), 1)

    def test_reason_is_before_first_mutation_and_preserves_hermes_calls(self):
        targeted = [case for pair in reasoning.contrast_pairs(reasoning.SEED, 4) for case in pair]
        replay = reasoning.prior.clean_cases(reasoning.prior.SEED, 16)
        for case in targeted + replay:
            original = reasoning.prior.data.trajectory(case)
            labelled = reasoning.prior.data.trajectory(case, reason=reasoning.reason)
            for old, new in zip(original["messages"], labelled["messages"], strict=True):
                self.assertEqual({**old, "content": new["content"]}, new)
                if not new.get("tool_calls"):
                    self.assertEqual(old, new)
                    continue
                calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in new["tool_calls"]]
                prefix = new["content"]
                if calls[0][0] in reasoning.wp.READ_TOOLS:
                    self.assertEqual(prefix, "")
                else:
                    self.assertEqual(prefix, reasoning.reason(case))
                    self.assertIn(reasoning.wp.fmt(case["chart"]["time"]), prefix)
                self.assertEqual(
                    run_model.parse_hermes(prefix + "\n" + run_model.write_hermes(calls)), (prefix, calls, 0)
                )
