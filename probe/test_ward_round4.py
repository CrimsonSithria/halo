import unittest

import ward_hard

from training import ward_round4 as targeted


class WardTargetsTests(unittest.TestCase):
    def test_exact_action_contrasts_have_the_same_correction(self):
        for a, b in targeted.targeted_pairs(targeted.SEED, 8):
            if a["type"] not in targeted.ACTION_FIELDS:
                continue
            self.assertEqual(a["facts"], b["facts"])
            self.assertEqual(a["chart"]["values"], b["chart"]["values"])
            self.assertEqual({tuple(twin["gold"]["request_items"]) for twin in (a, b)}, {(), ("full_set",)})
            for twin in (a, b):
                row = targeted.prior.data.trajectory(twin)
                calls = [c["function"]["name"] for m in row["messages"] for c in m.get("tool_calls", [])]
                expected = ["rescore", "escalate"]
                if twin["gold"]["request_items"]:
                    expected.append("request_obs")
                self.assertEqual(calls[3:], expected)

    def test_timing_contrasts_hold_orders_chart_and_policy_fixed(self):
        self.assertTrue(set(targeted.FAMILIES).isdisjoint(ward_hard.FAMILIES))
        for a, b in targeted.targeted_pairs(targeted.SEED, 8):
            if a["type"] not in targeted.TIMING_RULES:
                continue
            for key in ("orders", "chart", "policy_text"):
                self.assertEqual(a[key], b[key])
            self.assertEqual(a["notes"][:-1], b["notes"][:-1])
            self.assertNotEqual(a["notes"][-1], b["notes"][-1])
            self.assertEqual({a["gold"]["action"], b["gold"]["action"]}, {"continue", "request_obs"})
            item = targeted.TIMING_RULES[a["type"]][0]
            self.assertEqual({tuple(twin["gold"]["request_items"]) for twin in (a, b)}, {(), (item,)})
