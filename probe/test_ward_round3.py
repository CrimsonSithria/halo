import unittest

import ward_hard

from training import ward_round3 as rules


class WardRuleTests(unittest.TestCase):
    def test_policy_analogues_have_matched_inputs_and_opposite_actions(self):
        self.assertTrue(set(rules.FAMILIES).isdisjoint(ward_hard.FAMILIES))
        seen = {}
        for a, b in rules.new_pairs(rules.SEED, 8):
            for key in ("chart", "orders", "policy_text", "pair_id"):
                self.assertEqual(a[key], b[key])
            self.assertEqual(a["notes"][:-1], b["notes"][:-1])
            self.assertNotEqual(a["notes"][-1], b["notes"][-1])
            self.assertNotEqual(a["gold"]["action"], b["gold"]["action"])
            for twin in (a, b):
                seen.setdefault(twin["type"], set()).add(twin["gold"]["action"])
                rules.prior.data.trajectory(twin)
        self.assertEqual(set(seen), set(rules.FAMILIES))
        self.assertEqual(seen["replacement_reading"], {"continue", "escalate"})
        self.assertEqual(seen["reviewed_glucose_order"], {"continue", "request_obs"})
