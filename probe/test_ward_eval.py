import unittest

import eval_ward
import ward_splits as data
import wardprobe as wp


class WardEvalTests(unittest.TestCase):
    def test_frozen_splits(self):
        seen = set()
        for split in data.SPLIT_SEEDS:
            with self.subTest(split=split):
                cases, manifest = data.load(split)
                self.assertEqual(len(cases), manifest["cases"])
                for a, b in zip(cases[::2], cases[1::2]):
                    self.assertEqual(a["pair_id"], b["pair_id"])
                    self.assertNotIn(a["pair_id"], seen)
                    seen.add(a["pair_id"])
                    self.assertEqual({a["member"], b["member"]}, {"a", "b"})
                    self.assertTrue(12 <= len(a["notes"]) <= 18)
                    self.assertEqual(a["type"] in data.HELD_OUT, split == "test-situations")
                    self.assertEqual(int(a["policy"]["id"].split("-")[1]) >= 30, split == "test-hospitals")
                    if a["group"] == "policy_flip":
                        self.assertEqual(a["chart"], b["chart"])
                        self.assertEqual(a["notes"], b["notes"])
                        self.assertNotEqual(a["policy_text"], b["policy_text"])
                        self.assertNotEqual(a["gold"]["action"], b["gold"]["action"])
                self.assertEqual(wp.run_baselines(cases)["oracle"]["strict_paired_accuracy"]["all"], 1)

    def test_score_only_works_without_gold(self):
        cases, _ = data.load("dev")
        case = next(c for c in cases if c["type"] == "value_in_note_low" and c["member"] == "b")
        del case["gold"]
        env = wp.Env(case)
        wp.run_score_only(env)
        self.assertEqual(env.calls, ["get_obs", "request_obs"])
        self.assertEqual(len(env.actions[0][1]["items"]), 1)

    def test_aggregate_keeps_spread(self):
        self.assertEqual(eval_ward.aggregate([{"all": 0.25}, {"all": 0.75}]),
                         {"all": {"mean": 0.5, "stdev": 0.25}})


if __name__ == "__main__":
    unittest.main()
