import json
import unittest

import ward_hard as hard
import wardprobe as wp
from eval_general import bfcl_score, gsm_answer, mmlu_answer


class WardTransferTests(unittest.TestCase):
    def test_hard_oracle_and_single_input_flips(self):
        cases, manifest = hard.load()
        self.assertEqual(manifest["cases"], 108)
        self.assertEqual(wp.run_baselines(cases)["oracle"]["strict_paired_accuracy"]["all"], 1)
        for a, b in zip(cases[::2], cases[1::2], strict=True):
            self.assertEqual(a["chart"], b["chart"])
            self.assertNotEqual(a["gold"]["action"], b["gold"]["action"])
            if a["type"] == "allowed_partial":
                self.assertEqual(a["notes"], b["notes"])
                self.assertEqual(b["gold"]["request_items"], hard.OMITTED)
            else:
                self.assertEqual(a["policy_text"], b["policy_text"])
                self.assertEqual(sum(x != y for x, y in zip(a["notes"], b["notes"], strict=True)), 1)

    def test_fact_check_rejects_changed_polarity_timing_and_placeholder(self):
        notes = json.loads(hard.PARAPHRASES.read_text())["rewrites"]
        for text in (notes["restart_before"].replace("Before", "After"),
                     notes["restart_before"].replace("{event}", "10:15"),
                     "Not true: " + notes["restart_before"]):
            with self.assertRaises(ValueError):
                hard.validate_rewrites({**notes, "restart_before": text})

    def test_general_score_formats(self):
        self.assertEqual(gsm_answer("working\n#### 1,234"), "1234")
        self.assertEqual(mmlu_answer("Answer: (C)."), 2)
        self.assertIsNone(mmlu_answer("Choices A and C"))
        gold = {"sum.two": {"a": [2], "b": [3], "units": [""]}}
        self.assertTrue(bfcl_score('<tool_call>{"name":"sum.two","arguments":{"a":2,"b":3}}</tool_call>', gold))
        self.assertFalse(bfcl_score('<tool_call>{"name":"sum.two","arguments":{"a":3,"b":3}}</tool_call>', gold))


if __name__ == "__main__":
    unittest.main()
