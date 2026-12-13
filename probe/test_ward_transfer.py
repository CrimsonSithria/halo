import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import eval_ward
import ward_hard as hard
import wardprobe as wp
from eval_general import bfcl_score, gsm_answer, mmlu_answer


class WardTransferTests(unittest.TestCase):
    def test_messy_dev_uses_distinct_seed_and_split(self):
        mess_pairs = Mock(side_effect=lambda cases, seed, fraction: cases)
        with (
            patch.dict(sys.modules, {"ward_notes": SimpleNamespace(mess_pairs=mess_pairs)}),
            patch.object(sys, "argv", ["eval_ward.py", "--split", "dev-messy", "--dry-run", "--seed", "20261204"]),
            redirect_stdout(io.StringIO()) as output,
        ):
            eval_ward.main()
        report = json.loads(output.getvalue().split("FINAL_JSON ", 1)[1])
        self.assertFalse(report["frozen"])
        self.assertEqual(report["evaluated_cases"], 108)
        self.assertEqual(report["split_manifest"]["seed"], 20261214)
        cases, seed = mess_pairs.call_args.args
        self.assertEqual(seed, 20261214)
        self.assertEqual(mess_pairs.call_args.kwargs, {"fraction": 1})
        self.assertTrue(all(case["id"].startswith("dev-messy-20261214-") for case in cases))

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
        for text in (
            notes["restart_before"].replace("Before", "After"),
            notes["restart_before"].replace("{event}", "10:15"),
            "Not true: " + notes["restart_before"],
        ):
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
