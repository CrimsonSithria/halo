"""Unit tests for the explicit verify-loop dataset generator and agreement checker."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "probe"))

from training import ward_verify as wv  # noqa: E402


class WardVerifyTests(unittest.TestCase):
    def test_contrast_pairs_flip_and_avoid_dev_hard_scopes(self):
        pairs = wv.verify_contrast_pairs(wv.SEED, oxygen_pairs=8, review_pairs=8, partial_pairs=4)
        self.assertEqual(len(pairs), 20)
        for pair in pairs:
            self.assertEqual(len(pair), 2)
            a, b = pair
            self.assertNotEqual(a["gold"]["action"], b["gold"]["action"])
            for case in pair:
                self.assertNotEqual(case["chart"].get("observation_scope"), "focused respiratory round")
                self.assertFalse(case["policy"]["id"].startswith("transfer-"))
                row = wv.render_verify_trajectory(case)
                mutating = 0
                for msg in row["messages"]:
                    if msg["role"] == "assistant" and msg.get("tool_calls"):
                        calls = [
                            (c["function"]["name"], json.loads(c["function"]["arguments"])) for c in msg["tool_calls"]
                        ]
                        if calls[0][0] not in ("get_obs", "get_notes", "get_orders"):
                            mutating += 1
                            check = wv.check_reasoning_agreement(msg["content"], calls)
                            self.assertTrue(check["has_timeline"], msg["content"])
                            self.assertTrue(check["agreed"], f"{case['id']}: {check}")
                self.assertGreaterEqual(mutating, 1)

    def test_reasoning_agreement_catches_mismatch(self):
        text = (
            "Timeline:\n"
            "- Obs: set 14:00, now 14:15, score 3 (low_medium), complete.\n"
            "- Oxygen/corrections: no oxygen supersession or chart correction applies at 14:00.\n"
            "- Doctor review: doctor review before set does not cover this set.\n"
            "- Action: escalate(urgent)."
        )
        ok = wv.check_reasoning_agreement(text, [("escalate", {"level": "urgent", "message": "x"})])
        self.assertTrue(ok["agreed"])
        bad = wv.check_reasoning_agreement(text, [("continue_monitoring", {"interval_hours": 2, "reason": "x"})])
        self.assertFalse(bad["agreed"])

    def test_small_write_arm_has_zero_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "arm"
            pairs = wv.verify_contrast_pairs(wv.SEED, oxygen_pairs=4, review_pairs=4, partial_pairs=2)
            wv.prior.write_arm(
                out,
                [case for pair in pairs for case in pair],
                wv.SEED,
                0.3,
                wv.FAMILIES,
                render=wv.render_verify_trajectory,
            )
            manifest = json.loads((out / "manifest.json").read_text())
            for split_name, report in manifest["variants"]["full"]["overlap"].items():
                self.assertEqual(report["exact_cases"], 0, split_name)
                self.assertEqual(report["near_cases"], 0, split_name)


if __name__ == "__main__":
    unittest.main()
