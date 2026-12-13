"""Unit tests for the temporal-ordering Ward Watch SFT dataset generator."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "probe"))

from training import ward_round2 as r2  # noqa: E402
from training import ward_temporal as wt  # noqa: E402


class TestWardTemporal(unittest.TestCase):
    def test_pairs_have_opposite_actions_and_valid_oracles(self):
        pairs = wt.temporal_pairs(wt.SEED, o2_pairs=8, review_pairs=8, vital_pairs=5, composed_pairs=4)
        self.assertEqual(len(pairs), 25)
        for pair in pairs:
            self.assertEqual(len(pair), 2)
            actions = {c["gold"]["action"] for c in pair}
            self.assertEqual(actions, {"continue", "escalate"})
            for case in pair:
                row = r2.data.trajectory(case)
                self.assertEqual(row["id"], case["id"])
                self.assertEqual(row["messages"][-1]["content"], "DONE")
                self.assertNotIn("Local instruction:", case["policy_text"])

    def test_write_arm_zero_overlap_and_messy_fact_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "arm"
            pairs = wt.temporal_pairs(wt.SEED, o2_pairs=8, review_pairs=8, vital_pairs=5, composed_pairs=4)
            r2.write_arm(
                out,
                [case for pair in pairs for case in pair],
                wt.SEED,
                0.3,
                wt.FAMILIES,
                replay_seed=r2.SEED,
                replay=r2.clean_cases(r2.SEED, 8),
                render=r2.data.trajectory,
            )
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["data_seed"], wt.SEED)
            self.assertEqual(manifest["variants"]["full"]["rows"], 50 + 96)
            for split_name, report in manifest["variants"]["full"]["overlap"].items():
                self.assertEqual(report["exact_cases"], 0, f"exact overlap on {split_name}")
                self.assertEqual(report["near_cases"], 0, f"near overlap on {split_name}")
            self.assertGreater(manifest["messy_rows"], 0)


if __name__ == "__main__":
    unittest.main()
