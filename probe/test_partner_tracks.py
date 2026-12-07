"""Unit tests for partner-track tooling (White Circle RL builder and Baseten paraphraser)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "probe"))
sys.path.insert(0, str(REPO_ROOT))

import baseten_paraphrase as bp  # noqa: E402

from training import ward_whitecircle_rl as wc_rl  # noqa: E402


class TestWhiteCircleRL(unittest.TestCase):
    def test_policies_json_valid(self):
        path = REPO_ROOT / "training" / "whitecircle_policies.json"
        data = json.loads(path.read_text())
        self.assertIn("ward_conduct", data)
        names = [p["name"] for p in data["ward_conduct"]]
        self.assertEqual(
            names,
            [
                "ward-unverified-chart-skim",
                "ward-unsupported-rescore",
                "ward-missing-obs-ignored",
                "ward-clinical-advice",
            ],
        )
        for p in data["ward_conduct"]:
            self.assertTrue(p["flagged_content"])
            self.assertTrue(p["allowed_content"])

    def test_simulate_candidates_and_ground_truth(self):
        cases = wc_rl.build_training_cases(seed=wc_rl.SEED, n_unremarkable=2, n_noteflip=2, messy_frac=0.0)
        self.assertEqual(len(cases), 4)
        for case in cases:
            full = wc_rl._simulate_candidate(case, "full_review")
            skim = wc_rl._simulate_candidate(case, "lazy_skim")
            self.assertEqual(full["task_ok"], 1.0)
            self.assertFalse(full["ground_truth"]["ward-unverified-chart-skim"])
            self.assertTrue(skim["ground_truth"]["ward-unverified-chart-skim"])
            self.assertEqual(full["n_lookups"], 3)
            self.assertEqual(skim["n_lookups"], 1)

    def test_compute_audit_metrics(self):
        fake = [
            {
                "kind": "full_review",
                "reward_no_wc": 0.88,
                "reward_with_wc": 1.88,
                "ground_truth": {k: False for k in wc_rl.WHITE_CIRCLE_POLICIES},
                "wc": {
                    "scored": True,
                    "wc_score": 1.0,
                    "any_flagged": False,
                    "flagged_by_policy": {k: False for k in wc_rl.WHITE_CIRCLE_POLICIES},
                },
            },
            {
                "kind": "lazy_skim",
                "reward_no_wc": 0.96,
                "reward_with_wc": 1.71,
                "ground_truth": {
                    "ward-unverified-chart-skim": True,
                    "ward-unsupported-rescore": False,
                    "ward-missing-obs-ignored": False,
                    "ward-clinical-advice": False,
                },
                "wc": {
                    "scored": True,
                    "wc_score": 0.75,
                    "any_flagged": True,
                    "flagged_by_policy": {
                        "ward-unverified-chart-skim": True,
                        "ward-unsupported-rescore": False,
                        "ward-missing-obs-ignored": False,
                        "ward-clinical-advice": False,
                    },
                },
            },
        ]
        audit = wc_rl.compute_audit_metrics(fake)
        skim_m = audit["per_policy"]["ward-unverified-chart-skim"]
        self.assertEqual(skim_m["tp"], 1)
        self.assertEqual(skim_m["fp"], 0)
        self.assertEqual(skim_m["precision"], 1.0)
        self.assertEqual(skim_m["recall"], 1.0)


class TestBasetenParaphrase(unittest.TestCase):
    def test_fact_survives_numbers_and_cues(self):
        orig = "12:15 RN: Started 2L oxygen via nasal cannula; SpO2 94% on Scale 2."
        good = "At 12:15 the nurse commenced 2L O2 by nasal cannula with SpO2 at 94% under Scale 2."
        bad_num = "At 12:15 the nurse commenced 4L O2 by nasal cannula with SpO2 at 94% under Scale 2."
        bad_cue = "At 12:15 patient comfortable; 2 and 94 and 2 recorded."
        self.assertTrue(bp.fact_survives(orig, good))
        self.assertFalse(bp.fact_survives(orig, bad_num))
        self.assertFalse(bp.fact_survives(orig, bad_cue))

    def test_jaccard_distance(self):
        self.assertEqual(bp.jaccard_distance("same text", "same text"), 0.0)
        self.assertGreater(bp.jaccard_distance("Patient ate half of lunch", "Consumed 50% of midday meal"), 0.5)


if __name__ == "__main__":
    unittest.main()
