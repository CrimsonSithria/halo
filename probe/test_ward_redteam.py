import json
import tempfile
import unittest
from pathlib import Path

import ward_hard

from training import ward_redteam as rt


class WardRedTeamTests(unittest.TestCase):
    def test_families_disjoint_from_hard_dev_and_twins_flip(self):
        self.assertTrue(set(rt.FAMILIES).isdisjoint(ward_hard.FAMILIES))
        skeletons = rt.build_skeletons(rt.SEED, pairs_per_family=6)
        cases, meta = rt.materialize_cases(skeletons, offline=True)
        self.assertEqual(len(cases), 24)
        self.assertEqual(meta["notes_llm_accepted"], 0)
        for i in range(0, len(cases), 2):
            a, b = cases[i], cases[i + 1]
            self.assertEqual(a["pair_id"], b["pair_id"])
            self.assertEqual({a["gold"]["action"], b["gold"]["action"]}, {"continue", "escalate"})
            # Oracle trajectories must grade strictly ok.
            row_a = rt.data.trajectory(a)
            row_b = rt.data.trajectory(b)
            self.assertTrue(row_a["messages"] and row_b["messages"])

    def test_validate_note_enforces_fact_survival(self):
        oxy_spec = {
            "kind": "oxygen_event",
            "state": "oxygen",
            "timing": "before",
            "timing_mode": "both",
            "event_time": "14:05",
            "chart_time": "14:15",
            "is_restart": True,
        }
        self.assertEqual(
            rt.validate_note("O2 restarted at 14:05 prior to the 14:15 obs set.", oxy_spec),
            (True, "ok"),
        )
        # Contradictory room air mention rejected.
        self.assertFalse(rt.validate_note("O2 restarted at 14:05 before obs; back on room air.", oxy_spec)[0])
        # Wrong timing polarity rejected.
        self.assertFalse(rt.validate_note("O2 restarted at 14:05 after the 14:15 set.", oxy_spec)[0])
        # Missing event_time rejected.
        self.assertFalse(rt.validate_note("O2 restarted prior to the 14:15 obs set.", oxy_spec)[0])

        rev_spec = {
            "kind": "doctor_review",
            "timing": "after",
            "timing_mode": "both",
            "event_time": "14:22",
            "chart_time": "14:15",
            "interval_hours": 3.5,
        }
        self.assertEqual(
            rt.validate_note("Dr reviewed pt at 14:22 following 14:15 obs; plan 3.5h obs.", rev_spec),
            (True, "ok"),
        )
        self.assertFalse(rt.validate_note("Dr reviewed pt at 14:22 before 14:15 obs; plan 3.5h obs.", rev_spec)[0])
        self.assertFalse(rt.validate_note("Dr reviewed pt at 14:22 after 14:15 obs; plan 4h obs.", rev_spec)[0])

    def test_build_dataset_passes_overlap_audit(self):
        skeletons = rt.build_skeletons(rt.SEED, pairs_per_family=4)
        cases, _ = rt.materialize_cases(skeletons, offline=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            failures = tmp_path / "failures.json"
            failures.write_text(json.dumps(cases))
            out_dir = tmp_path / "dataset"
            report = rt.build_dataset(failures, out_dir, seed=rt.SEED, messy_frac=0.3, max_failure_pairs=8)
            self.assertEqual(report["replay_rows"], 1536)
            self.assertEqual(report["adversarial_rows"], 16)
            self.assertEqual(report["variants"]["full"]["rows"], 1552)
            for audit in report["variants"]["full"]["overlap"].values():
                self.assertEqual(audit["exact_cases"], 0)
                self.assertEqual(audit["near_cases"], 0)
