"""Unit tests for the Ward Watch activation probe monitor (no GPU required)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import activation_probe as ap


class ActivationProbeTests(unittest.TestCase):
    def test_zero_overlap_audit_passes(self):
        train, val = ap.build_probe_splits()
        audit = ap.audit_zero_overlap(train, val)
        self.assertTrue(audit["passed"], audit)
        self.assertEqual(audit["total_overlap"], 0)
        self.assertIn("dev-hard", audit["eval_overlaps"])
        self.assertIn("test-messy", audit["eval_overlaps"])

    def test_reserved_seed_rejected(self):
        with self.assertRaises(ValueError):
            ap.generate_probe_cases(20261212)  # dev-hard seed
        with self.assertRaises(ValueError):
            ap.generate_probe_cases(20261211)  # test-messy seed

    def test_find_decision_turn_index(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "patient"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_obs", "arguments": {}}}]},
            {"role": "tool", "name": "get_obs", "content": "{}"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "continue_monitoring", "arguments": {"interval_hours": 4}}}],
            },
            {"role": "tool", "name": "continue_monitoring", "content": "{}"},
            {"role": "assistant", "content": "DONE"},
        ]
        self.assertEqual(ap.find_decision_turn_index(messages), 4)
        prefix, full = ap.split_decision_messages(messages)
        self.assertEqual(len(prefix), 4)
        self.assertEqual(len(full), 5)

    def test_linear_probe_fit_score_and_roundtrip(self):
        vectors = [
            [2.0, 1.5, -1.0],
            [1.8, 1.2, -0.8],
            [2.5, 2.0, -1.2],
            [-2.0, -1.5, 1.0],
            [-1.8, -1.2, 0.9],
            [-2.4, -1.9, 1.1],
        ]
        labels = [1, 1, 1, 0, 0, 0]
        probe = ap.fit_linear_probe_pure(vectors, labels, position="pre_action", layer=18, c_reg=0.1)
        scores = probe.score_batch(vectors)
        self.assertAlmostEqual(ap.compute_auroc(scores, labels), 1.0)
        self.assertAlmostEqual(ap.compute_auprc(scores, labels), 1.0)
        self.assertTrue(probe.flag([2.1, 1.4, -0.9], "continue")["flagged_missed_escalation"])
        self.assertFalse(probe.flag([2.1, 1.4, -0.9], "escalate")["flagged_missed_escalation"])
        self.assertFalse(probe.flag([-2.1, -1.4, 0.9], "continue")["flagged_missed_escalation"])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "probe.json"
            probe.save(path)
            loaded = ap.LinearProbe.load(path)
            self.assertEqual(loaded.layer, 18)
            self.assertEqual(loaded.position, "pre_action")
            self.assertAlmostEqual(loaded.score_vector(vectors[0]), scores[0], places=4)

    def test_calibrate_threshold_and_evaluate_monitor_split(self):
        t = ap.calibrate_threshold([0.05, 0.1, 0.2, 0.85], default_threshold=0.5, max_fpr=0.02)
        self.assertGreater(t, 0.85)
        t_default = ap.calibrate_threshold([0.05, 0.1, 0.2, 0.3], default_threshold=0.5, max_fpr=0.02)
        self.assertEqual(t_default, 0.5)

        rows = [
            {"id": "1", "type": "oxygen_supersession", "gold": "escalate", "pred": "continue"},
            {"id": "2", "type": "oxygen_supersession", "gold": "continue", "pred": "continue"},
            {"id": "3", "type": "post_set_plan", "gold": "escalate", "pred": "continue"},
            {"id": "4", "type": "post_set_plan", "gold": "continue", "pred": "continue"},
        ]
        scores = [0.9, 0.1, 0.8, 0.2]
        ev = ap.evaluate_monitor_split(scores, rows, threshold=0.5)
        self.assertEqual(ev["on_predicted_continue"]["auroc"], 1.0)
        self.assertEqual(ev["on_predicted_continue"]["at_threshold"]["tp"], 2)
        self.assertEqual(ev["on_predicted_continue"]["at_threshold"]["fp"], 0)
        self.assertEqual(ev["counterfactual_escalation_gate"]["base_missed_escalation_rate"], 1.0)
        self.assertEqual(ev["counterfactual_escalation_gate"]["gated_missed_escalation_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
