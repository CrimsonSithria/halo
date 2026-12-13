"""Unit tests for hard temporal-ordering GRPO rollout collection and scoring."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "probe"))

from training import ward_temporal as wt  # noqa: E402
from training import ward_temporal_grpo as tgrpo  # noqa: E402


def play_oracle(episode):
    while calls := tgrpo.wp.oracle_next(episode.env):
        episode.malformed += tgrpo.take_turn(episode, tgrpo.runner.write_hermes(calls))
    tgrpo.take_turn(episode, "DONE")
    return tgrpo.score(episode)


class TestWardTemporalGRPO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = tgrpo.cases_for(
            tgrpo.SEED,
            o2_pairs=4,
            review_pairs=4,
            vital_pairs=2,
            composed_pairs=2,
            messy_frac=0.3,
        )

    def test_fresh_cases_families_and_zero_overlap(self):
        self.assertEqual(len(self.cases), 24)
        self.assertEqual(set(wt.FAMILIES), {c["type"] for c in self.cases})
        reports = tgrpo.audit(self.cases)
        for split_name, rep in reports.items():
            self.assertEqual(rep["exact_cases"], 0, f"exact overlap on {split_name}")
            self.assertEqual(rep["near_cases"], 0, f"near overlap on {split_name}")

    def test_reserved_seed_rejected(self):
        with self.assertRaises(ValueError):
            tgrpo.cases_for(wt.SEED, o2_pairs=1, review_pairs=1, vital_pairs=1, composed_pairs=1)
        with self.assertRaises(ValueError):
            tgrpo.cases_for(
                tgrpo.eval_ward.ward_hard.SEED, o2_pairs=1, review_pairs=1, vital_pairs=1, composed_pairs=1
            )

    def test_reward_levels(self):
        for case in self.cases[:6]:
            ep = tgrpo.branch(case, "first", "plain")
            self.assertEqual(play_oracle(ep), 1.0)

        ep_mal = tgrpo.branch(self.cases[0], "first", "plain")
        ep_mal.malformed += tgrpo.take_turn(ep_mal, "<tool_call>{bad}</tool_call>")
        self.assertEqual(play_oracle(ep_mal), -1.0)

        ep_done = tgrpo.branch(self.cases[0], "first", "plain")
        tgrpo.take_turn(ep_done, "DONE")
        self.assertEqual(tgrpo.score(ep_done), 0.0)

    def test_after_rescore_branch_executes_rescore(self):
        corr_case = next(c for c in self.cases if c["facts"].get("corrections"))
        ep = tgrpo.branch(corr_case, "after_rescore", "plain")
        self.assertTrue(ep.env.corrections)
        self.assertEqual(play_oracle(ep), 1.0)


if __name__ == "__main__":
    unittest.main()
