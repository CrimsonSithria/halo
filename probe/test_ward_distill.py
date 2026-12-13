"""Unit tests for the DeepSeek V4 Pro distillation pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "probe"))

import eval_frontier as frontier  # noqa: E402
import wardprobe as wp  # noqa: E402

from training import ward_distill as wd  # noqa: E402


class _ReasoningOracleClient(frontier.OracleChatClient):
    """Offline mock teacher that emits concise clinical reasoning before decision tool calls."""

    def __init__(self, *, wrong_action: bool = False):
        self.wrong_action = wrong_action

    def chat(self, messages: list[dict], tools: list[dict], env: wp.Env | None = None) -> dict:
        assert env is not None
        calls = wp.oracle_next(env)
        if not calls:
            return {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "DONE"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 5},
            }
        has_decision = any(name in wd.DECISION_TOOLS for name, _ in calls)
        if self.wrong_action and any(name in wp.ACTION_TOOLS for name, _ in calls):
            calls = [("continue_monitoring", {"interval_hours": 4})]
        content = (
            "Checked chart timestamp against notes and local policy; taking the required clinical action."
            if has_decision
            else ""
        )
        return {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": content,
                        "tool_calls": [
                            {
                                "id": f"call_{i}",
                                "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)},
                            }
                            for i, (name, args) in enumerate(calls)
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 200, "completion_tokens": 40},
        }


class TestWardDistill(unittest.TestCase):
    def test_distill_pairs_opposite_actions_and_zero_overlap(self):
        pairs = wd.distill_hard_pairs(
            wd.SEED,
            o2_pairs=4,
            review_pairs=4,
            vital_pairs=4,
            composed_pairs=4,
            partial_pairs=4,
        )
        self.assertEqual(len(pairs), 20)
        for pair in pairs:
            self.assertEqual(len(pair), 2)
            self.assertNotEqual(pair[0]["gold"]["action"], pair[1]["gold"]["action"])
            for case in pair:
                self.assertNotIn("focused respiratory round", case["policy_text"].lower())
                self.assertNotIn("Local instruction:", case["policy_text"])
        audits = wd.audit_overlap([c for p in pairs for c in p])
        for split_name, report in audits.items():
            self.assertEqual(report["exact_cases"], 0, f"exact overlap on {split_name}")
            self.assertEqual(report["near_cases"], 0, f"near overlap on {split_name}")

    def test_rejection_sampling_keeps_strict_and_strips_teacher_prompt(self):
        pairs = wd.distill_hard_pairs(
            wd.SEED,
            o2_pairs=2,
            review_pairs=2,
            vital_pairs=1,
            composed_pairs=1,
            partial_pairs=1,
        )
        cases = [c for p in pairs for c in p]
        good_client = _ReasoningOracleClient(wrong_action=False)
        bad_client = _ReasoningOracleClient(wrong_action=True)

        rec = wd.distill_case(good_client, cases[0])
        self.assertTrue(rec["kept"])
        self.assertTrue(rec["strict_ok"])
        self.assertIsNotNone(rec["row"])
        sys_prompt = rec["row"]["messages"][0]["content"]
        self.assertNotIn("Reasoning format instructions:", sys_prompt)
        self.assertEqual(rec["row"]["messages"][-1]["content"], "DONE")
        self.assertTrue(any(m.get("content") for m in rec["row"]["messages"] if m.get("tool_calls")))

        # A case whose gold action is escalate or request_obs should be rejected when wrong_action=True.
        non_continue = next(c for c in cases if c["gold"]["action"] != "continue")
        bad_rec = wd.distill_case(bad_client, non_continue)
        self.assertFalse(bad_rec["kept"])
        self.assertIsNone(bad_rec["row"])
        self.assertEqual(bad_rec["reject_reason"], "not_strict_ok")

    def test_build_sft_arm_writes_valid_manifest_and_jsonl(self):
        pairs = wd.distill_hard_pairs(
            wd.SEED,
            o2_pairs=2,
            review_pairs=2,
            vital_pairs=1,
            composed_pairs=1,
            partial_pairs=1,
        )
        cases = [c for p in pairs for c in p]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "distill"
            rollouts = wd.run_distillation(
                cases, _ReasoningOracleClient(), out / "teacher_rollouts.jsonl", concurrency=1
            )
            manifest = wd.build_sft_arm(
                out,
                cases,
                rollouts,
                seed=wd.SEED,
                messy_frac=0.3,
                replay_pairs_per_family=4,
                distill_repeat=1,
            )
            self.assertEqual(manifest["distill_kept"], len(cases))
            self.assertEqual(manifest["distill_kept_complete_pairs"], len(pairs))
            self.assertEqual(manifest["variants"]["full"]["rows"], manifest["replay_rows"] + len(cases))
            for split_name, report in manifest["variants"]["full"]["overlap"].items():
                self.assertEqual(report["exact_cases"], 0, split_name)
                self.assertEqual(report["near_cases"], 0, split_name)


if __name__ == "__main__":
    unittest.main()
