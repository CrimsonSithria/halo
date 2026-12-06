import copy
import random
import unittest

from training import ward_data as data


class WardTrainingTests(unittest.TestCase):
    def test_oracle_trajectory_keeps_tool_calls_and_results(self):
        pair = data.wp.build_pair(random.Random(42), "value_in_note_low", 0)
        case = pair[1]
        case["policy"] = data.splits.hospital(0)
        case = next(data.choose([case], "full", 42))
        row = data.trajectory(case)
        calls = [c["function"]["name"] for m in row["messages"] for c in m.get("tool_calls", [])]
        self.assertIn("rescore", calls)
        self.assertEqual(len(calls), sum(m["role"] == "tool" for m in row["messages"]))
        self.assertEqual(row["messages"][-1], {"role": "assistant", "content": "DONE"})

    def test_no_notes_removes_evidence_but_keeps_active_order(self):
        case = data.wp.build_pair(random.Random(42), "order_extra_obs", 0)[1]
        case["policy"] = data.splits.hospital(0)
        removed = next(data.choose([case], "no-notes", 42))
        self.assertEqual(removed["notes"], [])
        self.assertEqual(removed["gold"]["request_items"], ["urine_output"])
        self.assertTrue(case["notes"])

    def test_paraphrasing_does_not_change_actionable_evidence(self):
        case = data.wp.build_pair(random.Random(42), "oxygen_uncharted", 0)[1]
        original = copy.deepcopy(case)
        data.replace_fillers(case)
        self.assertEqual(case["facts"], original["facts"])
        self.assertEqual(data.wp.decide(case), data.wp.decide(original))
        self.assertTrue(any(n in case["notes"] for n in original["notes"]
                            if n["text"] not in data.NEUTRAL_FILLER))


if __name__ == "__main__":
    unittest.main()
