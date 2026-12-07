import unittest

import eval_frontier


class WardFrontierTests(unittest.TestCase):
    def test_parse_openai_tool_calls_handles_valid_and_malformed(self):
        msg = {
            "content": "checking",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_obs", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": "rescore", "arguments": "{bad"}},
                {"id": "c3", "type": "function", "function": {"name": "get_notes", "arguments": "[1, 2]"}},
                {"id": "c4", "type": "function", "function": {"name": "", "arguments": "{}"}},
            ],
        }
        content, calls, malformed = eval_frontier.parse_openai_tool_calls(msg)
        self.assertEqual(content, "checking")
        self.assertEqual(calls, [("c1", "get_obs", {})])
        self.assertEqual(malformed, 3)

    def test_compute_cost_usd(self):
        pricing = {"prompt": 1e-6, "completion": 4e-6, "input_cache_read": 2e-7}
        cost = eval_frontier.compute_cost_usd(1000, 500, 400, pricing)
        self.assertAlmostEqual(cost, 600 * 1e-6 + 400 * 2e-7 + 500 * 4e-6)
        self.assertIsNone(eval_frontier.compute_cost_usd(100, 50, 0, {}))

    def test_oracle_dry_run_passes_all_dev_splits(self):
        client = eval_frontier.OracleChatClient()
        for split_name in ("dev", "dev-messy", "dev-hard"):
            cases, _ = eval_frontier.load_cases(split_name, None, limit_pairs=2)
            rows = eval_frontier.run_split(client, cases, "plain", max_turns=7, concurrency=1)
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(r["strict_ok"] for r in rows))


if __name__ == "__main__":
    unittest.main()
