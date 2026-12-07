import unittest
from unittest.mock import patch

from training.ward_retention_mix import audit


class WardRetentionMixTests(unittest.TestCase):
    def test_overlap_blocks_shared_passage_in_longer_training_prompt(self):
        passage = "Here is a passage with ten separate words for comparison."
        rows = [{"messages": [{"content": f"Summarize the following: {passage}"}]}]
        with (
            patch("training.ward_retention_mix.cases", return_value=[("ifeval", [{"prompt": passage}])]),
            patch("builtins.print"),
            self.assertRaisesRegex(ValueError, "shares text"),
        ):
            audit(rows)

    def test_disjoint_prompts_pass(self):
        rows = [{"messages": [{"content": "Summarize the story about a crow."}]}]
        with (
            patch("training.ward_retention_mix.cases", return_value=[("ifeval", [{"prompt": "Write a limerick."}])]),
            patch("builtins.print"),
        ):
            self.assertEqual(audit(rows), {"ifeval": {"items": 1, "exact": 0, "shared_10grams": 0}})
