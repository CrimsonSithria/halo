import unittest

from eval_general import bfcl_score
from run_model import clean_output, mistral_ward_template, parse_mistral, tool_format_for, write_mistral


class MinistralTests(unittest.TestCase):
    def test_native_multi_call_round_trip(self):
        calls = [("get_obs", {}), ("rescore", {"corrections": {"note": "[TOOL_CALLS]"}})]
        text = clean_output("Checking. " + write_mistral(calls) + "</s><pad>", "mistral", "<pad>")
        self.assertEqual(parse_mistral(text), ("Checking.", calls, 0))

    def test_malformed_call_does_not_swallow_later_calls(self):
        text = '[TOOL_CALLS]oops[ARGS]{"x":[[TOOL_CALLS]get_notes[ARGS]{}'
        self.assertEqual(parse_mistral(text), ("", [("get_notes", {})], 1))
        self.assertEqual(parse_mistral("[TOOL_CALLS]oops[ARGS][]"), ("", [], 1))

    def test_bfcl_proxy_uses_native_parser_without_changing_gold(self):
        gold = {"lookup": {"q": ["yes"]}}
        native = write_mistral([("lookup", {"q": "yes"})])
        self.assertTrue(bfcl_score(native, gold, parse_mistral))
        self.assertFalse(bfcl_score(native, gold))
        self.assertEqual(tool_format_for("mistralai/Ministral-3-8B-Instruct-2512-BF16"), "mistral")
        self.assertEqual(tool_format_for("Qwen/Qwen3-4B-Instruct-2507"), "hermes")

    def test_template_rejects_an_unknown_tool_result_expression(self):
        with self.assertRaises(ValueError):
            mistral_ward_template("unrecognized template")
