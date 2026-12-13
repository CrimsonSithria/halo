import unittest

from training import ward_grpo as grpo


def play(episode, reason):
    while calls := grpo.wp.oracle_next(episode.env):
        episode.malformed += grpo.take_turn(episode, f"{reason}\n{grpo.runner.write_hermes(calls)}")
    grpo.take_turn(episode, "DONE")
    return grpo.score(episode)


class WardGRPOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = grpo.cases_for(grpo.SEED, 3, 0.3)

    def test_fresh_twins_and_noise(self):
        clean = grpo.cases_for(grpo.SEED, 3, 0)
        self.assertEqual(self.cases, grpo.cases_for(grpo.SEED, 3, 0.3))
        self.assertEqual(set(grpo.prior.FAMILIES), {case["type"] for case in self.cases})
        self.assertFalse(set(grpo.eval_ward.ward_hard.FAMILIES) & {case["type"] for case in self.cases})
        self.assertEqual(sum(a["notes"] != b["notes"] for a, b in zip(clean, self.cases, strict=True)), 8)
        self.assertEqual([case["gold"] for case in clean], [case["gold"] for case in self.cases])

    def test_consistency_is_secondary_and_parser_checks_claims(self):
        for case in self.cases:
            with self.subTest(case=case["id"]):
                reason = grpo.prior.reason(case)
                self.assertEqual(play(grpo.branch(case, "first", "plain"), reason), 1.2)
                self.assertEqual(play(grpo.branch(case, "first", "plain"), ""), 1.0)
                wrong_time = grpo.wp.fmt(case["chart"]["time"] + 1)
                self.assertEqual(
                    play(
                        grpo.branch(case, "first", "plain"),
                        reason.replace(grpo.wp.fmt(case["chart"]["time"]), wrong_time),
                    ),
                    1.0,
                )
                episode = grpo.branch(case, "first", "plain")
                grpo.take_turn(episode, reason + "\nDONE")
                self.assertEqual(grpo.score(episode), 0.0)

    def test_malformed_cannot_earn_reward_even_if_actions_are_correct(self):
        episode = grpo.branch(self.cases[0], "first", "plain")
        episode.malformed += grpo.take_turn(episode, "<tool_call>bad</tool_call>")
        self.assertEqual(play(episode, grpo.prior.reason(episode.case)), -1.0)

    def test_post_call_reasoning_does_not_count(self):
        case = next(case for case in self.cases if not case["facts"].get("corrections"))
        episode = grpo.branch(case, "first", "plain")
        tool_call = grpo.runner.write_hermes(grpo.wp.oracle_next(episode.env))
        grpo.take_turn(episode, tool_call + "\n" + grpo.prior.reason(case))
        grpo.take_turn(episode, "DONE")
        self.assertEqual(grpo.score(episode), 1.0)

    def test_transplanted_twin_actions_and_claims_are_scored_on_current_case(self):
        case = next(case for case in self.cases if case.get("review_evidence"))
        twin = next(c for c in self.cases if c["pair_id"] == case["pair_id"] and c["id"] != case["id"])
        texts = [
            grpo.prior.reason(c)
            + "\n"
            + grpo.runner.write_hermes(grpo.wp.oracle_next(grpo.branch(c, "first", "plain").env))
            for c in (case, twin)
        ]
        rewards = []
        for text in [texts[0], *grpo.counterfactuals(*texts)]:
            episode = grpo.branch(case, "first", "plain")
            episode.malformed += grpo.take_turn(episode, text)
            grpo.take_turn(episode, "DONE")
            rewards.append(grpo.score(episode))
        self.assertEqual(rewards, [1.2, 0.0, 0.0, 1.0])
