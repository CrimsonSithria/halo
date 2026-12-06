import unittest

import ward_hard

from training.ward_round2 import FAMILIES, SEED, clean_cases, data, mess_pairs, transfer_pairs


class WardRound2Tests(unittest.TestCase):
    def test_families_are_distinct_and_twins_flip_one_input(self):
        self.assertTrue(set(FAMILIES).isdisjoint(ward_hard.FAMILIES))
        for a, b in transfer_pairs(SEED, 9):
            self.assertEqual(a["chart"], b["chart"])
            self.assertNotEqual(a["gold"]["action"], b["gold"]["action"])
            if a["group"] == "policy_flip":
                self.assertEqual(a["notes"], b["notes"])
                self.assertNotEqual(a["policy_text"], b["policy_text"])
            else:
                self.assertEqual(a["policy_text"], b["policy_text"])
                self.assertEqual(a["notes"][:-1], b["notes"][:-1])
                self.assertNotEqual(a["notes"][-1]["text"], b["notes"][-1]["text"])
            for case in (a, b):
                data.trajectory(case)

    def test_noise_is_paired_and_only_changes_note_text(self):
        clean = clean_cases(SEED, 5)
        noisy = mess_pairs(clean, SEED, 0.3)
        self.assertEqual(sum(a is not b for a, b in zip(clean, noisy, strict=True)), 18)
        for i in range(0, len(clean), 2):
            self.assertEqual(clean[i] is noisy[i], clean[i + 1] is noisy[i + 1])
        for a, b in zip(clean, noisy, strict=True):
            self.assertEqual({**a, "notes": b["notes"]}, b)
            self.assertEqual([n["time"] for n in a["notes"]], [n["time"] for n in b["notes"]])
