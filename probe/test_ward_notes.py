import random
import unittest

import ward_splits
import wardprobe
from ward_notes import mess_note, mess_pairs, verify_note_facts

from training import ward_data


class WardNotesTests(unittest.TestCase):
    def test_fact_guard_rejects_changes(self):
        for clean, corrupt in (
            ("Respiratory rate 15 per minute.", "RR 50 per minute"),
            ("Oxygen 2 L/min at 15:30.", "oxygen 2 mL/min at 15:30"),
            ("Oxygen 2 L/min at 15:30.", "oxygen 2 L/min at 15:50"),
            ("Temperature 36.5.", "temp 365"),
            ("Regular paracetamol.", "regular ibuprofen"),
            ("No new confusion.", "new confusion"),
            ("Oxygen stopped at 15:30.", "oxygen at 15:30"),
            ("Target oxygen saturation 88–92%.", "target oxygen sat 88–92"),
        ):
            with self.subTest(corrupt=corrupt), self.assertRaisesRegex(ValueError, "Note content changed"):
                verify_note_facts(clean, corrupt)

    def test_styles_change_text_but_leave_evidence(self):
        clean = "Manual blood pressure 96/53 at 16:05. Not transferred to the chart."
        self.assertEqual(
            mess_note(clean, "written", random.Random(1)), "manual bp 96/53 at 16:05 not transferred to the chart"
        )
        self.assertEqual(
            mess_note(clean, "dictation", random.Random(1)),
            "Manual blood pressure 96/53 at 16:05 Not transferred too the chart",
        )

    def test_fraction_keeps_twins_and_preserves_training_calls(self):
        clean = ward_splits.generate("test-fresh", 9183)[:8]
        noisy = mess_pairs(clean, 9183, fraction=0.5)
        self.assertEqual(noisy, mess_pairs(clean, 9183, fraction=0.5))
        self.assertEqual(sum(c != n for c, n in zip(clean, noisy, strict=True)), 4)
        for a, b in zip(range(0, 8, 2), range(1, 8, 2), strict=True):
            self.assertEqual(clean[a] != noisy[a], clean[b] != noisy[b])
        for before, after in zip(clean, noisy, strict=True):
            self.assertEqual({**before, "notes": after["notes"]}, after)
            self.assertEqual(wardprobe.decide(before), wardprobe.decide(after))
            self.assertEqual(
                [(n["time"], n["author"]) for n in before["notes"]], [(n["time"], n["author"]) for n in after["notes"]]
            )
            for source, transformed in zip(before["notes"], after["notes"], strict=True):
                verify_note_facts(source["text"], transformed["text"])
            traces = [ward_data.trajectory(case)["messages"] for case in (before, after)]
            self.assertEqual(*[[m["tool_calls"] for m in trace if "tool_calls" in m] for trace in traces])

    def test_held_out_split_perturbs_every_case_and_keeps_label(self):
        split = "test-messy"
        noisy, frozen = ward_splits.load(split)
        seed = frozen["seed"]
        self.assertNotIn(seed, (ward_data.TRAIN_SEED, ward_data.FRESH_SEED))
        self.assertEqual(len(set(ward_splits.SPLIT_SEEDS.values())), len(ward_splits.SPLIT_SEEDS))
        clean = ward_splits.generate("test-fresh", seed)
        self.assertEqual(len(clean), len(noisy))
        for before, after in zip(clean, noisy, strict=True):
            self.assertNotEqual(before["notes"], after["notes"])
            self.assertEqual(before["gold"], after["gold"])
            self.assertEqual([n["time"] for n in before["notes"]], [n["time"] for n in after["notes"]])
            self.assertEqual([n["author"] for n in before["notes"]], [n["author"] for n in after["notes"]])
            for source, transformed in zip(before["notes"], after["notes"], strict=True):
                verify_note_facts(source["text"], transformed["text"])


if __name__ == "__main__":
    unittest.main()
