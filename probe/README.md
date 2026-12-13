# Ward Watch evaluation

The cases and policies are synthetic. This is an evaluation, not clinical guidance.

```sh
python probe/wardprobe.py
python -m unittest discover -s probe
python probe/eval_ward.py --parser-self-test
python probe/eval_ward.py --dry-run --prompt plain careful
python probe/eval_ward.py --split dev --prompt plain careful --output dev-base.json
```

The last command uses the pinned public Qwen3-4B-Instruct-2507 checkpoint, in-process
Transformers and greedy decoding. Add `--adapter` (and `--adapter-revision` for a Hub
adapter) to compare an SFT model with the same settings. The default command
runs three fixed model seeds and reports the mean and population standard deviation.
With greedy decoding, variation between seeds may be zero; that is not a confidence
interval. The report includes the four trivial agents and an oracle sanity check.
Output optionally includes the score and diagnostics for each case.

Strict paired accuracy requires both twins to pass strict grading. Strict grading
requires the exact requested observation set, escalation level and monitoring interval,
with needed corrections made before action, no invented corrections and no extra
action calls. Loose accuracy compares only the primary action. The ignored-note-fact
rate is a rule-based proxy: a missing correction or a failed action detail on a
case with another actionable note/order fact. Token usage counts actual generated
and non-padding input tokens across all model turns; scripted baselines use no model.
Qwen must emit Hermes `<tool_call>` tags: a bare tool name and JSON in final
text is logged as malformed, not executed as a patient-review action.

`ward_splits.json` freezes the generator seeds, case counts and canonical SHA-256
fingerprints for dev, test-fresh, test-hospitals, test-situations and test-messy. Evaluation
fails if a frozen split changes. Use dev for all iteration and keep the tests
untouched. To evaluate another judge-chosen fresh seed, pass `--split test-fresh
--data-seed N`; the report records the new hash instead of treating it as the frozen
test. Use `--limit-pairs N` for smoke runs only; it records the exact subset hash.
The paraphrased holdout and Healthcare Escalation Bench are separate planned
evaluation surfaces, not part of these synthetic splits.

Use `--split test-messy` to evaluate the frozen noisy note holdout. Half of its
twin pairs use shorthand, typos, and run-on written notes; half use simulated
dictation mistakes such as homophones, filler words, and merged or split words.
The seed is disjoint from training and the other frozen splits. Both twins use
the same style, and identical notes at the same time get identical edits. The
generator checks each note's content against the original after normalizing
approved spellings, abbreviations and transcription variants. Values, units,
drug names, times, and negation stay recoverable: it never substitutes a
different value (for example, fifteen for fifty). Only note text changes.
