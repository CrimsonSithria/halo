# Ward Watch transfer and capability checks

Original dev is a template-learning check, not a generalization gate. No adapter
was selected or trained on any of the checks below.

| Ward split | Data seed | What changes |
| --- | ---: | --- |
| Fresh | 20261210 | New patients from the original generator; use `--split test-fresh --data-seed 20261210`, not the original frozen test |
| `dev-hard` | 20261212 | New policies and language; note twins for oxygen supersession and doctor review timing, policy twins for an allowed focused partial set |
| `dev-messy` | 20261214 | New generator cases with the written and dictated noise from PR #5, applied to whole pairs |
| `test-messy` | 20261211 | The separate frozen split in PR #5; evaluated only by explicit request, not used to choose a new training recipe |

The harder dev-side split has 54 pairs, 18 per family. Each note twin differs in
one note, and each policy twin differs only in the allowed-partial policy.
Baseten GPT-OSS 120B supplied 15 of the 18 archived note rewrites; three timing
phrases use deterministic rewrites after Baseten returned unchanged text or
violated the output/fact contract. The validator checks anchors, polarity and
placeholders before expanding any timestamp or interval. The full training arm
had zero exact and zero near duplicates with hard dev (maximum visible-episode
trigram Jaccard 0.1978 at a 0.90 cutoff), and zero shared individual note texts.
This is synthetic transfer, not clinical validation; only the scopes and
changes in the generator are covered.

The messy dev-side split uses PR #5's `ward_notes.py` (source
`79cadb54122728502c0457e38df310af616ae7c1`). Its 108 cases have SHA-256
`2fc8f300eb64f4f431e1318a5787fb6e349909297dcc45466f3a1260e4d263e5`.
Against the full training arm it had zero exact matches, zero near matches
(maximum Jaccard 0.1911), and zero shared individual note texts.

For the next SFT ablation, compare `--messy-frac 0.3` against `0` at the same
training seed and row count. PR #5 applies noise to whole pairs and balances
written and dictated notes. Compare on dev-messy and dev-hard, not test-messy;
rerun the contamination and general capability checks before selecting an adapter.

Reproduce the Ward eval on the pinned Halo image:

```sh
python probe/eval_ward.py --split dev-hard --seed 20261204 20261205 20261206 \
  --prompt plain careful --output /outputs/base-dev-hard.json
python probe/eval_ward.py --split dev-hard --seed 20261204 20261205 20261206 \
  --prompt plain careful --adapter /path/to/adapter --output /outputs/tuned-dev-hard.json
```

The four general capability screens use matching inputs and greedy decoding for
the base and adapter. IFEval uses the pinned upstream lm-evaluation-harness
checker; MMLU-Pro uses 20 fixed items per category and direct option-letter
answers; GSM8K uses 200 fixed test items and exact extracted numeric answers;
BFCL uses 100 BFCL v3 single-call Python items and checks the Hermes call against
the released function and acceptable argument values. This BFCL screen does not
execute tools or reproduce the whole leaderboard; the subset scores are not
leaderboard results. The experiment command `bash probe/run_general.sh` installs
isolated auxiliary IFEval scorer dependencies; it is not the submission's
no-install Ward eval command.
