# Unseen-policy test split

`test-unseen-policy` (`probe/ward_unseen.py`, frozen in `probe/ward_unseen.json`: seed 20261213, 120 cases, 60 pairs) asks whether the entries follow a written policy they have never seen, rather than the one they were trained on. It was built and scored once on Dec 13, after both entries were locked, and nothing was tuned on it.

What is new relative to every training run and every earlier split:

- **Wording.** A new protocol document ("WARD 7B LOCAL PROTOCOL") with its own section order, headings and phrasing. Its heading and its sentences appear in no training row.
- **Numbers.** Every threshold and interval sits outside the ranges the training hospitals used: medium from 4 or 6, emergency from 6, 8 or 9, low-score sets every 2 or 6 hours, score-0 sets every 6 or 24 hours, urgent repeats every 15 minutes or 2 hours, and 30% or 50% grace.
- **Rules.** Two of the four wards change what the medium range requires. In `medium_request` the nurse in charge reviews and a repeat set is requested instead of paging the doctor; in `medium_emergency` the medium range is an emergency call. The rule engine labels both deterministically (`ward_unseen.decide`). Twelve "policy twin" pairs give the same patient record to a standard ward and to one of these wards.
- **Overlap.** No case's latest observation set appears in either training dataset, and no case repeats one in the earlier dev or test splits.

Scoring: `probe/eval_ward.py --split test-unseen-policy --prompt plain --seed 20261204`, one greedy seed (earlier repeated greedy seeds were identical), one HF Job on one H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with Hub credentials removed. The Ministral rows ran from the `ft-ministral` branch's `probe/`.

| Model | Right decision (pairs) | Strict (pairs) | Malformed calls |
| --- | ---: | ---: | ---: |
| Qwen3-4B base | 21.7% | 1.7% | 51 |
| `ft-hf` entry | 88.3% | 73.3% | 0 |
| Ministral-3-8B base | 40.0% | 8.3% | 12 |
| `ft-mistral` entry | 90.0% | 76.7% | 0 |

Strict pairs by ward rule:

| Ward rule | Pairs | Qwen base | `ft-hf` | Ministral base | `ft-mistral` |
| --- | ---: | ---: | ---: | ---: | ---: |
| standard rule, new wording and numbers | 24 | 0 | 22 | 3 | 18 |
| new medium rule: request instead of page | 12 | 0 | 8 | 0 | 10 |
| new medium rule: emergency | 12 | 0 | 7 | 1 | 8 |
| policy twins, request vs standard | 6 | 0 | 4 | 1 | 4 |
| policy twins, emergency vs standard | 6 | 1 | 3 | 0 | 6 |

On the cases where the new medium rule changes the gold action, `ft-hf` is strictly right on 10 of 15 (request) and 5 of 9 (emergency), and `ft-mistral` on 11 of 15 and 8 of 9. Both entries keep most of their gain on a policy they never saw, and lose about 20 points of strict accuracy against the familiar-policy tests. The losses concentrate on rules that contradict their training.
