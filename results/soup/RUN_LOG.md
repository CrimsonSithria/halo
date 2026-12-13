# Reasoned3k adapter soup (Dec 13)

Inputs: three Qwen3-4B LoRA adapters from the `reasoned3k` candidate (Round 2 messy data plus 3,000 synthetic rows that state the evidence before each action), training seeds 1, 3 and 4. Alone they scored dev-hard 96.3%, 44.4% and 55.6% and regressed test-fresh to 93-94%. Seed 2's adapter was not kept.

`training/merge_lora_soup.py` stacks the adapters' A matrices and their weighted, scaled B matrices along the rank axis, so the merged update is exactly the weighted sum (checked: merging the locked adapter alone reproduces its update with zero error). `soup` weights the three runs equally (rank 192). `blend25`, `blend50` and `blend75` add the locked `ft-hf` adapter at 25%, 50% and 75% with the soup making up the rest (rank 256).

Scoring: `probe/eval_ward.py`, plain prompt, one greedy seed (20261204), HF Jobs on one H200 in `hopper-1.3.0`; general screens with `probe/run_general.sh` on identical items (base re-run in the same job). Jobs: `soup-screen` and `soup-gate`.

| Split | Locked `ft-hf` | soup | blend25 | blend50 | blend75 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dev | 100.0% | 96.3% | | | |
| dev-messy | 96.3% | 98.1% | | | |
| dev-hard | 24.1% | 81.5% | 20.4% | 11.1% | 16.7% |
| test-fresh | 98.1% | 94.4% | 98.1% | 98.1% | 98.1% |
| test-hospitals | 90.7% | 98.1% | 98.1% | 96.3% | 96.3% |
| test-messy | 98.1% | 98.1% | | | |
| test-situations | 5/6 | 3/6 | | | |
| test-unseen-policy | 73.3% | 86.7% | | | |

Soup dev-hard by family: `oxygen_supersession` 10/18, `post_set_plan` 16/18, `allowed_partial` 18/18. The locked entry passes neither timing family.

| General screen | Base | Locked `ft-hf` | soup |
| --- | ---: | ---: | ---: |
| IFEval strict (/541) | 425 | 446 | 444 |
| MMLU-Pro subset (/280) | 115 | 128 | 123 |
| GSM8K subset (/200) | 164 | 176 | 159 |
| BFCL v3 simple proxy (/100) | 91 | 92 | 93 |

Verdict: the soup fails the gate (test-fresh -2 pairs, test-situations -2 pairs, GSM8K 5 below base), so the locked adapter stays the entry. The soup is public as an extra at `saaaxxx/ward-watch-q4b-reasoned-soup`.
