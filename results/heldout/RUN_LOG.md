# Held-out test splits

The four frozen test splits (`test-fresh`, `test-hospitals`, `test-situations`, `test-messy`) were scored once, with no tuning on them, for both locked entries, their base models and DeepSeek-V4-Pro.

- Local models: `probe/eval_ward.py` unchanged, plain and careful prompts, greedy decoding, 7 turns, 320 new tokens per turn, model seeds 20261204 to 20261206. Each model ran in its own Hugging Face Job on one H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, with Hub credentials removed before evaluation (jobs `6b1b4eb01d2c2e31c0b3b081`, `6b1b4eb11d2c2e31c0b3b08b`, `6b1b4eb17e960a4a6335b9a2`, `6b1b4eb27e960a4a6335b9a4`). Ministral rows use the `ft-mistral` branch's `probe/` (its Mistral tool format).
- DeepSeek-V4-Pro-0813: `probe/eval_frontier.py` on Baseten Model APIs, temperature 0, 2,048 max tokens, both prompts, one run ($3.45 in total).
- Pinned weights: Qwen3-4B-Instruct-2507 `cdbee75f`, adapter `saaaxxx/ward-watch-round2-messy@b2a31f97`; Ministral-3-8B-Instruct-2512-BF16 `fb3313d2`, adapter `saaaxxx/ward-watch-ministral-dolly-v1@946094cd`.

Strict paired accuracy counts a pair only when both twins pass exact tool-action grading. The interval is a 95% bootstrap over pairs (10,000 resamples) of each pair's pass rate across seeds. `test-situations` holds only the 6 held-out confusion pairs, so its intervals are wide. Regenerate the table with `python3 probe/heldout_summary.py`.

| Model | Split | Prompt | Pairs | Strict paired (95% CI) | Non-strict paired | Malformed calls / seed |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| ministral-3-8b-base | test-fresh | plain | 54 | 5.6% (0.0%–13.0%) | 37.0% | 1 |
| ministral-3-8b-base | test-fresh | careful | 54 | 16.7% (7.4%–27.8%) | 53.7% | 4 |
| ministral-3-8b-base | test-hospitals | plain | 54 | 14.8% (5.6%–24.1%) | 46.3% | 2 |
| ministral-3-8b-base | test-hospitals | careful | 54 | 13.0% (5.6%–22.2%) | 44.4% | 6 |
| ministral-3-8b-base | test-messy | plain | 54 | 13.0% (5.6%–22.2%) | 48.1% | 2 |
| ministral-3-8b-base | test-messy | careful | 54 | 7.4% (1.9%–14.8%) | 48.1% | 9 |
| ministral-3-8b-base | test-situations | plain | 6 | 66.7% (33.3%–100.0%) | 83.3% | 0 |
| ministral-3-8b-base | test-situations | careful | 6 | 83.3% (50.0%–100.0%) | 100.0% | 0 |
| ministral-3-8b-dolly-v1 | test-fresh | plain | 54 | 98.1% (94.4%–100.0%) | 100.0% | 0 |
| ministral-3-8b-dolly-v1 | test-fresh | careful | 54 | 98.1% (94.4%–100.0%) | 100.0% | 0 |
| ministral-3-8b-dolly-v1 | test-hospitals | plain | 54 | 98.1% (94.4%–100.0%) | 98.1% | 0 |
| ministral-3-8b-dolly-v1 | test-hospitals | careful | 54 | 98.1% (94.4%–100.0%) | 98.1% | 0 |
| ministral-3-8b-dolly-v1 | test-messy | plain | 54 | 100.0% (100.0%–100.0%) | 100.0% | 0 |
| ministral-3-8b-dolly-v1 | test-messy | careful | 54 | 100.0% (100.0%–100.0%) | 100.0% | 0 |
| ministral-3-8b-dolly-v1 | test-situations | plain | 6 | 83.3% (50.0%–100.0%) | 100.0% | 0 |
| ministral-3-8b-dolly-v1 | test-situations | careful | 6 | 66.7% (33.3%–100.0%) | 100.0% | 0 |
| qwen3-4b-base | test-fresh | plain | 54 | 5.6% (0.0%–13.0%) | 11.1% | 65 |
| qwen3-4b-base | test-fresh | careful | 54 | 3.7% (0.0%–9.3%) | 18.5% | 37 |
| qwen3-4b-base | test-hospitals | plain | 54 | 0.0% (0.0%–0.0%) | 7.4% | 53 |
| qwen3-4b-base | test-hospitals | careful | 54 | 0.0% (0.0%–0.0%) | 11.1% | 36 |
| qwen3-4b-base | test-messy | plain | 54 | 5.6% (0.0%–13.0%) | 14.8% | 48 |
| qwen3-4b-base | test-messy | careful | 54 | 1.9% (0.0%–5.6%) | 14.8% | 34 |
| qwen3-4b-base | test-situations | plain | 6 | 0.0% (0.0%–0.0%) | 16.7% | 5 |
| qwen3-4b-base | test-situations | careful | 6 | 0.0% (0.0%–0.0%) | 16.7% | 4 |
| qwen3-4b-round2-messy | test-fresh | plain | 54 | 98.1% (94.4%–100.0%) | 100.0% | 0 |
| qwen3-4b-round2-messy | test-fresh | careful | 54 | 98.1% (94.4%–100.0%) | 100.0% | 0 |
| qwen3-4b-round2-messy | test-hospitals | plain | 54 | 90.7% (83.3%–98.1%) | 90.7% | 0 |
| qwen3-4b-round2-messy | test-hospitals | careful | 54 | 92.6% (85.2%–98.1%) | 92.6% | 0 |
| qwen3-4b-round2-messy | test-messy | plain | 54 | 98.1% (94.4%–100.0%) | 98.1% | 0 |
| qwen3-4b-round2-messy | test-messy | careful | 54 | 96.3% (90.7%–100.0%) | 96.3% | 0 |
| qwen3-4b-round2-messy | test-situations | plain | 6 | 83.3% (50.0%–100.0%) | 100.0% | 0 |
| qwen3-4b-round2-messy | test-situations | careful | 6 | 83.3% (50.0%–100.0%) | 100.0% | 0 |
| deepseek-v4-pro | test-fresh | plain | 54 | 79.6% (68.5%–88.9%) | 100.0% | 0 |
| deepseek-v4-pro | test-fresh | careful | 54 | 75.9% (64.8%–87.0%) | 100.0% | 0 |
| deepseek-v4-pro | test-hospitals | plain | 54 | 77.8% (66.7%–88.9%) | 100.0% | 0 |
| deepseek-v4-pro | test-hospitals | careful | 54 | 77.8% (66.7%–88.9%) | 96.3% | 0 |
| deepseek-v4-pro | test-messy | plain | 54 | 77.8% (66.7%–88.9%) | 100.0% | 0 |
| deepseek-v4-pro | test-messy | careful | 54 | 77.8% (66.7%–88.9%) | 100.0% | 0 |
| deepseek-v4-pro | test-situations | plain | 6 | 66.7% (33.3%–100.0%) | 100.0% | 0 |
| deepseek-v4-pro | test-situations | careful | 6 | 83.3% (50.0%–100.0%) | 100.0% | 0 |
