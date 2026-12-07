# Baseten Model API — `dev-paraphrased` Generalization Benchmark Run Log

## Purpose

Test whether Ward Watch's `Qwen3-4B` Round 2 SFT checkpoint memorized synthetic note phrasing templates or actually extracts clinical facts from rewritten shift notes, using **Baseten Model APIs** (`zai-org/GLM-5.4`, OpenAI-compatible endpoint `https://inference.baseten.co/v1`).

This builds on our earlier Baseten frontier baseline suite (`results/frontier/RUN_LOG.md`, `$5.276` across DeepSeek-V4-Pro-0813, GLM-5.4, and Nemotron-3-Ultra-550B).

## Paraphrase Generation (`probe/baseten_paraphrase.py`)

- **Model:** `zai-org/GLM-5.4` via Baseten Model API
- **Input:** `dev` split (108 cases, 1,414 shift notes, `source_sha256`: `913dcf4e...`)
- **Fact-survival guard:** Every paraphrased note is checked deterministically for exact numeric token preservation and policy-relevant clinical cue preservation (oxygen/room-air, doctor review, Scale 1/2, confusion, temperature). Any note failing the check reverts to the original text.
- **Outcome (`results/baseten/paraphrase-meta.json`):**
  - **1,312 / 1,414** notes paraphrased (**92.79%** fact-survival rate; 102 reverted)
  - **Mean lexical Jaccard distance:** **0.579**
  - **Tokens:** 33,368 prompt + 28,809 completion
  - **Baseten API cost:** **$0.1735** (`54.1s` wall time)
  - **Output:** `results/baseten/dev-paraphrased.json` (`output_sha256`: `66da1671...`)

## Modal H200 Evaluation (`probe/modal_eval_paraphrased.py`, `ap-ZYcJlT4RlgtDBFDAbNDkPg`)

Evaluated on all 108 `dev-paraphrased` cases (greedy decoding, seed `20261204`, `results/baseten/eval-paraphrased.json`):

| Model | Strict Paired | Paired | Missed Escalation | False Alarm | Invented Correction | Malformed Calls |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-4B-Instruct-2507` (base) | 0.0% | 14.8% | 17.2% | 8.9% | 55.6% | 45 |
| `Qwen3-4B` Round 2 SFT (`saaaxxx/ward-watch-round2-messy`) | **94.4%** | **94.4%** | 10.3% | **0.0%** | **0.0%** | **0** |

**Takeaway:** Round 2 SFT retains **94.4%** strict paired accuracy (down only 5.6 points from 100.0% on clean `dev`, with 0% false alarms, 0% invented corrections, and 0 malformed calls) despite 92.8% of shift notes being rewritten by GLM-5.4 at 0.579 lexical distance — showing genuine fact extraction rather than template memorization.
