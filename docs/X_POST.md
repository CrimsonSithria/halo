# X post draft

Replace `[WRITEUP_URL]` with the public Hugging Face Space or Lovable writeup URL before posting.

## Standalone post

```text
For the Halo Competition, we fine-tuned Qwen3-4B (ft-hf) and Ministral-3-8B (ft-mistral) on Ward Watch. A 2.33 GiB 4-bit CPU Qwen3-4B hit 100% dev and 96.3% messy dev, beating 3 frontier APIs on strict accuracy; Ministral + Dolly hit 33.3% hard dev: [WRITEUP_URL]
```

## Optional three-post thread

**1/3**

```text
1/3 For the Halo Competition, we fine-tuned Qwen3-4B (ft-hf) and Ministral-3-8B (ft-mistral) on synthetic ward reviews. Our 2.33 GiB 4-bit Q4_K_M CPU Qwen3-4B hit 100% dev and 96.3% messy dev strict paired accuracy, beating DeepSeek-V4-Pro, GLM-5.4, and Nemotron-550B.
```

**2/3**

```text
2/3 Hard dev exposed the real limits. On Qwen3-4B, offline GRPO, Claude Sonnet 4.6 red-team SFT (99.3% ASR), and verify-loop SFT fell short of Round 2 messy. Verify-loop hit 100% reasoning/action agreement (246/246 turns) and 35.2% non-strict hard dev, but regressed BFCL.
```

**3/3**

```text
3/3 On ft-mistral, mixing 384 Databricks Dolly 15k rows into Ministral-3-8B fixed an earlier MMLU-Pro drop, improved all 4 general screens (IFEval, MMLU-Pro, GSM8K, BFCL), and reached 100% dev, 98.1% messy dev, and 33.3% strict hard dev. Full writeup: [WRITEUP_URL]
```
