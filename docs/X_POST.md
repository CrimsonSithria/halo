# X post draft

Replace `[WRITEUP_URL]` with the public writeup URL before posting. X counts any link as 23 characters.

## Standalone post

```text
For the @whitecircle Halo Competition I taught Qwen3-4B and Ministral-3-8B to follow a written ward policy and call exactly the right tools. On frozen test splits: 91-98% (4B) and 98-100% (8B) vs 78-80% for DeepSeek-V4-Pro. Writeup: [WRITEUP_URL]
```

## Optional three-post thread

**1/3**

```text
1/3 For the Halo Competition I fine-tuned Qwen3-4B and Ministral-3-8B with Halo to follow a written ward policy over messy notes and call exactly the tools it requires. On frozen test splits they pass 91-100% of strict pairs; bases 0-15%, DeepSeek-V4-Pro 78-80%.
```

**2/3**

```text
2/3 On strict accuracy the 4B beats DeepSeek-V4-Pro, GLM-5.4 and Nemotron-550B on dev and messy dev, even as a 2.3 GiB 4-bit build on CPU. Both entries also improve IFEval, MMLU-Pro, GSM8K and BFCL over their bases.
```

**3/3**

```text
3/3 Two timing rules still fail, and nine more rounds (SFT, red-team, distillation, GRPO) did not fix them. A linear probe shows why: the model's activations barely separate the twins on those rules. Full writeup: [WRITEUP_URL]
```
