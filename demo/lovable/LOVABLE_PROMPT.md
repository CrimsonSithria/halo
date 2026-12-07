# Ward Watch — Lovable Showcase & Competition Writeup Spec

Use this prompt and the companion data bundle (`demo/lovable/ward_watch_showcase_data.json`) in **Lovable** (100 competition credits) to build and publish the interactive Ward Watch showcase and public Halo Competition writeup.

> **Important:** Nothing is published yet. After building and publishing in Lovable:
> 1. Verify the published URL opens without signing in.
> 2. Add `"lovable"` to `partner_tracks` in `competition/submission.yaml` on `work` (and `ft-mistral` if showcased).
> 3. Set `writeup:` and `partner.url:` in `competition/submission.yaml` to the published Lovable URL.
> 4. Keep the Lovable app online until competition results are announced (Dec 21).

## Copy-Paste Lovable Prompt

Build a clean, clinical-grade interactive research showcase and competition writeup for **Ward Watch: Policy-Conditioned Observation Review** (Halo Competition, Team lead: `@CrimsonSithria`).

Use the exact verified numbers from the attached `ward_watch_showcase_data.json` (do NOT invent or round numbers differently). Include a clear banner at the top and footer: *"Research prototype on synthetic patient records; measures adherence to written observation policies, not a medical device."*

### Layout & Interactive Sections

1. **Hero & Key Metrics Strip**
   - Title: *Ward Watch: Policy-Conditioned Observation Review*
   - Subtitle: *Halo post-training of Qwen3-4B (`ft-hf`) and Ministral-3-8B (`ft-mistral`) with White Circle `view: full` RL guardrails, Modal H200/CPU compute, and Baseten frontier & paraphrase benchmarks.*
   - 4 KPI cards from `headline_metrics`:
     - `Qwen3-4B` Strict Paired (`dev`): `1.9% -> 100.0%` (3 seeds, public Halo image)
     - `4-bit Q4_K_M CPU-only`: `100.0%` (`dev`), `96.3%` (`dev-messy`), `2.38 GB` on disk, `$0.00` API cost
     - `White Circle view: full`: lazy chart-skimming blocked (Arm A vs Arm B table from `white_circle_rl`)
     - `General capability retention`: all 4 benchmarks improved over base (IFEval, MMLU-Pro, GSM8K, BFCL)

2. **Interactive Twin-Bed Inspector**
   - Let visitors pick from the curated paired twin cases in `twin_examples` (Bed A control vs Bed B note-flip twin).
   - Show side-by-side: Observation Chart banner, Shift Notes (toggle between Clean / Messy / Baseten-Paraphrased), Active Orders, Policy rule, and compare tool-call traces for Base vs Round 2 SFT vs White Circle GRPO vs Frontier models.

3. **Benchmark Comparison Chart (Interactive Filter by Split)**
   - Bar/table chart comparing `Qwen3-4B Base`, `Qwen3-4B Round 2 (BF16)`, `Qwen3-4B Round 2 (Q4_K_M CPU)`, `Ministral-3-8B (Dolly retention)`, `DeepSeek-V4-Pro-0813`, `GLM-5.4`, and `Nemotron-3-Ultra-550B` across `dev`, `dev-messy`, `dev-paraphrased`, and `dev-hard` (with API cost and latency columns).

4. **White Circle `view: full` RL Guardrail & Policy Audit**
   - Two-panel section:
     - Left: Controlled 2-arm Halo Offline GRPO comparison (**Arm A: Rule + efficiency bonus, no White Circle** vs **Arm B: Rule + efficiency bonus + White Circle `view: full`**), showing skim rate, full-lookup rate, missed escalations, and strict paired accuracy.
     - Right: Policy precision/recall/F1 table (`ward-unverified-chart-skim`, `ward-unsupported-rescore`, `ward-missing-obs-ignored`, `ward-clinical-advice`) against the deterministic Ward Watch grader, transparently highlighting both high recall on skimming/rescore/clinical-advice and false-positive behavior on missing-obs.

5. **Full Competition Writeup (Required Halo Sections)**
   - **What we did and why**
   - **Method** (paired twin benchmark, Halo LoRA SFT, Halo Offline GRPO + White Circle `view: full`, Ministral Dolly retention, 4-bit CPU quantization)
   - **Results & Limitations** (honest note on `dev` template learning vs `dev-paraphrased` vs unseen `dev-hard` mechanisms)
   - **How to reproduce** (exact public Halo container commands)
   - **Third-party materials** (Qwen3-4B, Ministral-3-8B, Databricks Dolly 15k, Halo 1.3.0, llama.cpp)
   - **Platforms used** (exact table of Modal, White Circle, Baseten, Hugging Face Jobs, Lovable — what ran where, how much, and why)
   - **Team lead:** `@CrimsonSithria`
