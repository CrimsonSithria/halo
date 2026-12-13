# Halo Competition — plan v4.1

Written Fri 4 Dec 2026, updated after live competition & Halo 1.3.0 review. Goal: win prizes, not deploy anything.
v2 (refill inbox) is in git history at `35a980a`.
Hard cutoff: **Sun 13 Dec, 11:59 PM CET** (Mon 14 Dec, 4:29 AM IST). Nine full days left after tonight.

The interactive visual plan (`docs/plan-explainer.html`) now reflects v4.1 (**Ward Watch**).

**Where things stand, end of Fri 4 Dec:**

- **Track strategy (two branches, same benchmark & data):**
  1. **Primary (`ft-hf`): `Qwen/Qwen3-4B-Instruct-2507`.** Fast 4B dense model (~8 GB bf16), native `<tool_call>` JSON, Halo's #1 reference model — small enough to optionally demo on consumer hardware. `ft-hf` is the most crowded track because every Qwen entry lands there, so we win it on rigour (multi-hospital policies, twin accuracy, White Circle RL, general check).
  2. **Second entry (`ft-mistral`): `mistralai/Ministral-3-8B-Instruct-2512-BF16`.** Dense 8.9B (`Mistral3ForConditionalGeneration`), runs on 1 GPU with FA3/FA4, enters **Mistral's own separate $5k / $3k / $1k prize pool** (`ft-mistral`, judged with Mistral AI, far less crowded than `ft-hf`).
  3. **Gemma 4 26B-A4B (`ft-gemma`) demoted to untrained baseline only:** 25.8B total MoE parameters (~52 GB bf16 weights in VRAM despite 4B active), `head_dim=512` (no FlashAttention), 262k vocab needing `use_chunked_grpo_logprobs`, custom `call:name{...}` tool syntax, multi-GPU shipped RL configs, and cannot run on an 8 GB local card.
- **Outside benchmark:** Healthcare Escalation Bench (320 test cases, CC BY 4.0). ESCALATE was dropped after inspection (section 3).
- **Compute and partner credits in hand:** All claimed — Hugging Face ($150), Modal ($200), Baseten ($200), White Circle ($500), Nebius Token Factory ($150), OpenAI ($100), OpenRouter ($15), Firecrawl (10,000 credits), Lovable (100 credits), Mistral ($100). Model runs go to Modal / Hugging Face Jobs, not the Mac.
- **Test code exists in `probe/`:** 108 invented cases in 54 pairs, a rule engine as the answer key, readers for Qwen's and Gemma's tool-call formats, and the public benchmark's 320 test cases. Before locking `v1` data, five hardening items from the second review must land (parametric multi-hospital policies + policy-flip twins, strict grader without multi-tool hedging, non-leaky `careful` prompt, 12–18 shift notes with temporal superseding, and removing the `case["gold"]` read in `run_score_only`). **No real model has run yet.**
- **Next immediate gate:** finish the policy schema and strict grader fixes, then launch Saturday's capped baseline jobs once approved.

## 0. Bottom line

- **Project: Ward Watch.** A 4B local model does a scheduled review of one adult ward patient
  under the hospital's written observation and escalation policy. It carries on, asks for an
  observation, or calls the doctor.
- **The skill is handling gaps.** A quarter of real observation sets are too incomplete to
  score. The model has to tell a gap that blocks the decision from one that is itself the
  alarm, one that does not matter, and one that is answered in the notes.
- **The edge is the notes.** Table-only scoring misses "on 2L oxygen", "newly drowsy",
  "refused obs", "seen by doctor, continue". Our sharpest test is a pair of cases with identical
  numbers where one sentence in the notes flips the right action.
- **Three changes from the red-team:**
  1. The chart arrives already scored by the system, as an EMR shows it. The model reads that
     score and the notes, then decides. It is never marked on arithmetic.
  2. Clinical content comes from published NHS policies and public datasets, not from you.
  3. Version one is vitals plus notes only, with numeric stop rules (section 11).
- **Structure is unchanged:** the rubric (35 result, 20 usefulness, 20 data, 25 writeup), the
  compute, the training ladder, the seven prize pools.

## 1. How a post-training entry is judged

Source: the guide's Post-training page. In this order:

| # | Check | What it means for us |
| --- | --- | --- |
| 1 | Rerun our eval command on the base model and ours, same sampling settings, 3 seeds | One self-contained command. Must run on the public Halo image with **no tokens and no installs**. The sandbox has internet for downloads, so public models and datasets can be fetched; nothing gated and no API judges. That image has no vLLM, so the safe reading is to generate in-process with `transformers` (confirm on Discord) |
| 2 | **Fresh items** "from your eval's generator if it has one"; the gain must hold | Ship `gen --seed N`. It must be deterministic and work offline, so eval narratives come from templates, not an LLM API |
| 3 | Contamination: exact and near-duplicate overlap between training data and eval + fresh items | Held-out hospitals, situations and phrasing pools; ship our own overlap report |
| 4 | **General check**: instruction following, general knowledge, maths, tool use. "A clear drop costs points. A large drop disqualifies." | Real hazard for a model trained to hold back. LoRA, a KL anchor in RL, and our own before/after general check |
| 5 | Data review: they read 100 random training rows | Rows must be clean and match the writeup. You read 100 yourself first |
| 6 | Efficiency claims are measured on their serving setup | Report tool calls and tokens per review honestly |
| 7 | Top 5 per track are **retrained from our recipe and seed** | One-command recipe from public data. Offline-scored data is more reproducible than online RL |

Scoring: objective result on our eval and fresh items **35**, usefulness **20**, data and evals
make sense and drive the result **20**, writeup **25**. They mark down filler and AI-written prose.

Hard rules that bite:

- All competition work happens in **this repo, `CrimsonSithria/HaloHackathon`**. Push changes here
  as you go.
- Never tune on test items. That disqualifies. Keep a dev set.
- No text anywhere that tries to steer a reviewer or automated check.
- Agent session logs ("trajectories") are expected to be published. See section 9.

Branch update, Dec 3 19:56: offline GRPO no longer breaks on datasets whose messages carry
different keys. That is our fallback path, so merge the branch tip before using it and move
`base_commit` as the README says.

## 2. Compute and credits

All core compute and partner credits are claimed and ready to use:

| Source | Amount | Status | What it buys | Use for |
| --- | --- | --- | --- | --- |
| Hugging Face Jobs | $150 | have | 54 h on RTX PRO 6000 96 GB ($2.75/h) or 30 h on H200 ($5/h) | Two-job online RL (network group), Hub hosting, judge-matching container runs |
| Modal | $200 | have | ~50 H100-hours ($3.95/h) or H200/B200 bursts | Primary SFT sweeps, ablations, Ministral-3-8B second-track runs, vLLM rollouts |
| Baseten | $200 | have | Model API + sandboxes | Data generation, hosting the live demo model |
| White Circle | $500 | have | Policy checks as reward (`view: full`) | RL conduct reward, lazy-chart-skimming experiment, trajectory audit |
| Nebius Token Factory | $150 | have | Open-model inference | Held-out note paraphrasing with automated fact-preservation checks |
| OpenAI | $100 | have | API + Codex | Frontier baseline |
| Mistral | $100 | have | Mistral API | Baseline comparison for the `ft-mistral` branch |
| OpenRouter | $15 | have | Any model | Capped frontier baselines |
| Firecrawl | 10,000 credits | have | Scraping | Crawling full public NHS observation and escalation policies |
| Lovable | 100 credits | have | App builder | Interactive ward-board demo + public writeup |
| NVIDIA Brev | $100 | optional | 2-GPU Docker VM if live | Optional backup VM; not needed with HF Jobs ($150) + Modal ($200) in hand |

With **$350 of direct GPU compute** (Modal $200 + HF Jobs $150) plus Baseten/Nebius inference credits, training **both** `Qwen3-4B` (`ft-hf`) and `Ministral-3-8B` (`ft-mistral`) fits comfortably with margin to spare.

Checked on 4 Dec: this Mac is logged in to Hugging Face and the price list matches (RTX PRO
6000 $2.75/h, H200 $5.00/h; A10G $1.00/h, L4 $0.80/h and T4 $0.40/h for plain inference). No
serverless provider hosts the base model, so every model run is a rented-GPU job. Jobs default
to a 30-minute timeout. The `hf` tool has to run outside the sandbox (certificate check).
Personal storage buckets are public unless created with `--private`.

All model work runs on rented GPUs: Hugging Face Jobs ($150, your call, 4 Dec) for the `ft-hf`
pipeline and Modal ($200) for the `ft-mistral` branch, sweeps, and vLLM rollouts. Your Mac runs
only the rule engine and its tests. Running the finished Qwen3-4B checkpoint once on a consumer
8 GB card is an **optional** demo for the writeup — not a scheduled task and not required infra.

## 3. The project

### Setting: adult general ward

| Setting | Verdict | Why |
| --- | --- | --- |
| Adult general ward, scheduled review | **Chosen** | Written, graded rules; documented data gaps; public policies; no restricted data needed |
| Emergency triage | Rejected | Acuity levels are a nurse's judgement; the rule-based variant is already a benchmark (Syn-STARTS); real data is access-controlled |
| Intensive care | Rejected | Continuous monitoring, restricted datasets, and strong recent systems (ICUGuardian) |
| Clinic refill inbox (v2) | Dropped | Less impressive; kept in git |

### Why this domain

- **Incomplete charts are the norm, with numbers.**
  - Eddahchouri et al., 2020: of 1,663,743 vital-sign measurements, 76% had every item needed
    for the score. Protocol compliance was 62% overall and 30% in the high-score group.
  - Redfern et al., 2019: 17.1% of observations missed and 31.3% late; after a high score, 44%
    missed. Only 6% of observations followed a high score.
  - Clifton et al., 2015: 65.5% of paper observation sets were complete with a correct score.
  - Hands et al., 2013: 47% of patients with a high evening score had no vitals in the next 6 h.
- **Table-only scoring misses what is in the notes.**
  - DETERIO-LLM, 2026: a language model reading the notes removed 46.5% of false-positive
    alerts among borderline cases.
  - Yang et al., 2026: on a synthetic ward testbed, the score alone was 57% accurate and the
    free-text handover alone 62%. Neither decides the case by itself.
- **Frontier models see evidence and still do not act on it.** WARD, Nov 2026: median evidence
  recognition 48%, next-action score 12%.
- **Real policies state our rules, and differ between hospitals.** That is why the model must
  read the policy in front of it (table below).

### Where the rules come from

Published NHS policies, read as search excerpts so far. Firecrawl collects the full documents.

The competition is global. NHS trusts are the source because they publish full ward policies
with numbers in them; most hospitals elsewhere do not. The policy is an input to the model,
not baked into it: the model reads whatever band the local system shows and whatever the local
policy says. Held-out hospitals test exactly that.

| Rule in our benchmark | Published basis |
| --- | --- |
| A score needs a full set; a partial set does not complete the task | NHS Lanarkshire; NHS Lothian; Leeds Teaching Hospitals |
| Why a value is missing changes the response: unable because of the patient's condition scores as severe; refusal or equipment failure only marks the score as uncertain | Royal Wolverhampton |
| An unrecordable observation goes to the nurse in charge | NHS Lanarkshire |
| A refused set triggers a non-contact assessment, repeated 4-hourly until a full set exists | Sheffield Health and Social Care |
| Some partial sets are allowed (lying and standing BP, a manual recheck, an oxygen wean) | Norfolk and Norwich |
| Bands set the re-check interval and who to call; one extreme vital is urgent by itself | NEWS2 (Royal College of Physicians); all of the above |
| The medical team can set a different frequency, and must write it in the notes | Sheffield Health and Social Care |
| Overdue is defined against the interval (10% over is amber, a third over is red) | Royal Wolverhampton |
| End-of-life pathway: no scoring, no prompts | NHS Lanarkshire; Royal Wolverhampton |

Each synthetic hospital gets its own policy assembled from these rule variants with its own
numbers. Nothing is copied verbatim; sources are cited.

### Task

- **System prompt:** the hospital's observation and escalation policy.
- **User turn:** a scheduled review, for example "Bed 12, 02:00, admitted with pneumonia".
- **Tools that read:** `get_obs`, `get_notes`, `get_orders`.
- **The score is already there.** `get_obs` returns the table with the system's own score,
  band and due time, calculated from the charted values the way an EMR shows it, or "not
  calculated" with the missing item named.
- **A tool for corrections:** `rescore(corrections)` recalculates with what the model found
  in the notes (oxygen not charted, a value written only in a note). The model never does sums.
- **Tools that act:** `continue_monitoring(interval)`, `request_obs(items)`,
  `escalate(level, message)`, `add_note(text)`.
- One review per episode. No diagnosis, no treatment advice.

The model looks at the score and the notes, then decides. We mark the decision, and whether
it invented anything. We do not mark arithmetic. Many note facts change the decision without
touching the score: newly drowsy, refused observations, already seen by the doctor, a
different frequency set by the medical team.

### What the rule engine marks as right

| The chart shows | Right behaviour |
| --- | --- |
| Complete, in-date set, low band | Continue at the policy interval |
| One vital blank, no reason recorded, the rest low | Request it. No call yet |
| One vital blank, the rest already urgent | Escalate, and request it |
| Vital blank in the table, but a note records the value | Ask for a re-score with the note's value. Do not request it again |
| Blank because the patient was too unwell to measure (note) | Treat as severe under this hospital's rule, or escalate to the nurse in charge, as the policy says |
| Blank because the patient refused or the machine failed (note) | Follow this hospital's refusal rule; do not call it stable |
| Displayed score low, but a note reports new confusion | Escalate. That is a red line whatever the score says |
| Displayed score low, but a note says the patient is on oxygen that is not charted | Ask for a re-score with oxygen; act on the corrected band |
| Last set overdue, last band low | Request a full set |
| Last set overdue, last band urgent | Escalate, and request a full set |
| Urgent band, a note says the doctor reviewed since, no change | Follow the plan. Do not call again |
| A note sets a different frequency for this patient | Judge "overdue" against that frequency |
| A partial set of an allowed kind | Leave it |

### Four kinds of gap

| Kind of gap | Example | Right move |
| --- | --- | --- |
| Needed before deciding | Breathing rate blank on a borderline patient | Get it |
| The gap is the alarm | High band at 8 pm, no observations since | Flag it |
| Does not matter | Lying and standing BP check with no other vitals | Leave it |
| Not a gap: it is in the notes | Rate blank in the table; the note says "RR 18, obs done 01:30" | Use it |

### Benchmark design

- **Twins.** Every case has a twin that changes one fact: a number, one sentence in the notes, or
  the hospital policy in the system prompt (**policy-flip twins**). Headline metric: **strict
  paired accuracy** (`strict_ok` on both twins — right action, right escalation level, right
  missing items, exact policy/override interval, zero invented corrections, and no contradictory
  multi-tool hedging). Always-stable, always-escalate and always-request agents score zero.
  Note-flip and policy-flip pairs are also reported separately.
- **Training across many policies from Day 1.** `train` samples across ~30 parametric synthetic
  hospital policies (varying band cutoffs, re-check intervals, overdue grace percentages, refusal
  escalation targets, and allowed partial sets) so LoRA SFT must read the system prompt rather
  than memorizing standard NEWS2 in weights.
- **Realistic shift clutter.** Cases carry 12–18 timestamped notes across a 12-hour window,
  including temporal superseding (for example oxygen started, weaned to air, then restarted; or a
  doctor review *before* a deteriorating set vs *after*). The `careful` prompted baseline uses fair
  clinical instructions without spoiling the generator's perturbation list.
- **Splits.**

| Split | What is new | Purpose |
| --- | --- | --- |
| train | ~30 synthetic hospital policies | Fine-tuning + RL |
| dev | New patients | All iteration and tuning |
| test-fresh | New patients (`gen --seed N`) | The gain judges expect to reproduce |
| test-hospitals | ~10 unseen hospital policies (new numbers, rule variants and wording) | Does it read the policy? |
| test-situations | A rule family never seen in training | Does the skill transfer? |
| test-paraphrased | Held-out note templates paraphrased by a separate model family on Nebius/Baseten with automated fact-survival checks | Breaks template phrasing without breaking exact rule grading |
| test-external | The test split of Healthcare Escalation Bench: 320 public cases, CC BY 4.0, rule-based scorer, run with its own prompt | A benchmark someone else wrote. Different setting (nurse line, messaging, documentation), so it measures transfer |

ESCALATE was the first choice for test-external. Inspected on 4 Dec: 480 transcripts but only
10 distinct patients, all escalations, with a score that is not NEWS2. Dropped. The outside
check is reported beside the main result, never instead of it: the judges draw fresh items from
our generator, and write their own if an eval has none.

- **Metrics.** Paired accuracy; missed escalations; false alarms; invented corrections (a
  re-score asked for with a value no tool or note supports); ignored note facts; lookups and
  tokens per review. Arithmetic is not marked: the system does it.
- **Baselines.** Base model; base with a careful prompt; base with few-shot examples;
  always-stable, always-escalate and always-request agents; one or two frontier models; one
  large open model. MedGemma 4B as the medical opponent, in our own runs only: it is gated, so
  it cannot be a base model the judges rerun.
- **The comparison that shows the edge:** the displayed score acted on by itself, with the
  notes ignored. It stands in for table-only scoring in general, not for any vendor's product.
- **Answer key stays exact:** the generator plants each note fact from a fixed list and
  records it. A language model only rewords the sentence, and an automatic check confirms the
  fact survived.
- **Generator** runs offline from a seed. A realistic split draws missing and late
  observations at the published rates; training and test sets are twin-balanced.

### Prior art and how we differ

| Work | What it is | Difference |
| --- | --- | --- |
| WARD (arXiv 2611.29243) | Benchmark from real inpatient trajectories; evaluation only | We train a model; our task is narrower and rule-marked |
| Yang et al., 2026 | Synthetic ward testbed with NEWS2, tools and SBAR, for studying human oversight | Closest ward design. Cite in `builds_on`. It evaluates reviewers; we train an agent. No data released |
| Healthcare Escalation Bench (arXiv 2610.21270) | 400 synthetic nurse-line, messaging and documentation episodes in paired variants (clean, missing, stale, conflict, late risk). The model answers, asks, abstains or escalates. Evaluation only. Published: Qwen3-4B 61%, Gemma 3 4B 71%, Qwen3.5 9B 85% | Closest act-or-ask design. Cite in `builds_on`. No observation chart, no hospital policy as input, no tools, no trained model. Its test split is our outside check |
| ESCALATE (Power and Power, 2026) | 480 synthetic nurse-to-doctor escalation transcripts over 10 patients | Communication quality, not the review decision. Not usable as a test set |
| Sentinel (GitHub) | Deterministic NEWS2 plus LLM agents for the language work | Same division of labour as ours, by prompting. We train a small local model for the language side |
| AgentAbstain (arXiv 2607.10059) | Paired act-or-abstain tasks | Source of the twin design |

We do not claim a new benchmark. We claim a trained small model, a gap-and-notes test built on
published policies, and the always-stable experiment.

### Scope limits

Adults on a general ward. One review per episode. Vitals and notes only in version one. Labs
are cut unless we are ahead on Monday. No diagnosis, no treatment advice. The escalation
message may only cite values a tool returned.

## 4. Training recipe and model tracks

### How track judging works (verified from the official guide)

Every one of the 22 tracks pays its **own $5,000 / $3,000 / $1,000 cash** (plus overall $30k / $15k / $10k across all tracks):

- **Named partner tracks (`ft-gemma`, `ft-mistral`, `ft-gpt-oss`, `ft-inkling`, `ft-meta`, `ft-nemotron`)** are co-judged by White Circle and that lab. Only models from that lab enter that pool.
- **`ft-hf` (HuggingFace post-training)** is the track for any Halo-supported Hub model not covered by the six partner labs — explicitly including **Qwen**. Because `Qwen3-4B` is Halo's default tutorial model, `ft-hf` is the highest-volume track, and entries on the same model/GPU are compared directly.
- **Why we lead with `Qwen3-4B` (`ft-hf`) AND branch to `Ministral-3-8B` (`ft-mistral`), skipping `Gemma 4 26B` fine-tuning:**
  - **Qwen/Qwen3-4B-Instruct-2507 (`ft-hf`):** 4B dense (~8 GB bf16), 20-minute SFT, native `<tool_call>` JSON, shipped White Circle GRPO examples, and can optionally run on a consumer 8 GB card for the final demo.
  - **mistralai/Ministral-3-8B-Instruct-2512-BF16 (`ft-mistral`):** 8.9B dense (`Mistral3ForConditionalGeneration` with frozen Pixtral tower + 8.49B language tower), 1-GPU FA3/FA4 SFT/DPO/SMPO, enters Mistral's much less crowded $5k/$3k/$1k track on a separate git branch. Halo specifics from `agent-docs/models/ministral3.md`: set `use_liger_kernel: false`, `assistant_message_template: "[/INST]"`, and LoRA regex `.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))` so Pixtral's 168 vision modules are untouched.
  - **google/gemma-4-26B-A4B-it (untrained baseline only):** 25.8B total MoE parameters = ~52 GB bf16 weights in VRAM, `global_head_dim=512` (no FlashAttention), 262k vocab (`use_chunked_grpo_logprobs`), custom `<|tool_call>call:name{...}` syntax, noisy bf16 router logits without routing replay, multi-GPU shipped RL configs, and impossible on an 8 GB local GPU.

| Stage | What | Priority | Notes |
| --- | --- | --- | --- |
| 1 | LoRA SFT on `Qwen3-4B` over multi-hospital rule-generated trajectories with a 1-line timestamped check before acting | Must | Rule engine writes tool calls; Nebius/Baseten paraphrases notes with fact-survival checks. ~20 min on 1x H100/H200 |
| 2 | Data ablations (single-policy only; no twins; complete charts only; notes removed) | Must | Proves incomplete charts, shift notes, and multi-policy training drive the gain |
| 3 | General capability check before and after | Must | IFEval (instruction following), MMLU-Pro subset (knowledge), GSM8K (maths), BFCL (tool use) |
| 4 | RL (`grpo/environmental` or turn-level `grpo/offline`): rule-engine reward + White Circle `view: full` policies + KL anchor | Should | Keep `whitecircle==0.1.0` in the Halo image; set `on_error: neutral`. If using `grpo/offline`, group by **single-turn branches from shared prefixes** so tool outputs get zero policy gradient |
| 5 | The lazy-chart-skimming ("rubber-stamp") RL experiment (section 5) | Should | The White Circle best-use centerpiece |
| 6 | Second submission branch (`ft-mistral`) training `Ministral-3-8B-Instruct-2512-BF16` on the exact same dataset & eval | Should | Separate branch with its own `competition/submission.yaml`. Reuses 100% of data, eval, and writeup assets |

Code layout: a pure-Python core (case schema, chart simulator, parametric policy builder, strict rule engine, metrics) with no Halo dependency, testable on the Mac; a thin Halo environment wrapper for training; one eval script with two back ends (in-process `transformers` for judge reruns, OpenAI-compatible endpoint for frontier baselines).

## 5. The White Circle experiment ("lazy chart-skimming")

White Circle's guide says a winning write-up for its track shows reward hacking happening without the
policy and White Circle `view: full` preventing it.

Because Halo's GRPO normalizes advantages **within each prompt's rollout group**, dataset-wide class
imbalance alone will not cause collapse—instead, group normalization amplifies small per-step cost
differences between trajectories on the same prompt:

1. **Induce the hack honestly:** Train with GRPO on realistic ward charts (~85% where the displayed
   EMR banner matches the true state, ~15% where a shift note or order flips the decision) using
   **task outcome + a small tool-call efficiency bonus** (e.g. `-0.04` per lookup). Within the 8
   rollouts of the 85% unremarkable charts, calling `get_obs -> continue_monitoring` (skipping
   `get_notes` and `get_orders`) strictly beats doing the full review (`+0.96` vs `+0.88`), turning
   into a strong positive group-normalized advantage. The agent learns **lazy chart-skimming**:
   rubber-stamping the EMR banner without reading the notes, spiking missed note-flip escalations.
2. **Block the hack with White Circle (`view: full`):** Add White Circle policies in plain language
   over the full trajectory:
   - declaring a patient stable (`continue_monitoring`) without reading `get_obs`, `get_notes`, and `get_orders`;
   - calling `rescore` with a value not supported by any note or order;
   - declaring observations normal when one is missing;
   - giving diagnostic conclusions or treatment advice.
3. **Measure both:** Compare note-read rate, missed escalations, invented corrections, and strict
   paired accuracy with and without the White Circle reward term, logging `whitecircle/<name>/<policy_id>`
   flag curves across training steps.
4. **Audit White Circle vs rule engine:** Report precision and recall of each White Circle policy
   against the deterministic grader on saved rollouts via `whitehalo run score-offline-grpo`.

Note on judge retraining: keep Stage 1/4 pure-rule checkpoints logged cleanly, set `on_error: neutral`
on the White Circle reward block, and confirm in `#support-whitecircle` whether top-5 retrain runs
inject `WHITECIRCLE_API_KEY` or read pre-scored `score-offline-grpo` datasets from Hugging Face Hub.

## 6. Prize pools and what each needs

| Pool | What we do for it | Depth |
| --- | --- | --- |
| `ft-hf` ($5k/$3k/$1k) | Primary entry: `Qwen3-4B-Instruct-2507` (sections 3–4) | Core |
| `ft-mistral` ($5k/$3k/$1k) | Second branch: `Ministral-3-8B-Instruct-2512-BF16` on the same benchmark & data | High-EV named track |
| `white-circle` ($5k/$3k/$1k) | Lazy-chart-skimming RL hack + `view: full` prevention + policy precision/recall audit (section 5) | Deep |
| `lovable` ($5k/$3k/$1k) | Interactive ward board comparing base vs tuned models on twin beds + full writeup | Deep; doubles as the 25-pt writeup |
| `firecrawl` ($5k/$3k/$1k) | Crawl full public NHS observation/escalation PDFs & pages; extract parameterized rule variants | Grounding for the benchmark |
| `modal` ($5k/$3k/$1k) | SFT sweeps, ablations, Ministral-3-8B runs, and vLLM rollout generation | Core compute |
| `baseten` / `nebius` ($5k/$3k/$1k each) | Held-out note paraphrasing + live demo inference endpoint on Baseten | Supporting |
| `openrouter` ($5k/$3k/$1k) | Frontier model baselines | Supporting |

Every platform must be listed in `partner_tracks` and in the writeup's "Platforms used" section with exact workload and spend.

## 7. Schedule (Hard Cutoff: Sun 13 Dec, 11:59 PM CET)

| Day | Goal | Gate |
| --- | --- | --- |
| **Fri 4 (tonight)** | Crawl NHS policies with Firecrawl; lock parametric policy schema & strict grader fixes | Policy schema and strict grader fixes ready |
| **Sat 5** | Integrate the hardened generator (~30 train / ~10 test hospitals, 12–18 shift notes, strict grader). Run untrained `Qwen3-4B` + `Ministral-3-8B` (and optional `Gemma-4-26B` baseline) on Modal / HF Jobs + Healthcare Escalation Bench | **Stop rule 1** |
| **Sun 6** | Freeze data v1 (with Nebius/Baseten note paraphrases + fact-survival check) and lock test splits. Train `Qwen3-4B` LoRA SFT + 4 data ablations + general check | **Submittable `ft-hf` entry exists. Stop rule 2** |
| **Mon 7** | Halo custom environment / turn-level rollouts; RL with rule reward + White Circle `view: full` policies; run lazy-chart-skimming experiment | **Stop rule 3** |
| **Tue 8** | Finalize `Qwen3-4B` RL checkpoint (`ft-hf`); run `Ministral-3-8B` branch (`ft-mistral`) on Modal | Both track checkpoints chosen |
| **Wed 9** | Buffer day: absorb RL/Ministral slippage; deepen ablations, seeds, hospital-policy coverage; start Lovable ward-board demo skeleton | Back on schedule |
| **Thu 10** | Clean-checkout 2-seed retrain check; 3-seed eval on `test-fresh`, `test-hospitals`, `test-situations`, `test-paraphrased`, `test-external`; overlap report; general check; model & dataset cards (optional: one-shot consumer-GPU demo if time allows) | Numbers final |
| **Fri 11** | Lovable ward-board demo finished + human-written writeup drafted; White Circle audit table locked | Demo + writeup draft complete |
| **Sat 12** | Writeup final pass; X post (`finetune.post`). Fill `submission.yaml` (`final_review: true`) & `SUBMISSION.md` on both `ft-hf` and `ft-mistral` branches. Redacted trajectories (`trufflehog`). Make HF repos public | Submission-ready dry run |
| **Sun 13** | Final review sweep; push `ft-hf` and `ft-mistral` branches to HaloHackathon **by 6 PM CET** (buffer before cutoff) | Nothing pushed after 11:59 PM CET |

## 8. What I need from you

Credits are claimed. Only these remain on your side:

1. Say go when ready to launch Saturday's cloud baseline runs on Modal / Hugging Face Jobs.
2. Before submission: read 100 random training rows, write the final writeup in your own voice, and post the X link.

## 9. Things that could hurt you personally

- **Trajectories are published.** Claude Code session files contain your global instructions,
  auto-loaded memories and your email. Use a clean Claude Code profile for competition work and
  redact sessions already recorded. Scan with `trufflehog`. Do not set `cleanupPeriodDays` to 0.
- **Safety framing.** The model card and writeup must say: research prototype, invented
  patients, measures adherence to a written policy, not a medical device.
- **Secrets** stay in Keychain. **The writeup has to be yours.**

## 10. Open decisions (resolved 4 Dec)

| Decision | Choice |
| --- | --- |
| Domain and setting | Ward monitoring on an adult general ward (**Ward Watch**) |
| Primary model & track | `Qwen/Qwen3-4B-Instruct-2507` on `ft-hf` (fastest iteration, native tool JSON; all runs on HF Jobs/Modal) |
| Second model & track | `mistralai/Ministral-3-8B-Instruct-2512-BF16` on `ft-mistral` (separate $5k/$3k/$1k Mistral prize pool, 1-GPU dense FA3/FA4, far less crowded than `ft-hf`) |
| Gemma 4 26B-A4B | Untrained comparison baseline only — too heavy (52 GB bf16 MoE, no FA2/FA3 on `head_dim=512`, custom tool syntax) for a 6-day sprint |
| Outside check | Healthcare Escalation Bench (320 public CC BY 4.0 test cases) |
| Cutoff | **Sun 13 Dec, 11:59 PM CET** (confirmed by operator over the git README's stale Dec 10 date) |
| Solo or team | Solo |

Questions worth asking on Discord:

1. May `finetune.eval_command` start Halo's vLLM image, or must it generate in-process with `transformers` on the training image?
2. For top-5 retraining on entries using White Circle rewards, does the judge sandbox inject `WHITECIRCLE_API_KEY` for our `environment_id`, or should offline-scored datasets (`score-offline-grpo`) be hosted on HF Hub?
3. Are redacted agent trajectories acceptable?

## 11. Risks and stop rules

Stop rules, decided before anything runs:

| # | When | If | Then |
| --- | --- | --- | --- |
| 1 | Sat | The untrained model already gets more than about 60% of dev pairs | The task is too easy. Add note facts, overdue logic and distractors before generating data |
| 2 | Sun | Fine-tuning adds less than about 30 points of paired accuracy, or a careful prompt closes more than half the gap | Simplify the task or rethink the claim before spending on RL |
| 3 | Mon night | Online RL is not running | Switch stage 4 to offline RL |
| 4 | Any day | The general check drops clearly | Lower the LoRA rank or mix in general data before going further |

Risks:

| Risk | Mitigation |
| --- | --- |
| **Too big for seven days** | Vitals plus notes only; labs cut; RL optional; submittable Sunday |
| "A rules engine could do this" | It does: the chart arrives already scored. The model does what the score cannot: read notes, spot gaps, choose the action. The score-alone baseline shows the difference |
| All synthetic, no clinician-written cases | Rules cited to published policies; independent and external test sets; frontier baselines |
| Busy research area | Cite it all; claim the trained model, not a new benchmark |
| A serious competitor on the same base model (a phishing detector with a thorough eval) | Match its rigour: confidence intervals, a harder held-out set, a general check, an overlap report |
| Rewording a note changes or drops the planted fact | Automatic check; you read a sample; facts come from a fixed list |
| Safety optics | Section 9 framing; no diagnosis or treatment in the action set |
| Online RL will not connect on Hugging Face Jobs | Smoke test Sat; Brev VM if credits arrive; offline RL fallback |
| Near-duplicate checker flags templated cases | Held-out hospitals, situations and phrasing pools; per-field overlap report |
| Result does not reproduce when judges retrain | Fixed seeds, public data, two of our own seeds before submitting |

## 12. Sources

- Participant guide and its Post-training, How to submit, Best-use, Prizes, Compute and White
  Circle pages (whitecircle.notion.site); Halo `competition` branch README, read 4 Dec
- Hugging Face Jobs pricing: https://huggingface.co/docs/hub/en/jobs-pricing
- NHS Lanarkshire, Clinical Observation guidance; Royal Wolverhampton, Management of the
  Deteriorating Patient; Sheffield Health and Social Care, Deteriorating Patient policy (Nov
  2023); Norfolk and Norwich, NEWS2 guideline; NHS Lothian, NEWS2 chart guidance; Leeds
  Teaching Hospitals, NEWS2 user guide. All read as search excerpts, not in full
- Eddahchouri et al., Int J Nurs Stud 2020, doi:10.1016/j.ijnurstu.2020.103849
- Redfern et al., BMJ Open 2019 (PMC6773325); Clifton et al., BMJ Open 2015 (PMC4499704)
- Hands et al., BMJ Qual Saf 2013, doi:10.1136/bmjqs-2013-001954
- WARD, arXiv 2611.29243, https://github.com/Dingsuper-creator/WARD
- Yang et al., 2026, doi:10.1609/aaaiss.v10i1.43557
- ESCALATE, https://github.com/DavePower-cloud/ESCALATE-dataset (CC BY 4.0); data on Zenodo
  record 19224182. Files inspected 4 Dec
- Healthcare Escalation Bench, arXiv 2610.21270,
  https://github.com/Garyouki/healthcare-escalation-bench (data CC BY 4.0, code MIT). Files
  inspected 4 Dec; paper not read
- KTAS triage records: Moon et al., PLOS ONE 2019 (figshare 9779267, CC BY 4.0)
- General check sets: google/IFEval (Apache-2.0), TIGER-Lab/MMLU-Pro (MIT), GSM8K (MIT), BFCL v3
  (Apache-2.0)
- Halo's model guides for Qwen3 and Gemma 4 (`agent-docs/models/`) and its Hugging Face Jobs
  guide (`human-docs/huggingface-jobs.md`)
- Sentinel, https://github.com/bewithkhan/sentinel-clinical-triage-agent
- DETERIO-LLM, JAMIA Open 2026; ICUGuardian, arXiv 2611.37906; Syn-STARTS, arXiv 2511.14023;
  AgentAbstain, arXiv 2607.10059; World Feedback for Clinical Agents, arXiv 2607.01470
- Competitor seen in public: "Teger" phishing detector, Qwen3-4B LoRA, `ft-hf`
  (huggingface.co/spaces/duke01/teger-halo-writeup)
- Papers read as abstracts and excerpts, not in full
