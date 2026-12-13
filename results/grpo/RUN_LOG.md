# Offline GRPO on top of the locked `ft-hf` entry (Dec 12)

Start: the locked Round 2 messy LoRA (`saaaxxx/ward-watch-round2-messy@b2a31f97`). Prompts: 560 cases (40 twin pairs from each of the 7 hard families) drawn from the 7,000 synthetic GRPO prompts in `synthetic/ward-synth-v{1,2}/grpo-hard.jsonl.gz`. Collection: 8 samples per prompt at T=1.0 on the full multi-turn episode, graded by the rule engine (1 strict, 0.25 right action only, 0 wrong, -1 malformed), with a second group after the rescore turn where a case has corrections. Training: Halo `OfflineGRPOTrainer` on the first turn, `training/qwen-synth-grpo.yaml` (z-norm advantages, KL off because the PEFT reference is the untuned base). Eval: `probe/eval_ward.py` unchanged, plain/careful, seeds 20261204-06, plus `probe/eval_general.py` base and tuned in the same job. All runs on HF Jobs, 1x H200 (`training/synth_grpo_job.sh`).

Collection (run 1, 45 min): 760 groups, 211 with differing rewards (28%, against 66 of 816 in `temporal-grpo-v1`), 390 all-fail, 159 all-pass.

| Run | Training groups | LR / steps | dev | dev-messy | dev-hard | test-fresh | test-hospitals | test-messy | test-situations |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Locked `ft-hf` | none | none | 100 / 100 | 96.3 / 96.3 | 24.1 / 9.3 | 98.1 / 98.1 | 90.7 / 92.6 | 98.1 / 96.3 | 83.3 / 83.3 |
| `synth-grpo-s1` | 211 natural + 211 anchored with the rule engine's turn | 5e-6 / 146 | 66.7 / 59.3 | 75.9 / 68.5 | 0 / 0 | 77.8 / 74.1 | 66.7 / 66.7 | 75.9 / 72.2 | 16.7 / 33.3 |
| `synth-grpo-nat-lr5e6` | 159 natural | 5e-6 / 60 | 92.6 / 92.6 | 87.0 / 87.0 | 0 / 0 | 92.6 / 92.6 | 87.0 / 87.0 | 88.9 / 88.9 | 66.7 / 83.3 |
| `synth-grpo-nat-lr15e7` | 159 natural | 1.5e-6 / 60 | 96.3 / 96.3 | 94.4 / 94.4 | 20.4 / 11.1 | 96.3 / 96.3 | 90.7 / 90.7 | 90.7 / 92.6 | 100 / 100 |
| `synth-grpo-wc-lr15e7` | 232 with rule + 0.5 x White Circle reward | 1.5e-6 / 85 | 100 / 100 | not run | 22.2 / 11.1 | 98.1 / 98.1 | 90.7 / 94.4 | 96.3 / 96.3 | 83.3 / 66.7 |

Strict paired accuracy, plain / careful, percent. General checks (IFEval /541, MMLU-Pro /280, GSM8K /200, BFCL /100): base 425/115/164/91; locked 446/128/176/92; s1 445/126/173/91; nat-lr5e6 439/124/172/93; nat-lr15e7 439/126/175/93; wc-lr15e7 442/127/173/93.

Verdict for the three rule-reward runs: each scores below the locked entry, and the loss grows with the update size (anchored > natural at 5e-6 > natural at 1.5e-6). The locked `ft-hf` entry stays. The anchored run mostly broke escalate-plus-request details (dropped or extra `request_obs` items) and escalated on oxygen-uncharted twins whose rescore lowers the band. Cost about $13 of HF credit.

## White Circle reward (`synth-grpo-wc`)

`training/ward_wc_rescore.py` replays every saved run-1 rollout through the Ward environment (the replay reproduces every recorded rule reward except the 3 token-capped turns) and scores the 1,588 unique trajectories with White Circle `view: full` in environment `6bc9a1bc-30ed-4739-98b9-604082c23f7a` on three policies: `ward-unverified-chart-skim`, `ward-unsupported-rescore` and `ward-clinical-advice` (`ward-missing-obs-ignored` stays out after its 0-TP audit). 1,518 scored; 70 stayed rate-limited after a retry pass. White Circle flagged 339 of 6,080 rollouts (178 unique trajectories), all for unsupported rescore, 255 of them in `o2_timeline` (a post-set oxygen change applied to the set). The reward is rule reward + 0.5 x the share of policies passed; 232 groups carry differing rewards, 25 only because of the White Circle term (`synth-grpo-wc/wc-manifest.json`).

Trained at the gentlest setting (1.5e-6), this is the only GRPO run that holds the locked entry: equal on dev and test-fresh, +1 pair careful on test-hospitals, -1 pair plain on test-messy and -1 pair careful on test-situations, dev-hard within a pair, general checks above base. One seed and dev-messy not run, so it is a tie, not a win: the locked `ft-hf` entry stays.
