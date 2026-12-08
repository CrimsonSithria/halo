# Ward Watch Activation Probe Monitor — Run Log

## Objective

Test whether a lightweight linear activation probe on the frozen `Qwen/Qwen3-4B-Instruct-2507` + `saaaxxx/ward-watch-round2-messy` residual stream (zero retraining) can flag missed escalations (wrong `continue_monitoring` calls on patients who require `escalate`), inspired by Goodfire's activation monitors.

## Provenance

- Base model: `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75f17c01a7cc42f958dc650907174af0554`)
- Adapter: `saaaxxx/ward-watch-round2-messy` (`b2a31f978778bc06d43e841574b59aa91cc79b0d`)
- Prompt / decoding: `plain`, greedy (`do_sample=False`), `seed=20261204`
- Compute: 1x Modal H200 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`), ephemeral run `ap-9LQCDOTsQg94UUs5uATdBC`, wall time `788.9s` (app stopped on completion; `0` active tasks)
- Script: `probe/modal_activation_probe.py` + `probe/activation_probe.py`
- Artifacts:
  - `results/probe/activation-probe-report.json`
  - `results/probe/escalation_probe.json` (`mean_action`, layer 23, `C=1.0`, `threshold=0.5`)
  - `results/probe/escalation_probe_pre_action.json` (`pre_action`, layer 23, `C=1.0`, `threshold=0.5`)

## Split Hygiene & Zero-Overlap Audit

- Probe weights fit ONLY on freshly generated `probe-train` (`seed=20261230`, 312 cases: 94 escalate, 122 continue, 96 request_obs; 40% messy notes).
- Hook position, layer (`1..36`), and L2 regularization (`C in {1e-4, 1e-3, 1e-2, 1e-1, 1.0}`) selected strictly on `probe-val` (`seed=20261231`, 120 cases: 34 escalate, 47 continue, 39 request_obs; 50% messy notes) by `(val_auroc, -val_log_loss)`.
- Operating threshold calibrated strictly on in-distribution non-escalation `continue` negatives (`probe-val`, `dev`, `dev-messy`) with target FPR `<= 2%`.
- `dev-hard` (`seed=20261212`, 108 cases) was strictly held out for evaluation only. Frozen test splits (`test-fresh`, `test-hospitals`, `test-situations`, `test-messy`) were untouched.
- Visible-payload SHA-256 overlap audit: `0` overlaps between `probe-train`, `probe-val`, and all 7 eval/test splits.

## Results

### Frozen Round 2 Rollout Baseline

| Split | Cases | Strict Paired | Paired | Missed Escalation | False Alarm |
| --- | ---: | ---: | ---: | ---: | ---: |
| `probe-train` | 312 | 0.949 | 0.981 | 0.032 | 0.000 |
| `probe-val` | 120 | 0.983 | 0.983 | 0.029 | 0.000 |
| `dev` | 108 | 1.000 | 1.000 | 0.000 | 0.000 |
| `dev-messy` | 108 | 0.963 | 0.981 | 0.031 | 0.000 |
| `dev-hard` (held out) | 108 | 0.241 | 0.259 | 1.000 | 0.000 |

### Selected Activation Probes (Evaluated at Calibrated Threshold `0.5`)

| Probe (selected on `probe-val`) | Split | All AUROC | `continue` AUROC | Missed Esc Flagged (TP) | False Flags on `continue` (FP) |
| --- | --- | ---: | ---: | ---: | ---: |
| `pre_action` L23 (`C=1.0`) | `dev` | 1.0000 | — | 0 / 0 | 0 / 45 |
| `pre_action` L23 (`C=1.0`) | `dev-messy` | 1.0000 | **1.0000** | **1 / 1** | **0 / 41** |
| `pre_action` L23 (`C=1.0`) | `dev-hard` | 0.4298 | 0.4322 | 18 / 36 | 33 / 50 |
| `mean_action` L23 (`C=1.0`, best val) | `dev` | 1.0000 | — | 0 / 0 | 0 / 45 |
| `mean_action` L23 (`C=1.0`, best val) | `dev-messy` | 0.9967 | 0.9756 | 0 / 1 | 0 / 41 |
| `mean_action` L23 (`C=1.0`, best val) | `dev-hard` | 0.4699 | 0.4689 | 0 / 36 | 0 / 50 |
| `post_action` L21 (`C=1.0`) | `dev-messy` | 0.9827 | 0.7805 | 0 / 1 | 0 / 41 |
| `post_action` L21 (`C=1.0`) | `dev-hard` | 0.5382 | 0.5583 | 0 / 36 | 0 / 50 |

### Held-Out `dev-hard` Breakdown (`pre_action` L23)

| Family | `continue` Cases | Missed Esc | `continue` AUROC | Mean `p` (gold=escalate) | Mean `p` (gold=continue) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `oxygen_supersession` | 36 | 18 | 0.5031 | 0.8961 | 0.8959 |
| `post_set_plan` | 36 | 18 | 0.2994 | 0.0123 | 0.0675 |
| `allowed_partial` | 14 | 0 | — | — | 0.8177 |

### Post-Hoc 36-Layer Diagnostic Ceiling on `dev-hard` (Not Used for Selection)

Even across all 36 transformer layers, the maximum held-out `dev-hard` `on_predicted_continue` AUROC is `0.6444` (`pre_action` L9), `0.6233` (`post_action` L10), and `0.6528` (`mean_action` L19).

## Mechanistic Takeaway

1. **In-distribution noisy slip (`dev-messy`) is linearly recoverable before decoding:** `pre_action` L23 catches `1/1` missed escalation (`old_doctor_note`) with `0/41` false flags (`1.0000` AUROC), whereas post-action hooks collapse toward the emitted `continue_monitoring` token.
2. **OOD `dev-hard` failure is representational, not an output-head suppression bug:** On `oxygen_supersession`, Round 2's pre-action residual stream assigns virtually identical escalation probability to both twins (`0.8961` vs `0.8959`, AUROC `0.5031`); on `post_set_plan`, it assigns near-zero probability to both twins (`0.0123` vs `0.0675`). A linear probe on frozen Round 2 activations therefore cannot separate the `before` vs `after` temporal-ordering twins on `dev-hard`.
