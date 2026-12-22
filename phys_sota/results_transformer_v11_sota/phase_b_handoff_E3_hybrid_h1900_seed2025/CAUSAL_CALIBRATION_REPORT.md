# Exploratory Causal Cross-Regime Score Calibration Report

- Phase B run: `phase_b_handoff_E3_hybrid_h1900_seed2025`
- Transfer baseline: `s2_v5_seed2025` (`N=2593`, boundary 0-based=`1900`, fixed before Phase B and selected retrospectively on `S2_ext2593`)
- Evaluation contract: causal per-step rescaling evaluated with a post-reveal timely peak mask; sampled `verify_trace.npz` affine equivariance max error = `0.00e+00` (`verified=True`)
- Bootstrap: nominal paired class-stratified shot-bootstrap (`n_boot=2000`, `seed=2025`), conditioning on fixed models, boundary, and calibration history; `calibration_code_sha256=318ad07a61a7`
- Frozen-Transfer denominator sensitivity (`D_T=1.066296` applied identically to T suffix): Full `Δ(C1 − T_frozen) = +0.00534` `[-0.00836, +0.01934]`; Suffix `Δ = +0.01762` `[-0.03227, +0.06960]`

## 1. Full Stream (`[0, 2593)`)

| Method | T AUROC | T pAUC10 | H AUROC | **H pAUC10** | `Δ(H − T_matched)` [95% CI] | `Δ(H − T_orig_rank)` [95% CI] |
|---|---:|---:|---:|---:|---|---|
| `uncalibrated_rank_timely_peak` | 0.9342 | 0.72939 | 0.9339 | **0.70946** | `-0.01994` `[-0.03672, -0.00374]` | `-0.01994` `[-0.03672, -0.00374]` |
| `uncalibrated_margin_peak` | 0.9331 | 0.72196 | 0.9330 | **0.72656** | `+0.00460` `[-0.00904, +0.01830]` | `-0.00284` `[-0.01679, +0.01141]` |
| `C1_frozen_margin_prior_self` | 0.9342 | 0.72939 | 0.9336 | **0.73339** | `+0.00399` `[-0.00872, +0.01697]` | `+0.00399` `[-0.00872, +0.01697]` |
| `C1_tail_affine_self` | 0.9342 | 0.72939 | 0.9340 | **0.72739** | `-0.00201` `[-0.01530, +0.01075]` | `-0.00201` `[-0.01530, +0.01075]` |
| `C1_frozen_at_handoff_past` | 0.9342 | 0.72939 | 0.9345 | **0.72910** | `-0.00030` `[-0.01279, +0.01238]` | `-0.00030` `[-0.01279, +0.01238]` |
| `C1_tail_affine_past_anchored` | 0.9342 | 0.72939 | 0.9347 | **0.72714** | `-0.00225` `[-0.01619, +0.01105]` | `-0.00225` `[-0.01619, +0.01105]` |
| `C2_symmetric_tail_z_self` | 0.9273 | 0.69558 | 0.9289 | **0.69754** | `+0.00196` `[-0.01130, +0.01536]` | `-0.03186` `[-0.05436, -0.01240]` |
| `C2_symmetric_tail_z_past` | 0.9273 | 0.69558 | 0.9294 | **0.69854** | `+0.00296` `[-0.01009, +0.01617]` | `-0.03086` `[-0.05325, -0.01095]` |
| `C3_symmetric_probit_ecdf_past` | 0.9287 | 0.70033 | 0.9322 | **0.70682** | `+0.00649` `[-0.00730, +0.02092]` | `-0.02257` `[-0.04171, -0.00579]` |

## 2. Post-Handoff (`[1900, 2593)`)

| Method | T AUROC | T pAUC10 | H AUROC | **H pAUC10** | `Δ(H − T_matched)` [95% CI] | `Δ(H − T_orig_rank)` [95% CI] |
|---|---:|---:|---:|---:|---|---|
| `uncalibrated_rank_timely_peak` | 0.9083 | 0.66841 | 0.9197 | **0.68184** | `+0.01343` `[-0.03594, +0.06403]` | `+0.01343` `[-0.03594, +0.06403]` |
| `uncalibrated_margin_peak` | 0.9097 | 0.66518 | 0.9201 | **0.68394** | `+0.01875` `[-0.03071, +0.07065]` | `+0.01552` `[-0.03315, +0.06673]` |
| `C1_frozen_margin_prior_self` | 0.9083 | 0.66841 | 0.9196 | **0.68280** | `+0.01439` `[-0.03437, +0.06594]` | `+0.01439` `[-0.03437, +0.06594]` |
| `C1_tail_affine_self` | 0.9083 | 0.66841 | 0.9179 | **0.66004** | `-0.00837` `[-0.05957, +0.04337]` | `-0.00837` `[-0.05957, +0.04337]` |
| `C1_frozen_at_handoff_past` | 0.9083 | 0.66841 | 0.9197 | **0.68184** | `+0.01343` `[-0.03594, +0.06403]` | `+0.01343` `[-0.03594, +0.06403]` |
| `C1_tail_affine_past_anchored` | 0.9083 | 0.66841 | 0.9178 | **0.66484** | `-0.00358` `[-0.06035, +0.04893]` | `-0.00358` `[-0.06035, +0.04893]` |
| `C2_symmetric_tail_z_self` | 0.9048 | 0.65873 | 0.9169 | **0.65777** | `-0.00096` `[-0.05844, +0.05896]` | `-0.01064` `[-0.06202, +0.04152]` |
| `C2_symmetric_tail_z_past` | 0.9048 | 0.65873 | 0.9178 | **0.66484** | `+0.00611` `[-0.05181, +0.06333]` | `-0.00358` `[-0.06035, +0.04893]` |
| `C3_symmetric_probit_ecdf_past` | 0.9063 | 0.65646 | 0.9181 | **0.66510** | `+0.00863` `[-0.04729, +0.06480]` | `-0.00331` `[-0.05827, +0.04832]` |
