# Exploratory Causal Cross-Regime Score Calibration Report

- Phase B run: `phase_b_handoff_E3_adv_safe50_buf20_h1900_seed777`
- Transfer baseline: `s2_v5_seed777` (`N=2593`, boundary 0-based=`1900`, fixed before Phase B and selected retrospectively on `S2_ext2593`)
- Evaluation contract: causal per-step rescaling evaluated with a post-reveal timely peak mask; sampled `verify_trace.npz` affine equivariance max error = `0.00e+00` (`verified=True`)
- Bootstrap: nominal paired class-stratified shot-bootstrap (`n_boot=2000`, `seed=777`), conditioning on fixed models, boundary, and calibration history; `calibration_code_sha256=318ad07a61a7`
- Frozen-Transfer denominator sensitivity (`D_T=1.020199` applied identically to T suffix): Full `Δ(C1 − T_frozen) = -0.00781` `[-0.02278, +0.00861]`; Suffix `Δ = -0.01805` `[-0.06629, +0.03646]`

## 1. Full Stream (`[0, 2593)`)

| Method | T AUROC | T pAUC10 | H AUROC | **H pAUC10** | `Δ(H − T_matched)` [95% CI] | `Δ(H − T_orig_rank)` [95% CI] |
|---|---:|---:|---:|---:|---|---|
| `uncalibrated_rank_timely_peak` | 0.9363 | 0.72459 | 0.9332 | **0.67678** | `-0.04781` `[-0.06754, -0.02868]` | `-0.04781` `[-0.06754, -0.02868]` |
| `uncalibrated_margin_peak` | 0.9342 | 0.71282 | 0.9328 | **0.70231** | `-0.01051` `[-0.02493, +0.00539]` | `-0.02228` `[-0.03822, -0.00679]` |
| `C1_frozen_margin_prior_self` | 0.9363 | 0.72459 | 0.9340 | **0.71351** | `-0.01108` `[-0.02300, +0.00197]` | `-0.01108` `[-0.02300, +0.00197]` |
| `C1_tail_affine_self` | 0.9363 | 0.72459 | 0.9345 | **0.71157** | `-0.01302` `[-0.02496, -0.00065]` | `-0.01302` `[-0.02496, -0.00065]` |
| `C1_frozen_at_handoff_past` | 0.9363 | 0.72459 | 0.9354 | **0.70931** | `-0.01527` `[-0.02783, -0.00168]` | `-0.01527` `[-0.02783, -0.00168]` |
| `C1_tail_affine_past_anchored` | 0.9363 | 0.72459 | 0.9352 | **0.71135** | `-0.01323` `[-0.02543, +0.00044]` | `-0.01323` `[-0.02543, +0.00044]` |
| `C2_symmetric_tail_z_self` | 0.9295 | 0.69310 | 0.9289 | **0.67903** | `-0.01406` `[-0.02778, -0.00047]` | `-0.04555` `[-0.06737, -0.02650]` |
| `C2_symmetric_tail_z_past` | 0.9295 | 0.69310 | 0.9296 | **0.68091** | `-0.01218` `[-0.02572, +0.00204]` | `-0.04367` `[-0.06620, -0.02312]` |
| `C3_symmetric_probit_ecdf_past` | 0.9310 | 0.69852 | 0.9332 | **0.69060** | `-0.00792` `[-0.02204, +0.00496]` | `-0.03399` `[-0.05239, -0.01667]` |

## 2. Post-Handoff (`[1900, 2593)`)

| Method | T AUROC | T pAUC10 | H AUROC | **H pAUC10** | `Δ(H − T_matched)` [95% CI] | `Δ(H − T_orig_rank)` [95% CI] |
|---|---:|---:|---:|---:|---|---|
| `uncalibrated_rank_timely_peak` | 0.9065 | 0.65995 | 0.9152 | **0.63649** | `-0.02346` `[-0.07135, +0.03105]` | `-0.02346` `[-0.07135, +0.03105]` |
| `uncalibrated_margin_peak` | 0.9060 | 0.65332 | 0.9147 | **0.63597** | `-0.01736` `[-0.06594, +0.03672]` | `-0.02398` `[-0.07406, +0.03036]` |
| `C1_frozen_margin_prior_self` | 0.9065 | 0.65995 | 0.9145 | **0.63431** | `-0.02564` `[-0.07535, +0.02843]` | `-0.02564` `[-0.07535, +0.02843]` |
| `C1_tail_affine_self` | 0.9065 | 0.65995 | 0.9119 | **0.61041** | `-0.04954` `[-0.10431, +0.00446]` | `-0.04954` `[-0.10431, +0.00446]` |
| `C1_frozen_at_handoff_past` | 0.9065 | 0.65995 | 0.9152 | **0.63649** | `-0.02346` `[-0.07135, +0.03105]` | `-0.02346` `[-0.07135, +0.03105]` |
| `C1_tail_affine_past_anchored` | 0.9065 | 0.65995 | 0.9134 | **0.62620** | `-0.03375` `[-0.08644, +0.02024]` | `-0.03375` `[-0.08644, +0.02024]` |
| `C2_symmetric_tail_z_self` | 0.9042 | 0.64870 | 0.9107 | **0.60701** | `-0.04169` `[-0.10065, +0.01693]` | `-0.05294` `[-0.10667, +0.00053]` |
| `C2_symmetric_tail_z_past` | 0.9042 | 0.64870 | 0.9134 | **0.62620** | `-0.02250` `[-0.07606, +0.03219]` | `-0.03375` `[-0.08644, +0.02024]` |
| `C3_symmetric_probit_ecdf_past` | 0.9041 | 0.64521 | 0.9130 | **0.62236** | `-0.02285` `[-0.07771, +0.03140]` | `-0.03759` `[-0.09220, +0.01840]` |
