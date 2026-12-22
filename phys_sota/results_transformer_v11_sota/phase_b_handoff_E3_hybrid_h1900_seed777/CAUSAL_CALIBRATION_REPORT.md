# Exploratory Causal Cross-Regime Score Calibration Report

- Phase B run: `phase_b_handoff_E3_hybrid_h1900_seed777`
- Transfer baseline: `s2_v5_seed777` (`N=2593`, boundary 0-based=`1900`, fixed before Phase B and selected retrospectively on `S2_ext2593`)
- Evaluation contract: causal per-step rescaling evaluated with a post-reveal timely peak mask; sampled `verify_trace.npz` affine equivariance max error = `0.00e+00` (`verified=True`)
- Bootstrap: nominal paired class-stratified shot-bootstrap (`n_boot=2000`, `seed=777`), conditioning on fixed models, boundary, and calibration history; `calibration_code_sha256=318ad07a61a7`
- Frozen-Transfer denominator sensitivity (`D_T=1.020199` applied identically to T suffix): Full `Δ(C1 − T_frozen) = +0.00402` `[-0.00958, +0.01925]`; Suffix `Δ = +0.00785` `[-0.04099, +0.06157]`

## 1. Full Stream (`[0, 2593)`)

| Method | T AUROC | T pAUC10 | H AUROC | **H pAUC10** | `Δ(H − T_matched)` [95% CI] | `Δ(H − T_orig_rank)` [95% CI] |
|---|---:|---:|---:|---:|---|---|
| `uncalibrated_rank_timely_peak` | 0.9363 | 0.72459 | 0.9351 | **0.69700** | `-0.02759` `[-0.04393, -0.01134]` | `-0.02759` `[-0.04393, -0.01134]` |
| `uncalibrated_margin_peak` | 0.9342 | 0.71282 | 0.9338 | **0.71485** | `+0.00204` `[-0.01114, +0.01645]` | `-0.00974` `[-0.02513, +0.00530]` |
| `C1_frozen_margin_prior_self` | 0.9363 | 0.72459 | 0.9349 | **0.72535** | `+0.00076` `[-0.01101, +0.01297]` | `+0.00076` `[-0.01101, +0.01297]` |
| `C1_tail_affine_self` | 0.9363 | 0.72459 | 0.9349 | **0.71782** | `-0.00677` `[-0.01924, +0.00599]` | `-0.00677` `[-0.01924, +0.00599]` |
| `C1_frozen_at_handoff_past` | 0.9363 | 0.72459 | 0.9361 | **0.72207** | `-0.00252` `[-0.01393, +0.01014]` | `-0.00252` `[-0.01393, +0.01014]` |
| `C1_tail_affine_past_anchored` | 0.9363 | 0.72459 | 0.9354 | **0.71969** | `-0.00490` `[-0.01637, +0.00699]` | `-0.00490` `[-0.01637, +0.00699]` |
| `C2_symmetric_tail_z_self` | 0.9295 | 0.69310 | 0.9293 | **0.68624** | `-0.00685` `[-0.02017, +0.00727]` | `-0.03835` `[-0.05948, -0.01970]` |
| `C2_symmetric_tail_z_past` | 0.9295 | 0.69310 | 0.9298 | **0.68986** | `-0.00324` `[-0.01625, +0.01054]` | `-0.03473` `[-0.05630, -0.01608]` |
| `C3_symmetric_probit_ecdf_past` | 0.9310 | 0.69852 | 0.9339 | **0.70019** | `+0.00167` `[-0.01116, +0.01516]` | `-0.02440` `[-0.04175, -0.00860]` |

## 2. Post-Handoff (`[1900, 2593)`)

| Method | T AUROC | T pAUC10 | H AUROC | **H pAUC10** | `Δ(H − T_matched)` [95% CI] | `Δ(H − T_orig_rank)` [95% CI] |
|---|---:|---:|---:|---:|---|---|
| `uncalibrated_rank_timely_peak` | 0.9065 | 0.65995 | 0.9168 | **0.65890** | `-0.00105` `[-0.04919, +0.05024]` | `-0.00105` `[-0.04919, +0.05024]` |
| `uncalibrated_margin_peak` | 0.9060 | 0.65332 | 0.9170 | **0.66196** | `+0.00863` `[-0.04004, +0.06272]` | `+0.00201` `[-0.04527, +0.05461]` |
| `C1_frozen_margin_prior_self` | 0.9065 | 0.65995 | 0.9166 | **0.66021** | `+0.00026` `[-0.04666, +0.05244]` | `+0.00026` `[-0.04666, +0.05244]` |
| `C1_tail_affine_self` | 0.9065 | 0.65995 | 0.9128 | **0.63300** | `-0.02695` `[-0.07955, +0.02922]` | `-0.02695` `[-0.07955, +0.02922]` |
| `C1_frozen_at_handoff_past` | 0.9065 | 0.65995 | 0.9168 | **0.65890** | `-0.00105` `[-0.04919, +0.05024]` | `-0.00105` `[-0.04919, +0.05024]` |
| `C1_tail_affine_past_anchored` | 0.9065 | 0.65995 | 0.9124 | **0.64382** | `-0.01613` `[-0.06646, +0.03567]` | `-0.01613` `[-0.06646, +0.03567]` |
| `C2_symmetric_tail_z_self` | 0.9042 | 0.64870 | 0.9112 | **0.63108** | `-0.01762` `[-0.07606, +0.04180]` | `-0.02887` `[-0.08007, +0.02442]` |
| `C2_symmetric_tail_z_past` | 0.9042 | 0.64870 | 0.9124 | **0.64382** | `-0.00488` `[-0.06044, +0.05408]` | `-0.01613` `[-0.06646, +0.03567]` |
| `C3_symmetric_probit_ecdf_past` | 0.9041 | 0.64521 | 0.9147 | **0.65044** | `+0.00523` `[-0.04823, +0.06340]` | `-0.00951` `[-0.05669, +0.04169]` |
