# Exploratory Causal Cross-Regime Score Calibration Report

- Phase B run: `phase_b_handoff_E3_adv_safe50_buf20_h1900_seed2025`
- Transfer baseline: `s2_v5_seed2025` (`N=2593`, boundary 0-based=`1900`, fixed before Phase B and selected retrospectively on `S2_ext2593`)
- Evaluation contract: causal per-step rescaling evaluated with a post-reveal timely peak mask; sampled `verify_trace.npz` affine equivariance max error = `0.00e+00` (`verified=True`)
- Bootstrap: nominal paired class-stratified shot-bootstrap (`n_boot=2000`, `seed=2025`), conditioning on fixed models, boundary, and calibration history; `calibration_code_sha256=318ad07a61a7`
- Frozen-Transfer denominator sensitivity (`D_T=1.066296` applied identically to T suffix): Full `Δ(C1 − T_frozen) = -0.01606` `[-0.03074, -0.00120]`; Suffix `Δ = -0.05032` `[-0.10169, +0.00271]`

## 1. Full Stream (`[0, 2593)`)

| Method | T AUROC | T pAUC10 | H AUROC | **H pAUC10** | `Δ(H − T_matched)` [95% CI] | `Δ(H − T_orig_rank)` [95% CI] |
|---|---:|---:|---:|---:|---|---|
| `uncalibrated_rank_timely_peak` | 0.9342 | 0.72939 | 0.9301 | **0.68397** | `-0.04543` `[-0.06381, -0.02765]` | `-0.04543` `[-0.06381, -0.02765]` |
| `uncalibrated_margin_peak` | 0.9331 | 0.72196 | 0.9299 | **0.70560** | `-0.01636` `[-0.03077, -0.00147]` | `-0.02379` `[-0.03882, -0.00901]` |
| `C1_frozen_margin_prior_self` | 0.9342 | 0.72939 | 0.9303 | **0.71200** | `-0.01740` `[-0.03054, -0.00437]` | `-0.01740` `[-0.03054, -0.00437]` |
| `C1_tail_affine_self` | 0.9342 | 0.72939 | 0.9304 | **0.70856** | `-0.02083` `[-0.03365, -0.00788]` | `-0.02083` `[-0.03365, -0.00788]` |
| `C1_frozen_at_handoff_past` | 0.9342 | 0.72939 | 0.9319 | **0.70997** | `-0.01943` `[-0.03237, -0.00626]` | `-0.01943` `[-0.03237, -0.00626]` |
| `C1_tail_affine_past_anchored` | 0.9342 | 0.72939 | 0.9311 | **0.71061** | `-0.01878` `[-0.03095, -0.00626]` | `-0.01878` `[-0.03095, -0.00626]` |
| `C2_symmetric_tail_z_self` | 0.9273 | 0.69558 | 0.9251 | **0.67703** | `-0.01855` `[-0.03181, -0.00596]` | `-0.05237` `[-0.07473, -0.03321]` |
| `C2_symmetric_tail_z_past` | 0.9273 | 0.69558 | 0.9258 | **0.68118** | `-0.01440` `[-0.02662, -0.00217]` | `-0.04821` `[-0.06955, -0.02918]` |
| `C3_symmetric_probit_ecdf_past` | 0.9287 | 0.70033 | 0.9291 | **0.68966** | `-0.01067` `[-0.02482, +0.00309]` | `-0.03974` `[-0.05806, -0.02364]` |

## 2. Post-Handoff (`[1900, 2593)`)

| Method | T AUROC | T pAUC10 | H AUROC | **H pAUC10** | `Δ(H − T_matched)` [95% CI] | `Δ(H − T_orig_rank)` [95% CI] |
|---|---:|---:|---:|---:|---|---|
| `uncalibrated_rank_timely_peak` | 0.9083 | 0.66841 | 0.9082 | **0.61451** | `-0.05390` `[-0.10536, +0.00113]` | `-0.05390` `[-0.10536, +0.00113]` |
| `uncalibrated_margin_peak` | 0.9097 | 0.66518 | 0.9086 | **0.61573** | `-0.04945` `[-0.10039, +0.00454]` | `-0.05268` `[-0.10579, +0.00480]` |
| `C1_frozen_margin_prior_self` | 0.9083 | 0.66841 | 0.9076 | **0.61486** | `-0.05355` `[-0.10632, +0.00306]` | `-0.05355` `[-0.10632, +0.00306]` |
| `C1_tail_affine_self` | 0.9083 | 0.66841 | 0.9042 | **0.59079** | `-0.07762` `[-0.13232, -0.02171]` | `-0.07762` `[-0.13232, -0.02171]` |
| `C1_frozen_at_handoff_past` | 0.9083 | 0.66841 | 0.9082 | **0.61451** | `-0.05390` `[-0.10536, +0.00113]` | `-0.05390` `[-0.10536, +0.00113]` |
| `C1_tail_affine_past_anchored` | 0.9083 | 0.66841 | 0.9060 | **0.60849** | `-0.05992` `[-0.11138, -0.00392]` | `-0.05992` `[-0.11138, -0.00392]` |
| `C2_symmetric_tail_z_self` | 0.9048 | 0.65873 | 0.9032 | **0.59105** | `-0.06768` `[-0.12569, -0.00759]` | `-0.07736` `[-0.13213, -0.02091]` |
| `C2_symmetric_tail_z_past` | 0.9048 | 0.65873 | 0.9060 | **0.60849** | `-0.05024` `[-0.10248, +0.00881]` | `-0.05992` `[-0.11138, -0.00392]` |
| `C3_symmetric_probit_ecdf_past` | 0.9063 | 0.65646 | 0.9069 | **0.60797** | `-0.04849` `[-0.10335, +0.01256]` | `-0.06044` `[-0.11294, -0.00567]` |
