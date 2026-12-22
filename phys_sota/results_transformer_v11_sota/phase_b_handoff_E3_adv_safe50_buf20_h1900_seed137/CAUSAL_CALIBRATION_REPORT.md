# Exploratory Causal Cross-Regime Score Calibration Report

- Phase B run: `phase_b_handoff_E3_adv_safe50_buf20_h1900_seed137`
- Transfer baseline: `s2_v5_seed137` (`N=2593`, boundary 0-based=`1900`, fixed before Phase B and selected retrospectively on `S2_ext2593`)
- Evaluation contract: causal per-step rescaling evaluated with a post-reveal timely peak mask; sampled `verify_trace.npz` affine equivariance max error = `0.00e+00` (`verified=True`)
- Bootstrap: nominal paired class-stratified shot-bootstrap (`n_boot=2000`, `seed=137`), conditioning on fixed models, boundary, and calibration history; `calibration_code_sha256=318ad07a61a7`
- Frozen-Transfer denominator sensitivity (`D_T=1.113004` applied identically to T suffix): Full `Δ(C1 − T_frozen) = -0.00871` `[-0.02628, +0.01009]`; Suffix `Δ = -0.01456` `[-0.08381, +0.04397]`

## 1. Full Stream (`[0, 2593)`)

| Method | T AUROC | T pAUC10 | H AUROC | **H pAUC10** | `Δ(H − T_matched)` [95% CI] | `Δ(H − T_orig_rank)` [95% CI] |
|---|---:|---:|---:|---:|---|---|
| `uncalibrated_rank_timely_peak` | 0.9386 | 0.72910 | 0.9347 | **0.68840** | `-0.04070` `[-0.06112, -0.02205]` | `-0.04070` `[-0.06112, -0.02205]` |
| `uncalibrated_margin_peak` | 0.9359 | 0.71569 | 0.9340 | **0.70814** | `-0.00755` `[-0.02475, +0.01032]` | `-0.02096` `[-0.03820, -0.00358]` |
| `C1_frozen_margin_prior_self` | 0.9386 | 0.72910 | 0.9352 | **0.71720** | `-0.01190` `[-0.02617, +0.00288]` | `-0.01190` `[-0.02617, +0.00288]` |
| `C1_tail_affine_self` | 0.9386 | 0.72910 | 0.9358 | **0.71922** | `-0.00988` `[-0.02286, +0.00341]` | `-0.00988` `[-0.02286, +0.00341]` |
| `C1_frozen_at_handoff_past` | 0.9386 | 0.72910 | 0.9365 | **0.72068** | `-0.00843` `[-0.02237, +0.00570]` | `-0.00843` `[-0.02237, +0.00570]` |
| `C1_tail_affine_past_anchored` | 0.9386 | 0.72910 | 0.9365 | **0.72115** | `-0.00795` `[-0.02137, +0.00571]` | `-0.00795` `[-0.02137, +0.00571]` |
| `C2_symmetric_tail_z_self` | 0.9316 | 0.69820 | 0.9297 | **0.68749** | `-0.01071` `[-0.02417, +0.00196]` | `-0.04161` `[-0.06389, -0.02069]` |
| `C2_symmetric_tail_z_past` | 0.9316 | 0.69820 | 0.9306 | **0.69295** | `-0.00525` `[-0.01801, +0.00706]` | `-0.03615` `[-0.05854, -0.01511]` |
| `C3_symmetric_probit_ecdf_past` | 0.9338 | 0.70775 | 0.9348 | **0.70462** | `-0.00313` `[-0.01631, +0.00945]` | `-0.02448` `[-0.04283, -0.00706]` |

## 2. Post-Handoff (`[1900, 2593)`)

| Method | T AUROC | T pAUC10 | H AUROC | **H pAUC10** | `Δ(H − T_matched)` [95% CI] | `Δ(H − T_orig_rank)` [95% CI] |
|---|---:|---:|---:|---:|---|---|
| `uncalibrated_rank_timely_peak` | 0.9107 | 0.64574 | 0.9134 | **0.62524** | `-0.02050` `[-0.08425, +0.03419]` | `-0.02050` `[-0.08425, +0.03419]` |
| `uncalibrated_margin_peak` | 0.9076 | 0.63806 | 0.9134 | **0.62559** | `-0.01247` `[-0.08294, +0.04658]` | `-0.02015` `[-0.08530, +0.03533]` |
| `C1_frozen_margin_prior_self` | 0.9107 | 0.64574 | 0.9132 | **0.62411** | `-0.02163` `[-0.08643, +0.03429]` | `-0.02163` `[-0.08643, +0.03429]` |
| `C1_tail_affine_self` | 0.9107 | 0.64574 | 0.9103 | **0.61207** | `-0.03366` `[-0.09420, +0.01998]` | `-0.03366` `[-0.09420, +0.01998]` |
| `C1_frozen_at_handoff_past` | 0.9107 | 0.64574 | 0.9134 | **0.62524** | `-0.02050` `[-0.08425, +0.03419]` | `-0.02050` `[-0.08425, +0.03419]` |
| `C1_tail_affine_past_anchored` | 0.9107 | 0.64574 | 0.9122 | **0.61835** | `-0.02739` `[-0.08932, +0.02756]` | `-0.02739` `[-0.08932, +0.02756]` |
| `C2_symmetric_tail_z_self` | 0.9093 | 0.62925 | 0.9090 | **0.60719** | `-0.02207` `[-0.08566, +0.03698]` | `-0.03855` `[-0.10005, +0.01789]` |
| `C2_symmetric_tail_z_past` | 0.9093 | 0.62925 | 0.9122 | **0.61835** | `-0.01090` `[-0.07423, +0.04797]` | `-0.02739` `[-0.08932, +0.02756]` |
| `C3_symmetric_probit_ecdf_past` | 0.9081 | 0.62908 | 0.9123 | **0.61416** | `-0.01491` `[-0.07666, +0.04039]` | `-0.03157` `[-0.09630, +0.02503]` |
