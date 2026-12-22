# Exploratory Causal Cross-Regime Score Calibration Report

- Phase B run: `phase_b_handoff_E3_hybrid_h1900_seed137`
- Transfer baseline: `s2_v5_seed137` (`N=2593`, boundary 0-based=`1900`, fixed before Phase B and selected retrospectively on `S2_ext2593`)
- Evaluation contract: causal per-step rescaling evaluated with a post-reveal timely peak mask; sampled `verify_trace.npz` affine equivariance max error = `0.00e+00` (`verified=True`)
- Bootstrap: nominal paired class-stratified shot-bootstrap (`n_boot=2000`, `seed=137`), conditioning on fixed models, boundary, and calibration history; `calibration_code_sha256=318ad07a61a7`
- Frozen-Transfer denominator sensitivity (`D_T=1.113004` applied identically to T suffix): Full `Δ(C1 − T_frozen) = +0.00513` `[-0.00847, +0.02020]`; Suffix `Δ = +0.01195` `[-0.04282, +0.06201]`

## 1. Full Stream (`[0, 2593)`)

| Method | T AUROC | T pAUC10 | H AUROC | **H pAUC10** | `Δ(H − T_matched)` [95% CI] | `Δ(H − T_orig_rank)` [95% CI] |
|---|---:|---:|---:|---:|---|---|
| `uncalibrated_rank_timely_peak` | 0.9386 | 0.72910 | 0.9359 | **0.71193** | `-0.01717` `[-0.03289, -0.00192]` | `-0.01717` `[-0.03289, -0.00192]` |
| `uncalibrated_margin_peak` | 0.9359 | 0.71569 | 0.9340 | **0.72067** | `+0.00498` `[-0.00828, +0.01953]` | `-0.00843` `[-0.02271, +0.00588]` |
| `C1_frozen_margin_prior_self` | 0.9386 | 0.72910 | 0.9352 | **0.73104** | `+0.00194` `[-0.00993, +0.01442]` | `+0.00194` `[-0.00993, +0.01442]` |
| `C1_tail_affine_self` | 0.9386 | 0.72910 | 0.9350 | **0.72645** | `-0.00265` `[-0.01450, +0.00959]` | `-0.00265` `[-0.01450, +0.00959]` |
| `C1_frozen_at_handoff_past` | 0.9386 | 0.72910 | 0.9359 | **0.72834** | `-0.00076` `[-0.01288, +0.01167]` | `-0.00076` `[-0.01288, +0.01167]` |
| `C1_tail_affine_past_anchored` | 0.9386 | 0.72910 | 0.9357 | **0.72888** | `-0.00022` `[-0.01323, +0.01294]` | `-0.00022` `[-0.01323, +0.01294]` |
| `C2_symmetric_tail_z_self` | 0.9316 | 0.69820 | 0.9295 | **0.69960** | `+0.00139` `[-0.00933, +0.01268]` | `-0.02950` `[-0.04915, -0.01061]` |
| `C2_symmetric_tail_z_past` | 0.9316 | 0.69820 | 0.9301 | **0.70273** | `+0.00453` `[-0.00588, +0.01563]` | `-0.02637` `[-0.04601, -0.00733]` |
| `C3_symmetric_probit_ecdf_past` | 0.9338 | 0.70775 | 0.9348 | **0.71396** | `+0.00620` `[-0.00530, +0.01796]` | `-0.01515` `[-0.03099, +0.00038]` |

## 2. Post-Handoff (`[1900, 2593)`)

| Method | T AUROC | T pAUC10 | H AUROC | **H pAUC10** | `Δ(H − T_matched)` [95% CI] | `Δ(H − T_orig_rank)` [95% CI] |
|---|---:|---:|---:|---:|---|---|
| `uncalibrated_rank_timely_peak` | 0.9107 | 0.64574 | 0.9126 | **0.64905** | `+0.00331` `[-0.04762, +0.05146]` | `+0.00331` `[-0.04762, +0.05146]` |
| `uncalibrated_margin_peak` | 0.9076 | 0.63806 | 0.9135 | **0.65306** | `+0.01500` `[-0.04047, +0.06481]` | `+0.00733` `[-0.04423, +0.05566]` |
| `C1_frozen_margin_prior_self` | 0.9107 | 0.64574 | 0.9128 | **0.65062** | `+0.00488` `[-0.04667, +0.05287]` | `+0.00488` `[-0.04667, +0.05287]` |
| `C1_tail_affine_self` | 0.9107 | 0.64574 | 0.9095 | **0.62698** | `-0.01875` `[-0.07118, +0.03001]` | `-0.01875` `[-0.07118, +0.03001]` |
| `C1_frozen_at_handoff_past` | 0.9107 | 0.64574 | 0.9126 | **0.64905** | `+0.00331` `[-0.04762, +0.05146]` | `+0.00331` `[-0.04762, +0.05146]` |
| `C1_tail_affine_past_anchored` | 0.9107 | 0.64574 | 0.9110 | **0.64007** | `-0.00567` `[-0.06035, +0.04850]` | `-0.00567` `[-0.06035, +0.04850]` |
| `C2_symmetric_tail_z_self` | 0.9093 | 0.62925 | 0.9079 | **0.62672** | `-0.00253` `[-0.05338, +0.04841]` | `-0.01901` `[-0.07144, +0.02967]` |
| `C2_symmetric_tail_z_past` | 0.9093 | 0.62925 | 0.9110 | **0.64007** | `+0.01081` `[-0.04143, +0.05940]` | `-0.00567` `[-0.06035, +0.04850]` |
| `C3_symmetric_probit_ecdf_past` | 0.9081 | 0.62908 | 0.9119 | **0.64286** | `+0.01378` `[-0.03977, +0.06385]` | `-0.00288` `[-0.05678, +0.05042]` |
