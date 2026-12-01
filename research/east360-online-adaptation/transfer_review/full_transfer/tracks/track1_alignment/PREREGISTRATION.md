# Track 1 locked design

Only J-TEXT train1353/val160 and dev421 with membership hash
`3495cf27a8ec6c8aabf1e7a3427d1f781c4def0febd862faaa9444b4523ddf88`
are permitted. Selection uses the first210 shots. A single best configuration is
locked in `LOCK.json` before opening any remaining211 waveform or outcome.
The selected state continues from rank210; no replay or tuning on the suffix.

WP2 source pair: HistGBDT 96 iterations/15 leaves; target:32 iterations/7 leaves;
min leaf20/max bins63/lr0.1/L2=1/seed137. Target refits each16 shots after
at least8 independent positive and8 normal supports. The dual source logits,
target logit, logistic C=1/max_iter300, tanh(logits/3), and
mix=min(0.85,min(D,N)/(min(D,N)+16)) are fixed. Two adjacent stride5 endpoints
use their minimum as the issued score. A and B receive the identical matrix.

Both arms lock 5% and8% thresholds before a shot, using only source validation
normal maxima and up to128 previously revealed normal-shot maxima through the
existing WP2 weighted empirical cutoff (source prior weight16). This causal
calibration is applied identically to every variant. It differs from the
original WP2 source-only fixed line; paired issued decisions disclose this.

Step0 uses WP2 250 features and causal target prefix alignment for both arms.
Step1 uses signed asinh((x-current_prefix_median)/positive_scale). The initial
reference uses only arrived samples until32, then freezes. Scale=max(abs
prefix median, prefix IQR,0.05*past scale,1e-6); dx/dy use
max(prefix IQR,past scale). Past scale uses up to128 completed unlabeled prefixes,
with J-TEXT train fallback. The raw current-drop feature retains its A/A ratio.
There is one step1 configuration; no guessed unit, offset or polarity correction.

Step2 adds five actual HDF5 fields with last/mean32/change32 values, current
validity and trailing32 coverage; unavailable values stay NaN. Mask-only keeps
the same validity/coverage and sets all added numeric values to NaN.
Step3 adds12 causal evolution proxies on the best accepted predecessor.
The physical names denote intended diagnostic families, not certification of
the upstream extraction formulas.

Accept an increment only if mean(A,B) first210 timely AUROC improves >=0.002,
B AUROC decreases <=0.02, and sum(A,B) timely counts at the8% ranking envelope
does not decrease. Step2 must additionally exceed mask-only mean(A,B) AUROC
by >=0.002; otherwise reject as unproven signal versus missingness. Rejected
increments do not become a predecessor. No other configurations are tuned.

All later analyses are descriptive: full421/first210/last211/Q4 last105;
Ip uses only the first emitted sample already visible at rank0;
order blocks of105 × exposure tertiles locked from first210;
paired moving21-shot bootstrap500 repetitions seed137.
An empty timely scoring window retains the fixed score floor -1e4.
One strict t < down-0.030 function grades ranks and first alarms.
Model/raw waveform caches stay local and are not committed.
