# exp_ceil: noise ceilings for Task 2 / Task 3 identification (2,748-way)

All numbers use the cached b5 features (5 bins x unit, z-scored per session) unless stated. "top1" = row argmax, "hung" = Hungarian
one-to-one assignment (max total log-likelihood), "sink" = Sinkhorn marginal-posterior argmax. Chance = 0.036%.
SE quoted is binomial sqrt(p(1-p)/n) over the n test rows pooled (rows share templates, so it is a slight underestimate).
Scripts: lib.py, step1.py (within-session real + simulation), step2.py (cross-session), step3.py (feature sets), *.jsonl raw records.

**Status of every number:** "REAL" = measured on held-out real trials (templates, covariances and scale factors never see the tested
trials). "SIM" = simulation; simulated numbers are model-based estimates, not measurements.
The cross-fitted GPU encoder predictions (/home/user/work/exp_gpu/pred_{mouse}.npz, `b5_cnn2_cf`, read-only) were used in addition to the
listed data, only to give the simulation a realistic template geometry and as a real-data reference classifier.

## Step 1: within-session ceilings

### 1.0 Method notes (what was tried, what failed)
* Real: template = mean of 3 (or 2) repeats, pooled within-glyph noise covariance of those repeats with diagonal shrinkage a
  (a = 0.02 mice1 / 0.05 mice2 for 3 repeats, 0.02 for 2 repeats: the value picked by inner leave-one-training-repeat-out NLL in every
  fold where it was run, then fixed), empirical-Bayes Gaussian likelihood, test = held-out trial (or mean of the 2 held-out trials).
* First simulation attempt (ground truth = 4-repeat means, eigenvalue-clipped signal covariance) was REJECTED: it predicted 6.5% for the
  3->1 task where the real data give 0.45%, because clipping the noisy template spectrum triples the apparent signal
  (old/ has the script). Empirical templates carry ~2.4% signal variance per feature, so they cannot serve as ground truth.
* Adopted simulation: whitener W from one random half of the glyphs (G1); everything else from the other half (G2), so noise seen through
  the classifier is out-of-sample. Noise = real whitened single-trial residuals of G2 resampled at random ("resamp"; a Gaussian with the
  same covariance and a variant drawing residuals only from the 20 nearest glyphs "knn" give the same answer within ~1-2 points).
  Ground-truth templates = cross-fitted encoder predictions E for all 2,748 glyphs, in three versions:
  lo = b*E (regression scale), mid = E rescaled to the unbiased total signal energy tr_sig, hi = b*E + independent isotropic residual
  carrying the unexplained energy. Classifier = Euclidean distance in W coordinates to the noise-free templates.
* Calibrated world ("cal", the one I trust): the ceiling is set by distances between NEAR-neighbour templates, so I measured them on
  real data: for each glyph and its 30 encoder-nearest glyphs (both in G2) the cross-validated (crossnobis, repeat halves) squared
  whitened distance, which is unbiased for the true template distance. Regressing true d^2 on encoder d^2 gives slope 1.61 +- 0.10
  (mice1) / 1.30 +- 0.08 (mice2) and intercept -0.26 +- 0.58 / -0.04 +- 0.27, i.e. true near-neighbour templates are 1.3-1.6x further
  apart (in d^2) than the encoder says and there is no detectable glyph-specific component that separates encoder-identical glyphs
  (independent-residual "hi" world is rejected: it predicts +2*delta-energy = +1.5 to +4 on every pair). cal = sqrt(slope)*E (+ iso
  component tau = max(intercept/2, 0)); variants: intercept +-2 SE, residual inside the encoder subspace (prop), kNN noise, whitener a=0.3.


### mice1: REAL data (measured), top1 / hung / sink in %

| session | 3 repeats -> 1 held-out trial (n=10,992) | 2 repeats -> mean of other 2 (n=8,244) | encoder cf templates -> 1 trial (n=10,992) | encoder + EB blend with 3 repeats -> 1 trial | encoder cf templates -> 4-trial mean (n=2,748) |
|---|---|---|---|---|---|
| 1 |  0.44 /  0.59 /  0.62 |  0.19 /  0.40 /  0.33 |  4.83 /  4.75 /  5.44 |  0.90 /  0.98 /   -   | 22.74 / 25.73 / 27.04 |
| 2 |  0.71 /  0.80 /  0.90 |  0.59 /  0.74 /  0.81 |  7.55 /  7.51 /  8.37 |  1.66 /  1.73 /   -   | 31.40 / 33.37 / 34.79 |
| 3 |  0.46 /  0.57 /  0.57 |  0.29 /  0.46 /  0.47 |  4.93 /  4.81 /  5.15 |  1.04 /  0.99 /   -   | 20.09 / 21.47 / 22.67 |
| 4 |  0.55 /  0.55 /  0.54 |  0.27 /  0.44 /  0.45 |  5.90 /  6.14 /  6.48 |  1.35 /  1.31 /   -   | 25.80 / 27.84 / 28.82 |
| all |  0.54 /  0.63 /  0.66 |  0.34 /  0.51 /  0.52 |  5.80 /  5.80 /  6.36 |  1.23 /  1.25 /   -   | 25.01 / 27.10 / 28.33 |

### mice1: SIMULATION validation (same pipelines run on simulated data; compare with the REAL row), top1 / hung in %

| quantity | REAL | sim world lo | sim world mid | sim world hi |
|---|---|---|---|---|
| 3v1 |  0.54 /  0.63 |  0.12 /  0.24 |  0.17 /  0.27 |  0.22 /  0.32 |
| 2v2 |  0.34 /  0.51 |  0.08 /  0.15 |  0.07 /  0.21 |  0.14 /  0.24 |
| enc_v1 |  5.80 /  5.80 | n/a | n/a |  9.66 /  8.52 |
| encblend3_v1 |  1.23 /  1.25 | n/a | n/a |  0.27 /  0.35 |
| enc_v4 | 25.01 / 27.10 | n/a | n/a | 50.36 / 53.95 |

### mice1: SIMULATED ceiling with noise-free templates (encoder-geometry worlds), top1 / hung / sink in %, mean over 4 sessions

| world | noise | 1 trial (Task 3) | 4-trial mean (Task 2) |
|---|---|---|---|
| lo | resamp |  9.77 /  8.39 /  9.86 | 51.11 / 54.61 / 57.43 |
| lo | gauss |  8.95 /  8.43 /   -   | 51.75 / 55.73 /   -   |
| mid | resamp | 12.82 / 11.81 / 13.08 | 61.27 / 67.75 / 68.65 |
| mid | gauss | 12.40 / 12.23 /   -   | 62.05 / 68.22 /   -   |
| hi | resamp | 19.78 / 18.79 / 20.31 | 85.51 / 92.99 / 93.40 |
| hi | gauss | 19.76 / 18.62 /   -   | 85.76 / 93.40 /   -   |

per-session world parameters: s1: noise infl 1.18, tr_sig 11.15, tr_enc 8.57, b 1.03, FEV_w 0.82; s2: noise infl 1.18, tr_sig 14.16, tr_enc 10.61, b 1.02, FEV_w 0.78; s3: noise infl 1.20, tr_sig 11.46, tr_enc 9.07, b 1.02, FEV_w 0.82; s4: noise infl 1.19, tr_sig 12.24, tr_enc 9.37, b 1.02, FEV_w 0.79

### mice2: REAL data (measured), top1 / hung / sink in %

| session | 3 repeats -> 1 held-out trial (n=10,992) | 2 repeats -> mean of other 2 (n=8,244) | encoder cf templates -> 1 trial (n=10,992) | encoder + EB blend with 3 repeats -> 1 trial | encoder cf templates -> 4-trial mean (n=2,748) |
|---|---|---|---|---|---|
| 1 |  0.45 /  0.43 /  0.41 |  0.32 /  0.36 /  0.41 |  2.72 /  2.66 /  2.94 |  0.90 /  0.93 /   -   | 13.43 / 13.68 / 14.41 |
| 2 |  0.39 /  0.36 /  0.45 |  0.27 /  0.40 /  0.38 |  2.32 /  2.07 /  2.30 |  0.91 /  0.89 /   -   | 11.28 / 10.15 / 11.68 |
| 3 |  0.42 /  0.39 /  0.51 |  0.30 /  0.27 /  0.28 |  2.75 /  2.56 /  2.87 |  1.16 /  0.99 /   -   | 15.07 / 14.81 / 15.43 |
| 4 |  0.38 /  0.30 /  0.39 |  0.28 /  0.32 /  0.39 |  2.31 /  1.89 /  2.32 |  0.83 /  0.72 /   -   | 10.84 / 11.39 / 11.97 |
| all |  0.41 /  0.37 /  0.44 |  0.29 /  0.34 /  0.36 |  2.52 /  2.29 /  2.61 |  0.95 /  0.88 /   -   | 12.65 / 12.51 / 13.37 |

### mice2: SIMULATION validation (same pipelines run on simulated data; compare with the REAL row), top1 / hung in %

| quantity | REAL | sim world lo | sim world mid | sim world hi |
|---|---|---|---|---|
| 3v1 |  0.41 /  0.37 |  0.13 /  0.28 |  0.27 /  0.32 |  0.15 /  0.16 |
| 2v2 |  0.29 /  0.34 |  0.09 /  0.18 |  0.15 /  0.18 |  0.13 /  0.20 |
| enc_v1 |  2.52 /  2.29 | n/a | n/a |  4.08 /  3.74 |
| encblend3_v1 |  0.95 /  0.88 | n/a | n/a |  0.40 /  0.50 |
| enc_v4 | 12.65 / 12.51 | n/a | n/a | 27.34 / 27.46 |

### mice2: SIMULATED ceiling with noise-free templates (encoder-geometry worlds), top1 / hung / sink in %, mean over 4 sessions

| world | noise | 1 trial (Task 3) | 4-trial mean (Task 2) |
|---|---|---|---|
| lo | resamp |  4.16 /  3.81 /  4.27 | 27.77 / 27.82 / 30.21 |
| lo | gauss |  4.43 /  3.83 /   -   | 27.72 / 27.76 /   -   |
| mid | resamp |  5.37 /  4.82 /  5.57 | 34.16 / 35.17 / 37.72 |
| mid | gauss |  5.44 /  4.87 /   -   | 33.22 / 34.56 /   -   |
| hi | resamp |  8.06 /  7.35 /  8.43 | 54.96 / 58.65 / 61.02 |
| hi | gauss |  7.85 /  7.01 /   -   | 55.67 / 59.19 /   -   |

per-session world parameters: s1: noise infl 1.07, tr_sig 8.81, tr_enc 7.55, b 0.99, FEV_w 0.84; s2: noise infl 1.08, tr_sig 6.25, tr_enc 5.41, b 0.98, FEV_w 0.84; s3: noise infl 1.08, tr_sig 7.67, tr_enc 7.12, b 0.98, FEV_w 0.90; s4: noise infl 1.07, tr_sig 6.60, tr_enc 5.67, b 0.96, FEV_w 0.79

### mice1: calibration of local template geometry on REAL crossnobis distances (file a=default): slope=1.638, se_slope=0.103, intercept=-0.260, se_intercept=0.583, tau=0.000, tau_hi=0.453, tau_lo=0.000, slope_used=1.606, slope_at_tau_hi=1.494, slope_at_tau_lo=1.606

### mice1: calibration of local template geometry on REAL crossnobis distances (file a=default): slope=1.609, se_slope=0.094, intercept=-0.139, se_intercept=0.509, tau=0.000, tau_hi=0.439, tau_lo=0.000, slope_used=1.592, slope_at_tau_hi=1.480, slope_at_tau_lo=1.592
* s1: slope 1.30+-0.22, intercept 1.64+-1.11; (enc d2, true d2, SE) by neighbour rank: nn0-1: 2.73->4.42+-0.79; nn1-5: 3.99->5.82+-0.53; nn5-15: 5.25->8.47+-0.46; nn15-30: 6.33->10.22+-0.45; random pairs 17.2->22.1
* s2: slope 1.82+-0.13, intercept -0.97+-1.01; (enc d2, true d2, SE) by neighbour rank: nn0-1: 3.23->5.20+-0.80; nn1-5: 4.88->8.95+-0.55; nn5-15: 6.56->11.23+-0.50; nn15-30: 7.96->13.01+-0.49; random pairs 21.2->28.1
* s3: slope 1.72+-0.27, intercept -1.63+-1.39; (enc d2, true d2, SE) by neighbour rank: nn0-1: 2.75->3.87+-0.80; nn1-5: 4.00->6.07+-0.54; nn5-15: 5.22->7.61+-0.51; nn15-30: 6.21->8.60+-0.51; random pairs 18.0->23.3
* s4: slope 1.46+-0.19, intercept 1.16+-1.11; (enc d2, true d2, SE) by neighbour rank: nn0-1: 3.02->4.63+-0.81; nn1-5: 4.44->7.61+-0.55; nn5-15: 5.80->10.07+-0.48; nn15-30: 6.91->11.05+-0.49; random pairs 18.8->24.7
* s1: slope 1.34+-0.20, intercept 1.34+-0.96; (enc d2, true d2, SE) by neighbour rank: nn0-1: 2.58->4.16+-0.67; nn1-5: 3.80->5.80+-0.45; nn5-15: 5.02->8.26+-0.40; nn15-30: 6.08->9.52+-0.38; random pairs 16.8->21.9
* s2: slope 1.78+-0.11, intercept -0.86+-0.87; (enc d2, true d2, SE) by neighbour rank: nn0-1: 3.08->5.13+-0.68; nn1-5: 4.69->8.46+-0.47; nn5-15: 6.33->10.63+-0.43; nn15-30: 7.72->12.46+-0.42; random pairs 21.0->27.6
* s3: slope 1.68+-0.25, intercept -1.32+-1.24; (enc d2, true d2, SE) by neighbour rank: nn0-1: 2.63->4.15+-0.68; nn1-5: 3.85->5.97+-0.46; nn5-15: 5.04->7.37+-0.44; nn15-30: 6.02->8.33+-0.45; random pairs 17.9->23.0
* s4: slope 1.42+-0.17, intercept 1.31+-0.97; (enc d2, true d2, SE) by neighbour rank: nn0-1: 2.88->4.54+-0.69; nn1-5: 4.26->7.44+-0.48; nn5-15: 5.60->9.63+-0.42; nn15-30: 6.69->10.64+-0.42; random pairs 18.7->24.3

| mice1 calibrated world | whitener a | noise | 1 trial: top1 / hung / sink | 4-trial mean: top1 / hung / sink | per-session 4-trial hung |
|---|---|---|---|---|---|
| cal_iso | 0.3 | knn | 16.80 / 16.44 / 17.60 | 72.35 / 80.42 / 82.02 | 79 87 75 |
| cal_iso | 0.3 | resamp | 19.14 / 17.97 / 19.98 | 74.50 / 82.65 / 83.58 | 82 90 75 83 |
| cal_iso | None | knn | 15.56 / 15.21 / 16.29 | 69.29 / 77.10 / 77.87 | 74 84 71 80 |
| cal_iso | None | resamp | 17.19 / 16.27 / 17.75 | 71.60 / 79.14 / 80.29 | 78 87 72 79 |
| cal_iso_tau+2se | None | resamp | 17.84 / 16.45 /   -   | 75.00 / 83.25 /   -   | 82 90 78 83 |
| cal_iso_tau-2se | None | resamp | 17.42 / 16.28 /   -   | 70.92 / 78.28 /   -   | 77 86 71 79 |
| cal_prop | None | resamp | 17.50 / 16.15 /   -   | 71.12 / 78.86 /   -   | 77 86 73 79 |

### mice2: calibration of local template geometry on REAL crossnobis distances (file a=default): slope=1.311, se_slope=0.082, intercept=-0.042, se_intercept=0.272, tau=0.000, tau_hi=0.251, tau_lo=0.000, slope_used=1.302, slope_at_tau_hi=1.197, slope_at_tau_lo=1.302

### mice2: calibration of local template geometry on REAL crossnobis distances (file a=default): slope=1.307, se_slope=0.077, intercept=-0.066, se_intercept=0.248, tau=0.000, tau_hi=0.216, tau_lo=0.000, slope_used=1.293, slope_at_tau_hi=1.200, slope_at_tau_lo=1.293
* s1: slope 1.27+-0.13, intercept 0.66+-0.51; (enc d2, true d2, SE) by neighbour rank: nn0-1: 1.71->2.70+-0.49; nn1-5: 2.40->3.73+-0.35; nn5-15: 3.14->4.65+-0.30; nn15-30: 3.81->5.50+-0.29; random pairs 15.2->17.8
* s2: slope 1.32+-0.18, intercept -0.11+-0.53; (enc d2, true d2, SE) by neighbour rank: nn0-1: 1.44->1.71+-0.50; nn1-5: 1.98->2.55+-0.33; nn5-15: 2.54->3.38+-0.29; nn15-30: 3.05->3.82+-0.28; random pairs 10.7->12.5
* s3: slope 1.30+-0.18, intercept -0.85+-0.65; (enc d2, true d2, SE) by neighbour rank: nn0-1: 1.81->1.56+-0.51; nn1-5: 2.49->2.08+-0.34; nn5-15: 3.23->3.52+-0.30; nn15-30: 3.91->4.24+-0.30; random pairs 14.2->15.4
* s4: slope 1.44+-0.16, intercept -0.08+-0.47; (enc d2, true d2, SE) by neighbour rank: nn0-1: 1.47->1.70+-0.49; nn1-5: 2.03->3.05+-0.32; nn5-15: 2.63->3.74+-0.29; nn15-30: 3.16->4.40+-0.28; random pairs 11.4->13.2
* s1: slope 1.26+-0.13, intercept 0.51+-0.48; (enc d2, true d2, SE) by neighbour rank: nn0-1: 1.65->2.76+-0.45; nn1-5: 2.33->3.29+-0.31; nn5-15: 3.05->4.31+-0.27; nn15-30: 3.72->5.25+-0.26; random pairs 15.4->17.8
* s2: slope 1.31+-0.16, intercept -0.23+-0.46; (enc d2, true d2, SE) by neighbour rank: nn0-1: 1.36->1.47+-0.45; nn1-5: 1.88->2.32+-0.30; nn5-15: 2.43->3.08+-0.26; nn15-30: 2.93->3.50+-0.25; random pairs 10.7->12.2
* s3: slope 1.28+-0.18, intercept -0.60+-0.62; (enc d2, true d2, SE) by neighbour rank: nn0-1: 1.74->1.58+-0.46; nn1-5: 2.40->2.21+-0.31; nn5-15: 3.13->3.54+-0.27; nn15-30: 3.81->4.25+-0.28; random pairs 14.3->15.5
* s4: slope 1.49+-0.15, intercept -0.17+-0.42; (enc d2, true d2, SE) by neighbour rank: nn0-1: 1.37->1.27+-0.44; nn1-5: 1.89->2.85+-0.29; nn5-15: 2.45->3.54+-0.26; nn15-30: 2.97->4.19+-0.26; random pairs 11.1->12.8

| mice2 calibrated world | whitener a | noise | 1 trial: top1 / hung / sink | 4-trial mean: top1 / hung / sink | per-session 4-trial hung |
|---|---|---|---|---|---|
| cal_iso | 0.3 | knn |  5.96 /  5.70 /  6.19 | 39.27 / 40.95 / 43.73 | 46 35 45 37 |
| cal_iso | 0.3 | resamp |  6.39 /  5.84 /  6.44 | 39.74 / 41.04 / 43.54 | 46 36 45 36 |
| cal_iso | None | knn |  5.75 /  5.63 /  5.98 | 39.09 / 40.82 / 44.05 | 45 35 46 37 |
| cal_iso | None | resamp |  6.40 /  5.71 /  6.39 | 39.02 / 40.69 / 42.90 | 46 36 45 36 |
| cal_iso_tau+2se | None | resamp |  6.67 /  5.92 /   -   | 42.63 / 44.95 /   -   | 49 39 49 42 |
| cal_iso_tau-2se | None | resamp |  6.31 /  5.90 /   -   | 39.47 / 41.13 /   -   | 45 35 45 39 |
| cal_prop | None | resamp |  6.61 /  5.83 /   -   | 39.56 / 41.18 /   -   | 45 36 47 38 |

SE: every simulated cell is the mean of 4 sessions x 2 draws x 2,748 rows (binomial SE <= 0.35 points); the spread between sessions
(last column) and the calibration uncertainty (rows tau+-2se: +-4 points) dominate. Real cells: SE 0.03-0.04 points for the
0.3-0.7% rows, 0.11 for encoder->1 trial (mice1 5.8%), 0.07 (mice2 2.5%), 0.41 / 0.32 for encoder->4-trial mean.

### 1.1 Reading of step 1
* (a) REAL, no model, Task-3-like (3 repeats -> 1 trial): 0.54% (mice1) / 0.41% (mice2) top1; one-to-one 0.63% / 0.37% (Hungarian),
  0.66% / 0.44% (Sinkhorn). (b) REAL Task-2-like within session (2 repeats -> mean of 2): 0.34% / 0.29%, one-to-one 0.5% / 0.35%.
  Empirical templates are useless at this SNR.
* REAL with image-only (glyph-cross-fitted) encoder templates, same session: 5.8% / 2.5% for one trial, 25% / 12.7% (27-28% / 12.5-13.4%
  one-to-one) for the 4-trial mean.
* Validation of the simulation: (i) local template distances match real crossnobis distances by construction of cal (this is the
  quantity the ceiling depends on); (ii) Gaussian vs resampled vs neighbour-resampled real residuals agree; (iii) my Task-3 ceiling
  (17% / 6.4%) matches the independent figure in FINDINGS (17% / 7%). Known mismatches, stated plainly: the simulated worlds
  under-predict the real empirical-template accuracy (3->1: real 0.54% / 0.41% vs 0.12-0.32% simulated) and the "hi" world over-predicts
  what cross-fitted encoder templates achieve (4-trial: 50% / 27% simulated vs 25% / 12.7% real). The second is explained (the
  encoder error is smooth and lies inside the signal subspace, variance 0.05-0.27 along nearest-neighbour directions against 0.3 for
  the 4-trial noise, not isotropic); the first is not fully explained (probably a heavy-tailed minority of very distinctive glyphs)
  and means the true ceiling could be somewhat above the cal figures.
* SIM ceiling, noise-free templates, b5 features, linear-Gaussian matching (cal world; range = calibration variants and whitener):
  - Task 3 (one trial): mice1 17% top1 (16-20%), one-to-one 16-18% (up to 20%); mice2 6.4% (5.7-7%).
  - Task 2 (4-trial mean): mice1 72% top1, 79-80% one-to-one (range 77-86%; sessions 72-90%); mice2 39% top1, 41-44% one-to-one
    (range 41-45%; sessions 35-49%).
* Official OCF of the simulated ceiling decisions (ocf.py, official scorer, 150 wrong rows per cell, session 1 of each mouse): a wrong
  answer at the ceiling scores 17.4 +- 0.7 (mice2) / 18.4-20.3 +- 0.9 (mice1) for one trial and 20.4 +- 0.9 (mice2) / 26 +- 1.2
  (mice1) for the 4-trial mean (random wrong pair: 12.3). Expected OCF of the simulated decisions: Task 3 31-33 (mice1), 23-24 (mice2);
  Task 2 84.5 one-to-one at 79% (mice1), 55-57 at 43-46% (mice2). So OCF ~= 20 + 80*accuracy is a fair approximation.

## Step 2 (written first because it finished first): cross-session Task-2-like, REAL data, no encoder

Template = mean of the 12 trials of the three other sessions; test = 4-trial mean of the held-out session; 2,748 candidates.
Covariances never use the held-out session: (i) within-glyph noise cov of the 3 training sessions /4; (ii) "between": covariance of
(session mean - 3-session mean) over the training sessions, x2 (= predictive covariance incl. session-to-session template change);
(iii) same with empirical-Bayes shrinkage of the templates. Diagonal shrinkage chosen by inner leave-one-training-session-out NLL.
n = 2,748 rows per held-out session, 10,992 per mouse (SE of the mouse mean ~0.18 points at 3.5-4%).

| mouse | method | top1 per held-out session 1..4 | mean top1 | mean hung | mean sink |
|---|---|---|---|---|---|
| mice1 | within-cov, plain | 1.3 / 3.1 / 1.6 / 3.9 % | 2.5% | 3.8% | 3.7% |
| mice1 | between-cov + EB | 2.2 / 5.1 / 2.2 / 4.7 % | 3.5% | 3.8% | 3.9% |
| mice1 | single other session as template (12 pairs) | | 0.25% | 1.0% | |
| mice1 | ridge map, 3 session means concatenated -> held-out (5-fold over glyphs) | 0.1 / 2.2 / 0.1 / 3.4 % | 1.4% | 1.6% | 1.7% |
| mice1 | ridge map, 12-trial mean -> held-out | 0.8 / 1.6 / 0.9 / 1.7 % | 1.3% | 1.5% | 1.5% |
| mice2 | within-cov, plain | 1.2 / 1.0 / 2.6 / 1.7 % | 1.6% | 2.4% | 2.4% |
| mice2 | between-cov + EB | 2.9 / 2.6 / 4.8 / 4.0 % | 3.6% | 4.1% | 4.2% |
| mice2 | single other session as template (12 pairs) | | 0.29% | 0.7% | |
| mice2 | ridge map, cat3 | 0.5 / 0.7 / 1.2 / 0.8 % | 0.8% | 1.0% | 0.9% |
| mice2 | ridge map, mean12 | 0.5 / 0.3 / 1.1 / 0.8 % | 0.7% | 0.9% | 0.9% |

Ridge MSE (z units, per feature): 0.257 (mice1) / 0.253 (mice2) against 0.331 / 0.325 for the raw 12-trial mean; the 4-trial test
mean itself has noise variance ~0.244, so both are at the noise floor and the gain is pure shrinkage. A supervised linear map between
sessions does NOT beat EB-shrunk averaging; nothing is gained by "re-aligning units".

Unit stability (signal correlation between two sessions' 4-trial means divided by the geometric mean of their split-half
reliabilities; 1 = tuning identical across sessions; pooled over the 670 / 390 features):
* mice1: s1-s2 0.92, s1-s3 0.63, s1-s4 0.80, s2-s3 0.73, s2-s4 0.99, s3-s4 1.09  (mean 0.86; session 3 and session 1 are the outliers,
  matching the largest fitted glyph shifts in FINDINGS: s1 -3.2 px, s3 +2.8 px).
* mice2: 0.88, 1.10, 0.97, 1.08, 1.06, 1.06 (mean 1.03): tuning is as reproducible across sessions as within a session.
  So mice2's low Task 2 score is NOT caused by unit instability.

Take-away: with empirical templates only (no image model) Task 2 is 3.5-4%: the per-glyph signal is ~2.4% of single-trial variance
per feature, so 12 trials are far too few; every useful template has to come from an image->response model that pools across glyphs.

## Step 3: information content of feature sets (REAL data)

With empirical templates the identification rate is ~0.5% for every feature set (b5 0.44%, w4 0.69% top1 on mice1 session 1, n=10,992,
SE 0.07), which cannot rank features. I therefore measured the quantity the ceiling depends on: the achieved linear discriminability
d'^2 = (mean |Delta|^2)^2 / mean(Delta' N Delta) of HARD glyph pairs (each glyph vs its 10 nearest neighbours in the b5 encoder geometry;
the same pairs for all feature sets), with Delta cross-validated between repeat halves (unbiased), whitener from glyph half G1, pairs in
one half of G2 and the noise covariance N from the other half of G2 (all out-of-sample). SE = bootstrap over pairs (687 x 2 glyphs x 10).
Features from raw spikes: sqrt(count+3/8), z-scored. "pcK" = per-unit temporal PCA (K comps) of fine-binned sqrt counts.

| mouse-session | feature set | D | best a | d'^2 hard pairs (10 enc-NN) +- SE | relative to b5 | d'^2 random pairs | d'^2 hard pairs at a=0.02 |
|---|---|---|---|---|---|---|---|
| mice1 s1 | b5 | 670 | 0.3 | 6.08 +- 0.36 | 1.00 | 17.5 | 5.83 |
| mice1 s1 | w4 | 536 | 0.3 | 5.88 +- 0.31 | 0.97 | 16.8 | 5.50 |
| mice1 s1 | b10 | 1340 | 0.3 | 7.50 +- 0.59 | 1.23 | 19.2 | 6.77 |
| mice1 s1 | b5+w4 | 1206 | 0.3 | 6.51 +- 0.39 | 1.07 | 17.9 | 6.28 |
| mice1 s1 | b5+b10 | 2010 | 0.3 | 7.27 +- 0.56 | 1.20 | 18.6 | 7.02 |
| mice1 s1 | count_40_250 | 134 | 0.1 | 4.72 +- 0.18 | 0.78 | 14.5 | 4.70 |
| mice1 s1 | b5+pre40 | 804 | 0.3 | 6.35 +- 0.38 | 1.04 | 17.9 | 5.91 |
| mice1 s1 | latency | 134 | 0.1 | 1.26 +- 0.14 | 0.21 | 3.8 | 1.26 |
| mice1 s1 | b5+latency | 804 | 0.3 | 6.01 +- 0.38 | 0.99 | 17.5 | 5.73 |
| mice1 s1 | bins25_0_250 | 1340 | 0.6 | 5.72 +- 0.52 | 0.94 | 18.0 | 3.92 |
| mice1 s1 | bins10_pc10 | 1340 | 0.6 | 3.87 +- 0.50 | 0.64 | 14.9 | 3.14 |
| mice1 s1 | bins4_pc10 | 1340 | 0.3 | 5.55 +- 0.51 | 0.91 | 14.9 | 5.25 |
| mice1 s1 | bins2_pc10 | 1340 | 0.6 | 4.16 +- 0.47 | 0.68 | 13.2 | 3.15 |
| mice1 s1 | bins10_0_250 (10-ms bins, all units) | 3350 | 0.6 | 4.68 +- 0.58 | 0.77 | 17.3 | 3.62 (a=0.1) |
| mice1 s2 | b5 | 670 | 0.3 | 8.10 +- 0.38 | 1.00 | 21.3 | 7.49 |
| mice1 s2 | b10 | 1340 | 0.6 | 10.43 +- 0.51 | 1.29 | 23.6 | 8.57 |
| mice1 s2 | count_40_250 | 134 | 0.1 | 6.12 +- 0.19 | 0.76 | 17.2 | 6.12 |
| mice2 s1 | b5 | 390 | 0.3 | 3.28 +- 0.26 | 1.00 | 14.8 | 3.19 |
| mice2 s1 | w4 | 312 | 0.1 | 3.01 +- 0.25 | 0.92 | 13.4 | 2.99 |
| mice2 s1 | b10 | 780 | 0.3 | 3.66 +- 0.37 | 1.11 | 15.6 | 3.59 |
| mice2 s1 | count_40_250 | 78 | 0.1 | 2.43 +- 0.11 | 0.74 | 11.8 | 2.43 |

* Time-resolved counts beat the plain 40-250 ms count by ~30% (b5/count = 1.3).
* 21-ms bins (b10) give +23%, +29% (mice1 s1, s2) and +11% (mice2 s1) more d'^2 on hard pairs than b5 (each ~1-2.5 SE; consistent
  sign in 3/3 sessions; average about +20%). w4 and b5 are equivalent; concatenations add nothing beyond b10.
* No sign of extra identity information in finer timing with linear read-out: 25-ms bins over 0-250 ms 0.94, raw 10-ms bins 0.77, per-unit temporal PCA of
  10 / 4 / 2 ms bins 0.64-0.91 (these are lossy and noisier, so this does not prove absence), first-spike latency alone 0.21 and
  adds nothing to b5 (0.99); the 0-40 ms pre-response count adds +4% (not significant).
* Raw 10-ms bins (3,350 dims) score 0.77 of b5: with 4,122 noise degrees of freedom the covariance cannot be estimated well
  enough (noise inflation 1.09-2.27), so this is an estimation limit, not evidence about information content.
* Covariance shrinkage: a=0.3 instead of 0.02 gives +4-8% d'^2 for b5 (noise inflation through the whitener 1.19 -> 1.03).

## Step 4: conclusion

Ceiling with PERFECT per-glyph templates, b5 features, Gaussian matching with full covariance and one-to-one assignment (SIMULATED,
calibrated on real near-neighbour distances; uncertainty about +-5 points on Task 2, +-2 on Task 3):

| | mice1 | mice2 |
|---|---|---|
| Task 3, one trial: top1 (one-to-one) | 17% (16-20%) | 6.4% (6-7%) |
| Task 3 approx OCF | 31-34 (now ~24.5) | 22-24 (now ~19.7) |
| Task 2, 4-trial mean: top1 / one-to-one | 72% / 79-83% | 39% / 41-45% |
| Task 2 approx OCF (20 + 80*acc) | 83-87 (now ~60) | 53-57 (now ~35) |
| Task 2 with b10-type features (+20% d'^2; extrapolated, not simulated) | ~85-88% | ~48-52% |

* Task 3 is information-limited: at most ~+9 and ~+4 OCF points over today even with perfect templates.
* Task 2 is template-limited, as FINDINGS says: 0.52 -> ~0.80 (mice1) and 0.21 -> ~0.43 (mice2) is the available headroom.
  Units are stable across sessions (stability 0.86 mice1, 1.03 mice2), so the gap is template error, not drift; mice2 is simply
  noisier (78 units, hard-pair d'^2 3.3 against 6-8 for mice1).
* Is 80% on Task 2 reachable in principle? For mice1 roughly yes (ceiling 79-83%, up to ~88% with 21-ms bins). For mice2 no: ~41-45%
  (~50% with 21-ms bins); reaching 80% there would need about 2.5x the measured discriminability of neighbouring glyphs. Average over
  the two mice: ~60-64% (b5), ~67-70% (b10-type), against the ~78% a score of 69 seems to require.
* Leaderboard arithmetic at the perfect-template ceiling: 197 (Task 1) + 84 + 55 (Task 2) + 33 + 23.5 (Task 3) = 392.5 -> 65.4;
  with the +20% feature gain about 408 -> 68. The leader (68.8 = 413 cell points) is therefore at or above what noise-free templates
  would give this decoding family. Either the top teams extract more identity information per trial than 42-ms (or 21-ms) binned
  counts with a linear-Gaussian read-out give (the only measurable lead here is finer time bins, ~+20%), or they use information
  outside spike-to-template matching. Better templates alone cannot take this method from 58 to 69.

Caveats: (1) ceilings are simulated; the calibration rests on encoder-neighbour pairs, true nearest neighbours can only be closer
(ceiling slightly optimistic) while the under-predicted empirical-template accuracy points the other way; (2) "ceiling" is for linear
Gaussian matching on these features, not a bound on all information in the spike trains; (3) whitener estimated from half the glyphs
(a=0.3 instead of 0.02 adds ~3 points for mice1, 0 for mice2); (4) step 3 covers 3 sessions and linear read-outs only.
