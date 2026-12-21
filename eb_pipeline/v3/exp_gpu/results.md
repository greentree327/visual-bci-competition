# exp_gpu results

## What ran on Kaggle (private script kernels, user heyyousum, 2x Tesla T4, torch 2.11; 4 worker processes, 2 per GPU)
| kernel | jobs | wall |
|---|---|---|
| siclink-enc-smoke (v1 failed in export assert after training; v2 ok) | 1 model, a48, fold 0, 2 epochs | 55 s |
| siclink-enc-val | a48 and b64 x folds 0,1 x 30/60/120 epochs (1 seed) | 1013 s |
| siclink-enc-val2 | a48 180 ep; b64 45/90 ep (folds 0,1) | 841 s |
| siclink-enc-cf | 5 folds x 4 seeds x (a48 120 ep, b64 60 ep) = 40 models | 4072 s |
| siclink-enc-all | all-char, 10 seeds x 2 cores = 20 models | 2825 s |
| siclink-enc-blind | session-4-blind 4 seeds x 2 cores + repeat-3-blind 4 seeds x 2 cores = 16 models | 1940 s |
Total about 3.0 h wall inside the scripts, about 3.2 h of GPU quota with start-up and the failed smoke v1 (budget was 6 h).
Per model on a T4 shared by 2 processes: a48 120 ep ~500-610 s, b64 60 ep ~265-315 s. 7x7 shift grids were built locally on CPU from
the downloaded models (lgrid.py; 20-model in-sample grid 62 min, 40-model cross-fitted grid 34 min, 8-model nos4 grid 28 min).

## Smoke checks
* Prep in the kernel == local cache: 32/32 checksums match (binarised images, 340 candidate bitmaps, 5-ms X of every train / T1 / T2 file,
  Z / T1Y / noise-covariance sums); exported Z slices max |diff| 0.0 for both mice and both feature sets (every kernel repeats the check).
* Same job (a48, fold 0, seed 0, 2 epochs) on Kaggle GPU vs local CPU: epoch losses 0.2204 / 0.2101 on both, train-char loss
  0.2600 / 0.2510 on both, held-out FEV b5 0.0298 (mice1) / 0.1829 (mice2) on both -> identical to 4 digits.
* 30-epoch schedule vs the exp_enc2 CPU run of the same job (p1, a48, fold 0, seed 0; exp_enc2/logs/p1_f0_s0.log):
  epoch-0 loss 0.2270 (exp_enc2 CPU) = 0.2270 (klib local CPU) = 0.2270 (Kaggle GPU, val_a48_f0_s0_e30); final loss 0.1941 vs 0.1941 (GPU);
  held-out FEV per session mice2 b5 [0.831 0.735 0.810 0.730] (exp_enc2) vs [0.831 0.735 0.810 0.730] (GPU), mice2 w4
  [0.813 0.740 0.832 0.702] vs [0.813 0.740 0.832 0.702]; mice1 b5 0.753 [0.693 0.756 0.755 0.809] on both -> the GPU kernel reproduces the CPU training curve
  and held-out predictions to 3 digits (same seed, same data order).
* Grid code path (local lgrid.py vs kernel export): centre and cell [dy=+2,dx=-1] agree to <= 0.002 (float16 rounding) for smoke and s5in; centre <= 0.001 for s4blind (the cross-fitted s5 grid was built at the fitted scale, so it has no kernel-side counterpart; same code).

## Epoch selection (held-out-char FEV, single model, folds 0 / 1; mice1 b5, mice1 w4, mice2 b5, mice2 w4)
| core | epochs | fold 0 | fold 1 |
|---|---|---|---|
| a48 | 30 | 0.753 0.761 0.776 0.772 | 0.753 0.760 0.785 0.770 |
| a48 | 60 | 0.812 0.817 0.832 0.824 | 0.821 0.828 0.836 0.820 |
| a48 | 120 | 0.826 0.832 0.854 0.845 | 0.837 0.842 0.853 0.835 |   <- chosen
| a48 | 180 | 0.821 0.826 0.828 0.818 | 0.832 0.837 0.845 0.827 |
| b64 | 30 | 0.756 0.763 0.795 0.787 | 0.758 0.768 0.805 0.788 |
| b64 | 45 | 0.807 0.813 0.826 0.817 | 0.814 0.821 0.841 0.824 |
| b64 | 60 | 0.824 0.830 0.837 0.829 | 0.835 0.842 0.853 0.835 |   <- chosen
| b64 | 90 | 0.822 0.827 0.821 0.811 | 0.833 0.839 0.835 0.817 |
| b64 | 120 | 0.803 0.808 0.771 0.758 | 0.816 0.821 0.788 0.766 |
Longer training overfits (b64 clearly beyond 60, a48 beyond 120). Doubling epochs from 30 gives +0.06-0.07 FEV per single model.

## Main result: 5-fold held-out-char proxy (exp_enc folds; exp_enc2/assemble.py code), GPU cross-fitted vs exp_enc2
| mouse fs | encoder | FEV | id4 (4-trial per-session 340-way Hungarian) | pooled-16 Hungarian | pooled-16 top-1 | id4 s1..s4 | FEV s1..s4 |
|---|---|---|---|---|---|---|---|
| mice1 b5 | exp_enc krr0 | 0.577 | 0.511 | 0.979 | 0.870 | 0.519 0.591 0.418 0.517 | 0.579 0.566 0.549 0.614 |
| mice1 b5 | exp_enc2 cnn2 (2 seeds x 30 ep, CPU) | 0.765 | 0.690 | 0.999 | 0.965 | 0.678 0.774 0.604 0.705 | 0.712 0.753 0.776 0.820 |
| mice1 b5 | exp_enc2 stack2 | 0.780 | 0.710 | 1.000 | 0.971 | 0.705 0.778 0.625 0.734 | 0.738 0.761 0.785 0.834 |
| mice1 b5 | GPU cnn2 a48 (4 models/fold) | 0.871 | 0.805 | 0.999 | 0.986 | 0.813 0.865 0.740 0.804 | 0.855 0.853 0.866 0.910 |
| mice1 b5 | GPU cnn2 b64 (4 models/fold) | 0.861 | 0.794 | 1.000 | 0.984 | 0.805 0.852 0.723 0.795 | 0.835 0.846 0.858 0.904 |
| mice1 b5 | GPU cnn2 all (8 models/fold) | 0.875 | 0.809 | 1.000 | 0.988 | 0.821 0.861 0.741 0.812 | 0.855 0.857 0.872 0.916 |
| mice1 b5 | GPU all, 0.8 cnn + 0.2 krr | 0.866 | 0.804 | 1.000 | 0.988 | 0.822 0.858 0.736 0.799 | 0.850 0.844 0.862 0.909 |
| mice1 b5 | GPU all, 0.9 cnn + 0.1 krr | 0.873 | 0.809 | 1.000 | 0.988 | 0.824 0.865 0.747 0.802 | 0.855 0.853 0.870 0.915 |
| mice1 w4 | exp_enc krr0 | 0.615 | 0.510 | 0.981 | 0.883 | 0.512 0.582 0.422 0.524 | 0.612 0.591 0.596 0.659 |
| mice1 w4 | exp_enc2 cnn2 (2 seeds x 30 ep, CPU) | 0.774 | 0.679 | 0.998 | 0.968 | 0.668 0.767 0.595 0.688 | 0.716 0.753 0.792 0.834 |
| mice1 w4 | exp_enc2 stack2 | 0.789 | 0.696 | 0.999 | 0.968 | 0.681 0.778 0.608 0.716 | 0.742 0.762 0.803 0.849 |
| mice1 w4 | GPU cnn2 a48 (4 models/fold) | 0.877 | 0.782 | 0.999 | 0.984 | 0.792 0.844 0.709 0.783 | 0.855 0.848 0.882 0.923 |
| mice1 w4 | GPU cnn2 b64 (4 models/fold) | 0.867 | 0.778 | 1.000 | 0.986 | 0.776 0.854 0.710 0.771 | 0.837 0.842 0.875 0.916 |
| mice1 w4 | GPU cnn2 all (8 models/fold) | 0.881 | 0.797 | 1.000 | 0.988 | 0.796 0.871 0.728 0.791 | 0.856 0.852 0.888 0.928 |
| mice1 w4 | GPU all, 0.8 cnn + 0.2 krr | 0.874 | 0.789 | 1.000 | 0.984 | 0.779 0.861 0.723 0.792 | 0.852 0.841 0.880 0.923 |
| mice1 w4 | GPU all, 0.9 cnn + 0.1 krr | 0.880 | 0.793 | 1.000 | 0.985 | 0.782 0.865 0.729 0.795 | 0.856 0.849 0.886 0.928 |
| mice2 b5 | exp_enc krr0 | 0.647 | 0.289 | 0.804 | 0.676 | 0.301 0.262 0.328 0.265 | 0.682 0.620 0.683 0.604 |
| mice2 b5 | exp_enc2 cnn2 (2 seeds x 30 ep, CPU) | 0.787 | 0.421 | 0.954 | 0.826 | 0.450 0.377 0.483 0.372 | 0.834 0.751 0.831 0.733 |
| mice2 b5 | exp_enc2 stack2 | 0.812 | 0.436 | 0.971 | 0.844 | 0.455 0.396 0.495 0.399 | 0.847 0.782 0.853 0.767 |
| mice2 b5 | GPU cnn2 a48 (4 models/fold) | 0.880 | 0.514 | 0.988 | 0.911 | 0.534 0.484 0.575 0.462 | 0.906 0.867 0.918 0.829 |
| mice2 b5 | GPU cnn2 b64 (4 models/fold) | 0.874 | 0.503 | 0.990 | 0.909 | 0.522 0.476 0.567 0.445 | 0.905 0.860 0.911 0.821 |
| mice2 b5 | GPU cnn2 all (8 models/fold) | 0.886 | 0.521 | 0.992 | 0.922 | 0.547 0.498 0.581 0.458 | 0.913 0.873 0.922 0.834 |
| mice2 b5 | GPU all, 0.8 cnn + 0.2 krr | 0.887 | 0.515 | 0.991 | 0.911 | 0.545 0.492 0.566 0.456 | 0.909 0.874 0.921 0.843 |
| mice2 b5 | GPU all, 0.9 cnn + 0.1 krr | 0.888 | 0.522 | 0.993 | 0.917 | 0.548 0.497 0.576 0.465 | 0.913 0.876 0.924 0.841 |
| mice2 w4 | exp_enc krr0 | 0.672 | 0.285 | 0.792 | 0.676 | 0.298 0.252 0.313 0.275 | 0.710 0.636 0.713 0.630 |
| mice2 w4 | exp_enc2 cnn2 (2 seeds x 30 ep, CPU) | 0.790 | 0.406 | 0.933 | 0.816 | 0.431 0.375 0.449 0.369 | 0.842 0.741 0.838 0.738 |
| mice2 w4 | exp_enc2 stack2 | 0.815 | 0.419 | 0.945 | 0.842 | 0.444 0.385 0.463 0.385 | 0.855 0.771 0.860 0.773 |
| mice2 w4 | GPU cnn2 a48 (4 models/fold) | 0.881 | 0.480 | 0.978 | 0.893 | 0.506 0.458 0.531 0.424 | 0.912 0.855 0.923 0.833 |
| mice2 w4 | GPU cnn2 b64 (4 models/fold) | 0.875 | 0.475 | 0.978 | 0.896 | 0.512 0.447 0.537 0.406 | 0.912 0.848 0.917 0.824 |
| mice2 w4 | GPU cnn2 all (8 models/fold) | 0.886 | 0.484 | 0.983 | 0.899 | 0.509 0.458 0.549 0.421 | 0.919 0.861 0.928 0.837 |
| mice2 w4 | GPU all, 0.8 cnn + 0.2 krr | 0.888 | 0.481 | 0.979 | 0.896 | 0.511 0.457 0.531 0.427 | 0.916 0.861 0.927 0.847 |
| mice2 w4 | GPU all, 0.9 cnn + 0.1 krr | 0.889 | 0.486 | 0.981 | 0.901 | 0.503 0.461 0.544 0.438 | 0.919 0.863 0.929 0.844 |

Gain of GPU cnn2 "all" (8 models/held-out char) over exp_enc2 cnn2 (2 seeds x 30 ep):
  FEV  mice1 b5 0.765 -> 0.875, w4 0.774 -> 0.881;  mice2 b5 0.787 -> 0.886, w4 0.790 -> 0.886   (about +0.10-0.11)
  id4 (4-trial per-session 340-way Hungarian)  mice1 b5 0.690 -> 0.809, w4 0.679 -> 0.797;  mice2 b5 0.421 -> 0.521, w4 0.406 -> 0.484
  pooled-16 top-1  mice1 0.965 -> 0.988;  mice2 b5 0.826 -> 0.922, w4 0.816 -> 0.899
  vs exp_enc2 stack2 (its recommended blend): id4 +0.10 (mice1), +0.07-0.09 (mice2).
Most of the gain is epochs (single-model FEV 0.75 -> 0.83), the rest ensembling (0.83 -> 0.87 with 4 seeds, -> 0.875-0.886 with both cores).
a48x120 is slightly better than b64x60; the 2-core mean is best. Blending exp_enc KRR no longer helps (0.9/0.1: +-0.004; 0.8/0.2 worse on mice1).

## Label-free session-5 transform fit (dx, dy, logscale rel. to mean session transform; ML gain nats/row; halves = split-half refits)
| ensemble | mice1 | mice2 |
|---|---|---|
| exp_enc2 (2 seeds) | (+0.25,+1.50,+0.02) | (-0.50,+1.75,+0.02) |
| GPU cross-fitted all (40) | (+0.50,+1.50,0.00) gain 0.565; halves identical | (-1.50,+2.00,+0.02) gain 0.232; halves dx -1.25 / -1.75 |
| GPU cross-fitted a48 / b64 | (+0.25,+1.75,+0.02) / (+0.50,+1.50,0.00) | (-1.50,+2.00,+0.04) / (-1.50,+2.00,+0.02) |
| GPU in-sample all (20) | (+0.25,+1.625,+0.02) gain 0.559 | (-1.25,+1.75,+0.06) gain 0.249 |
| GPU in-sample a48 / b64 | (+0.25,+1.50,+0.02) / (+0.125,+1.625,+0.02) | (-1.25,+2.00,+0.04) / (-0.75,+1.875,+0.04) |
mice1 is stable (dy about +1.5, dx +0.25..+0.5). mice2 dy about +1.75..+2.0 is stable but dx moved from -0.5 (exp_enc2) to -0.75..-1.5:
treat mice2 dx as uncertain by about 1 px and scan the grid rather than trusting `_fit` alone.

## Honest validation of the blind ensembles
Repeat-3-blind (hv.py; target = repeat 3 of every char, never trained on; FEV noise-corrected for a single trial; top-1 = single-trial
2748-way, whitened with the repeat-0..2 noise covariance shrunk 0.5 to its diagonal, template = encoder only):
| mouse fs | templates | held-out-repeat-3 FEV | FEV s1..s4 | single-trial 2748-way top-1 | top-1 s1..s4 |
|---|---|---|---|---|---|
| mice1 b5 | exp_gpu rep3blind (8 models: 4 a48x120ep + 4 b64x60ep) | 0.734 | 0.949 0.986 0.279 0.721 | 0.0975 | 0.083 0.131 0.079 0.098 |
| mice1 b5 | exp_gpu a48 only (4) | 0.727 | 0.946 0.977 0.272 0.712 | 0.0932 | 0.077 0.123 0.082 0.091 |
| mice1 b5 | exp_gpu b64 only (4) | 0.724 | 0.933 0.981 0.268 0.712 | 0.0943 | 0.076 0.130 0.077 0.095 |
| mice1 b5 | exp_enc3 rep3blind (2 models, 45 ep CPU) | 0.684 | 0.889 0.934 0.236 0.679 | 0.0820 | 0.067 0.111 0.066 0.083 |
| mice1 b5 | (contaminated reference) exp_gpu in_ all-repeat models | 0.864 | 1.083 1.102 0.421 0.851 | 0.1531 | 0.142 0.187 0.134 0.150 |
| mice1 w4 | exp_gpu rep3blind (8 models: 4 a48x120ep + 4 b64x60ep) | 0.796 | 0.912 0.986 0.515 0.769 | 0.0887 | 0.072 0.119 0.069 0.094 |
| mice1 w4 | exp_gpu a48 only (4) | 0.789 | 0.909 0.977 0.507 0.761 | 0.0876 | 0.075 0.116 0.068 0.091 |
| mice1 w4 | exp_gpu b64 only (4) | 0.785 | 0.896 0.981 0.504 0.760 | 0.0857 | 0.068 0.112 0.069 0.094 |
| mice1 w4 | exp_enc3 rep3blind (2 models, 45 ep CPU) | 0.747 | 0.853 0.937 0.472 0.726 | 0.0765 | 0.059 0.106 0.058 0.083 |
| mice1 w4 | (contaminated reference) exp_gpu in_ all-repeat models | 0.926 | 1.046 1.101 0.659 0.899 | 0.1427 | 0.123 0.177 0.119 0.152 |
| mice2 b5 | exp_gpu rep3blind (8 models: 4 a48x120ep + 4 b64x60ep) | 0.817 | 0.909 0.947 0.887 0.524 | 0.0417 | 0.041 0.041 0.045 0.040 |
| mice2 b5 | exp_gpu a48 only (4) | 0.810 | 0.903 0.934 0.884 0.521 | 0.0400 | 0.043 0.040 0.040 0.037 |
| mice2 b5 | exp_gpu b64 only (4) | 0.807 | 0.900 0.940 0.875 0.511 | 0.0417 | 0.040 0.041 0.045 0.040 |
| mice2 b5 | exp_enc3 rep3blind (2 models, 45 ep CPU) | 0.767 | 0.873 0.886 0.846 0.464 | 0.0355 | 0.037 0.034 0.036 0.035 |
| mice2 b5 | (contaminated reference) exp_gpu in_ all-repeat models | 0.969 | 1.049 1.120 1.032 0.675 | 0.0782 | 0.080 0.081 0.079 0.074 |
| mice2 w4 | exp_gpu rep3blind (8 models: 4 a48x120ep + 4 b64x60ep) | 0.846 | 0.858 0.984 0.869 0.675 | 0.0376 | 0.037 0.038 0.040 0.035 |
| mice2 w4 | exp_gpu a48 only (4) | 0.840 | 0.851 0.971 0.865 0.672 | 0.0352 | 0.040 0.032 0.036 0.033 |
| mice2 w4 | exp_gpu b64 only (4) | 0.837 | 0.849 0.978 0.857 0.662 | 0.0366 | 0.034 0.038 0.040 0.034 |
| mice2 w4 | exp_enc3 rep3blind (2 models, 45 ep CPU) | 0.797 | 0.822 0.926 0.828 0.614 | 0.0328 | 0.035 0.033 0.032 0.030 |
| mice2 w4 | (contaminated reference) exp_gpu in_ all-repeat models | 1.002 | 1.001 1.157 1.019 0.831 | 0.0729 | 0.071 0.071 0.082 0.068 |

The in-sample all-repeat rows are contaminated (trained on repeat 3) and only show the size of the memorisation effect.
Per-session held-out-repeat FEV is very uneven (mice1 session 3 b5 0.28, mice2 session 4 0.52) for every ensemble, exp_enc3 included:
repeat 3 itself differs from repeats 0-2 in those sessions (within-session drift), not a model failure.

Session-4-blind (hv4.py; shared readout = mean of sessions 1-3 predicting train session 4 over the 7x7 grid):
| mouse fs | grid | session-4 FEV at mean transform | best cell (dy,dx) | FEV at best cell | 2748-way top-1 (4-trial mean) at centre | at best cell |
|---|---|---|---|---|---|---|
| mice1 b5 | exp_gpu s4blind (8 models) | 0.789 | (+0,+3) | 0.892 | 0.226 | 0.310 |
| mice1 b5 | exp_enc2 s4blind (1 model, 30 ep) | 0.715 | (+0,+2) | 0.772 | 0.180 | 0.220 |
| mice1 b5 | exp_enc3 s4blind (1 models) | 0.731 | (+0,+3) | 0.809 | 0.192 | 0.248 |
| mice1 w4 | exp_gpu s4blind (8 models) | 0.802 | (+0,+3) | 0.903 | 0.227 | 0.303 |
| mice1 w4 | exp_enc2 s4blind (1 model, 30 ep) | 0.728 | (+0,+2) | 0.784 | 0.180 | 0.216 |
| mice1 w4 | exp_enc3 s4blind (1 models) | 0.745 | (+0,+3) | 0.821 | 0.195 | 0.245 |
| mice2 b5 | exp_gpu s4blind (8 models) | 0.709 | (+1,-1) | 0.725 | 0.087 | 0.090 |
| mice2 b5 | exp_enc2 s4blind (1 model, 30 ep) | 0.608 | (+0,+0) | 0.608 | 0.050 | 0.050 |
| mice2 b5 | exp_enc3 s4blind (1 models) | 0.636 | (+0,+0) | 0.636 | 0.060 | 0.060 |
| mice2 w4 | exp_gpu s4blind (8 models) | 0.712 | (+1,-1) | 0.727 | 0.080 | 0.076 |
| mice2 w4 | exp_enc2 s4blind (1 model, 30 ep) | 0.616 | (+0,+0) | 0.616 | 0.049 | 0.049 |
| mice2 w4 | exp_enc3 s4blind (1 models) | 0.641 | (+0,+0) | 0.641 | 0.057 | 0.057 |

mice1: the best cell is at the grid border (dx = +3), so the session-4 offset from the session-1..3 mean may exceed the +-3 grid (same
for exp_enc3; exp_enc2's fitted-scale grid peaked at +2).

## Problems / caveats
* The shared disk ran full (<0.3 GB free) while the in-sample grid was being written. To let the session-4-blind grid finish I removed
  re-creatable files of this stream only: the kernel group exports dl/siclink-enc-{cf,all}/*_all_*.npz (content is in pred_/in_/s5_/s5in_;
  `python fetch.py NAME` re-downloads), prep/t2_*.npy, the duplicate prep/Z_* and C_* (now symlinks to exp_enc/zc), and temporarily
  in_seeds_*.npz (regenerated afterwards with seeds.py once space reappeared; present and checked). Disk is still tight (about 4 GB free).
* cand / candT1 are transductive for Task 1 (models trained on T1 rows with exp_t1 labels), exactly as in exp_enc2.
* In-sample FEV > 1 (noise-corrected) = the all-char models memorise part of the 4-trial noise; use rep3blind / cross-fitted files for honest scoring.
* s5 (cross-fitted) grid uses log-scale = delta_fit[2] (exp_enc2 convention); s5in and s4blind grids use log-scale 0 (exp_enc3 convention). `grid_scale` key says which.
* Not done: per-core (a48-only / b64-only) grids; grids beyond +-3 px; no s5slot keys (exp_enc3/slot.py product).
