# STREAM T3C report (dir `/home/user/work/exp_t3c`; no processes left running)

## Headline
New Task-3 outputs are delivered and valid, but the gain over exp_t3b is small: about +0.5 OCF on mice1 and +0.2 to +0.3 on mice2. Expected Task-3 OCF is **about 24.5 for mice1 (range 23-26) and about 19.7 for mice2 (range 18.5-21)**.

- **The in-sample lever is real but already exhausted by a strong cross-fitted ensemble.** Five all-char CNNs trained without repeat 3 beat the 2-seed cross-fitted CNN that exp_t3b used, and land level with the 40-model GPU cross-fitted ensemble. Combining the two adds nothing.
- **Delivered recipe:** prior = per-unit-bin re-stack of [GPU cross-fitted CNN ensemble (40 models), own Gabor-KRR x4], then hierarchical per-unit EB, six temporal views, Sinkhorn at T=1.5, `mbr_hung`.
- **Not used:** the 20 GPU in-sample models. They fit the 4-trial means beyond the explainable variance (FEV 1.03 / 1.06), and no repeat-blind copy exists to validate them.
- **Everything else tested was flat:** position-aware cross-session EB, more regressors, temperature, decision rule. No gray output is warranted (mean true-class posterior is 0.006-0.027 at T=1.5, against the 0.1 trigger).

## What was built
- **Repeat-3-blind in-sample CNNs** (cnn3.py, exp_enc2 recipe, all chars): `r3_f-1_s0`, `r3_f-1_s2` (30 epochs), `r3e60_f-1_s1` (60 epochs), plus a cross-fitted fold-0 twin `r3_f0_s0`. With exp_enc3's `rep3_a48_s0` and `rep3_b64_s0` they form the 5-model set "M5".
- **Blindness test** (chk.py): all five M5 models show the repeat-blind signature (noise covariance with repeat 3 negative, with repeats 0-2 positive); the all-repeat control shows none.
- **Recipe library** (c3.py, t3c.py): in-sample KRR, direct single-trial regression, full multi-session EB, pair-specific EB, hierarchical EB (`templates_h`).
- **Proxies:**
  - p2.py: honest 2748-way, repeat 3 held out in all four sessions, so 12 training trials.
  - wfg.py: within-fold, about 550-way, for cross-fitted CNNs that saw all repeats. Repeat 3 is held out in the block's session only.
  - d1.py + summ.py: decision rules scored with the official scorer on 400 rows.
- **final.py** and the eight real-test files.

## 1. In-sample vs cross-fitted priors

### Honest 2748-way proxy (six views; top-1 % / top-20 % / NLL)
Every CNN, KRR, re-stack and EB statistic is fitted without repeat 3 of any session. The z-score mean/sd include it (1 trial in 10992), as in exp_t3b.

| Block | KRR only, t3b EB | KRR only, EB-h | 1 in-sample CNN + KRR | M5 in-sample + KRR |
|---|---|---|---|---|
| mice1 s1 | 5.79 / 30.8 / 5.944 | 5.42 / 32.3 / 5.903 | 6.59 / 35.3 / 5.751 | **7.79 / 37.1 / 5.675** |
| mice1 s4 | 6.40 / 35.0 / 5.847 | 6.62 / 36.0 / 5.818 | 7.86 / 40.0 / 5.707 | **8.52 / 41.7 / 5.667** |
| mice2 s1 | 3.57 / 22.9 / 6.301 | 3.31 / 22.7 / 6.309 | 3.86 / 25.6 / 6.174 | **4.29 / 26.3 / 6.135** |
| mice2 s4 | 2.80 / 21.6 / 6.528 | 2.98 / 22.2 / 6.512 | 3.49 / 23.0 / 6.429 | **3.28 / 23.4 / 6.398** |

- **Ensemble size saturates:** 3 models give NLL 5.692 on mice1 s1 and 6.144 on mice2 s1; 5 models give 5.675 and 6.135.
- **EB adds little on top of a CNN prior** (mice1 s4): prior only 8.15 / 5.714, t3b EB 8.55 / 5.675, EB-h 8.52 / 5.667.
- **Sessions 2 and 3 were not run** in this proxy.

### Official OCF on the same proxy (400 rows per block, `mbr_hung` T=1.5)
"Estimate" is a lower-variance figure: 100 x accuracy over all 2748 rows + (1 - accuracy) x mean official score of the wrong rows among the 400.

| Block | KRR only: official 400 / estimate | M5 in-sample: official 400 / estimate | Paired difference (400 rows) |
|---|---|---|---|
| mice1 s1 | 22.00 / 21.34 | 22.92 / 23.23 | +0.92 ± 1.08 |
| mice1 s4 | 24.19 / 23.29 | 26.15 / 25.07 | +1.96 ± 1.08 |
| mice2 s1 | 18.87 / 19.01 | 20.01 / 19.56 | +1.14 ± 0.75 |
| mice2 s4 | 18.14 / 18.25 | 18.47 / 18.99 | +0.33 ± 0.59 |
| Pooled (1600 rows) | | | **+1.09 ± 0.45** |

### Within-fold proxy, about 550-way (w4+b5; top-1 % / NLL)
This is the only clean test for the GPU cross-fitted ensemble, which saw repeat 3 of other chars. M5 is clean here too, so it bridges the two proxies.

| Block | cnn2_cf + KRR (exp_t3b recipe) | M5 in-sample + KRR | GPU cf-40 + KRR (**delivered**) | GPU cf-40 + M5 + KRR |
|---|---|---|---|---|
| mice1 s1 | 16.41 / 4.196 | 17.83 / 4.093 | **18.34 / 4.054** | 18.19 / 4.068 |
| mice1 s4 | 19.43 / 4.113 | 20.74 / 4.067 | **21.14 / 4.044** | 20.67 / 4.062 |
| mice2 s1 | 11.21 / 4.595 | 11.21 / 4.535 | **11.43 / 4.528** | 10.92 / 4.538 |
| mice2 s4 | 8.84 / 4.845 | 9.75 / 4.807 | **10.41 / 4.777** | 9.83 / 4.808 |
| Mean | 13.97 / 4.437 | 14.88 / 4.376 | **15.33 / 4.351** | 14.90 / 4.369 |

- **Spot check:** my cnn2_cf column reproduces exp_t3b's reported 15.83 / 18.96 / 11.03 / 9.03 to within 0.6 points.
- **Adding in-sample models to the GPU ensemble makes NLL worse in all four blocks,** so the delivered prior has none.
- **Other GPU variants are the same within noise** (mean NLL): GPU alone without KRR 4.353, a48 and b64 as separate regressors 4.354, GPU + cnn2 4.354.
- **Six views vs w4+b5 with the GPU prior:** mice1 s4 20.23 / 4.051 against 21.14 / 4.044; mice2 s4 10.74 / 4.754 against 10.41 / 4.777. Six views are kept; they help mice2 and are neutral on mice1.

### How much the priors fit the 4-trial means (mem.py, b5, FEV of the trial means)
| Prior | mice1 | mice2 |
|---|---|---|
| exp_enc2 cnn2_cf (2 seeds, CPU) | .769 | .789 |
| GPU cf_all (40 models) | .876 | .886 |
| CPU in-sample (M5 / exp_enc3 `in_`) | .900 / .883 | .920 / .903 |
| GPU in-sample all_all (20 models, 120 / 60 epochs) | 1.027 | 1.062 |

The GPU in-sample models are closer to the trial means than the truth is, which means they have absorbed trial noise. An EB stage on top would count that noise twice, and a hold-out-repeat proxy with them would leak.

## 2. Position-aware cross-session evidence — no gain
- **Pair-specific sharing scalars** (e7.py, M5 prior, b5): the scalars are far from uniform (mice1 s1-s3 0.39, s2-s4 1.42; mice2 s1-s2 0.51), yet NLL moves by less than 0.003 in all four blocks.
- **Full pair-specific per-unit covariances** (e2): worse than the shared model, 4.4% against 5.4% top-1 on mice1 s4.
- **Other sessions' trial means as direct regressors** (e1): worse, 3.9% against 5.4%.
- **Reason:** once the prior is a position-aware CNN, EB as a whole is worth only 0.04 NLL, so there is little residual left to share.

## 3. More regressors — no gain
- **Each CNN as its own regressor** instead of the ensemble mean: NLL 5.685 against 5.666 (mice1 s4, w4+b5).
- **In-sample KRR added to cross-fitted KRR** (e1): 5.0% against 5.4% top-1.
- **All 9 CNN heads mapped to the view, added to the native head** (e5): 7.39% / 5.770 against 7.24% / 5.765, no change.
- **Slope shrink of the in-sample prior** (e6, gamma 0.85-0.95): no change.

## 4. Temperature and decision rule
Official scorer, paired differences over 4 blocks x 400 rows, M5 posteriors:

| Comparison | Difference |
|---|---|
| `mbr_hung` T=1.5 vs Hungarian on LL | +0.38 ± 0.37 |
| argmax T=1.5 vs `mbr_hung` T=1.5 | +0.45 ± 0.42 |
| `mbr_hung` T=1.0 vs T=1.5 | -0.11 ± 0.24 |
| `mbr_hung` T=2.0 vs T=1.5 | +0.03 ± 0.25 |

- **T=1.5 stays.** Row NLL is best at 1.5 on both mice1 blocks; mice2 is flat between 1.0 and 1.5.
- **Rule stays `mbr_hung`.** Argmax at T=1.5 is ahead on all four blocks by the low-variance estimate (+0.09 to +0.37) but the paired difference is about one standard error. Both are saved; `argmax` is an equally defensible choice.
- **Unconstrained MBR** collapses as T rises (343 distinct outputs and -5.3 OCF at T=3); do not use it above T=1.
- **Gray:** not triggered. Mean true-class posterior at T=1.5 is 0.021 / 0.027 (mice1) and 0.009 / 0.006 (mice2).

## Failed or inconclusive
- **wf2.py** (fold-0 comparison of in-sample vs cross-fitted with EB estimated on 550 chars): the cross-fitted arm got worse with EB on mice1 (14.1% to 11.2%), which I did not resolve. I rely on the wfg.py results instead.
- **Hierarchical EB** was tuned on the s4 blocks. On the untouched s1 blocks it gives NLL -0.04 on mice1 and +0.01 on mice2. It is kept, but it is a marginal item.
- **No honest 2748-way number exists for the delivered recipe itself,** because the GPU cross-fitted models saw repeat 3. Its estimate rests on the M5 bridge above.

## Deliverables
- **`/home/user/work/exp_t3c/t3_{mice1,mice2}_{1..4}.npz`**
  - `LL` float32 [2748 samples in cache order x 2748 train chars], `ids`.
  - `assign` = `mbr_hung` at T=1.5 (a permutation); also `hung`, `argmax`, `mbr_hung`, `maxp`, `T`, `views`, `rule`, `prior`.
  - Checked: all finite, ids equal the cache, `assign` is a permutation in all 8 files, `hung` reproduces from `LL` at 1.000.
  - Mean max posterior: mice1 .067 / .090 / .063 / .075 (exp_t3b .061 / .082 / .058 / .070); mice2 .027 / .021 / .026 / .018.
  - Agreement with exp_t3b assignments: 42-43% on mice1, 48-54% on mice2.
- **`final.py`** regenerates the eight files (`python final.py`, 1 thread, about 6 min on an idle core). Env `TSINK`, `RULE`.
- **`gcf_{mouse}.npz`**: compact copy of the GPU cross-fitted predictions (`w4_own`, `b5_own`, `folds`, `models`) taken from `exp_gpu/dl/siclink-enc-cf/cf_all_{mouse}.npz`, so final.py does not depend on that directory.
- **Code:** t3c.py (recipe), c3.py (library), p2.py, wfg.py, d1.py, summ.py, chk.py, mem.py, e1-e7, link.py; `final_insample_old.py` is the abandoned in-sample variant.
- **Models and raw predictions:** `models/r3*.pt`, `raw/r3*.npz`. Logs in `logs/`.
- **Yardstick** (one run, `python -I`, rank of the public release's 2802 crisp T3 labels under our LL):

| LL | top-1 | top-5 | top-20 | assignment agreement |
|---|---|---|---|---|
| exp_t3b (delivered round 2) | .402 | .772 | .956 | .384 |
| exp_t3c | .445 | .827 | .977 | .434 |

## Expected OCF
| Mouse | Estimate | Range | Basis |
|---|---|---|---|
| mice1 | 24.5 | 23-26 | M5 proxy 23.2 (s1) and 25.1 (s4) by the estimate, 22.9 and 26.2 on the 400 rows; the delivered prior is 0.4-0.5 pt top-1 better within-fold and uses 16 trials instead of 12 |
| mice2 | 19.7 | 18.5-21 | M5 proxy 19.6 (s1) and 19.0 (s4) by the estimate, 20.0 and 18.5 on the 400 rows; same small uplift |

- Against exp_t3b's own figures (about 23 and 19.5) this is roughly +0.5 and +0.2 to +0.3, or about +0.1 on the leaderboard.
- Sessions 2 and 3 are extrapolated. Real-test max posteriors suggest mice1 s2 is the easiest block and s3 the hardest, so the s1/s4 mean is a fair centre.

## Things to know
- **Row linkage check** (link.py): test rows are not linked across sessions or mice by index or id rank; posterior overlap equals the shuffled level.
- **Disk is at 90%** (7 GB free). I deleted my regenerable caches; `tmp/` still holds 1.2 GB (KRR cache for final.py and the eight proxy LLs behind the OCF tables).
- **Memory:** no stored notes existed or were used.

## Next steps
1. **Train repeat-3-blind copies of the GPU in-sample models** (same kernel, `REPX=3`). That is the only way to learn whether 120-epoch in-sample models beat the cross-fitted ensemble; single-model evidence here says in-sample is 1-2 points better at 550-way, but the 5-model CPU set only matched GPU cf-40.
2. **Task 3 is close to its ceiling under this approach.** Halving the encoder error (FEV .77 to .88) bought 1.4 points of 550-way top-1. Further Task-3 effort is worth about 0.1 leaderboard points; Task 2 is the better place for the GPU encoders.
3. If integration prefers accuracy over permutation consistency, switch to the saved `argmax` key; the expected difference is +0.2 to +0.4 OCF and not significant.
