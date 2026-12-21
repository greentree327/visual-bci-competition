# STREAM T3B results (Task 3, single held-out trial, 2748-way) — /home/user/work/exp_t3b

## Headline
The posterior sharpener is a **per-dimension calibrated re-stack of the encoder prior** (slope/weights per unit-bin, cross-fitted over
characters) with a **family of KRR ridge penalties** as extra regressors, plus a 6-view temporal ensemble. Honest 2748-way hold-out-repeat
proxy WITHOUT any CNN (every fitted quantity excludes the held-out repeat): top-1 3.3% (baseline) -> 3.8% (round 1) -> 4.9% (this stream),
official OCF see table below. With the exp_enc CNN added (within-fold proxy) top-1 12.0% -> 13.2%, NLL 4.574 -> 4.473.

## Diagnosis (e1_ceiling.py, e1b.py, e3_spec.py)
- Model-based ceiling: with PERFECT templates single-trial top-1 would be ~17% (mice1 s4) / ~7% (mice2 s4) (real residual noise), vs ~5% / ~2.5%
  now. Template error is the whole game: trial noise per dim (z units) = 1, residual signal after the encoder ~0.0075 per dim, so 16 training
  trials move the template by <10%; the template IS the encoder prior. Top-1 vs template-error fraction (mice1 s4): 1.0 -> 6.1%, 0.75 -> 7.1%,
  0.5 -> 8.7%, 0.25 -> 11.2%, 0 -> 17.5%.
- Even with perfect templates the mean true-class Sinkhorn posterior is only ~0.07 (mice1): no T3 posterior can exceed 0.1, so gray output
  was not re-examined.
- Residual (truth - stack prior) is NOT low-rank across units (top-20 directions hold 32-53% and they are the high-noise population modes),
  so multivariate EB cannot help (confirms round 1).

## What worked (within-fold 550-way proxy, exp_enc priors, mean of mice1 s1/s4, mice2 s1/s4; reps 1&3 unless noted; top-1 / NLL)
| variant (b5 unless noted) | top-1 | NLL |
|---|---|---|
| exp_t3 round-1 model, native stack prior, b5 | 11.04 | 4.600 |
| exp_t3 round-1 final (w4+b5 mean LL) | 11.79 | 4.561 |
| per-unit ridge re-stack of 38 heads (cnn+krr), lam 30 | 11.57 | 4.562 |
| per-DIM re-stack of [cnn, krr] (2 regressors) | 11.47 | 4.571 |
| per-DIM re-stack of [cnn, krr, krr0] (3 regressors) | 11.91 | 4.527 |
| idea-1 per-direction discriminative calibration (u,v per eigen-direction, CE on inner held-out repeats) | 11.29 | 4.560 |
| + 4 extra temporal views with mapped priors (w4+b5+c6+c3+s5+e4, native stack) | 12.14 | 4.510 |
| FINAL recipe: 6 views x per-dim re-stack [cnn, own KRR x 4 penalties] (rep 3 only; baseline on rep 3 = 11.97 / 4.574) | 13.15 | 4.473 |
Median per-dim weights (mice1 s1, b5): cnn .375, KRR lam 1500 .10, 5000 .11, 15000 .055, 50000 -.055 (sum .68 < 1): the FEV-tuned KRR
is over-regularised and all priors are over-dispersed for low-SNR dims; a single-penalty KRR after per-dim slope calibration is already as
good as the uncalibrated CNN+KRR stack (12.05 / 4.507 vs 12.70 / 4.504, mice1 s1 rep 3).

## What failed / is negligible
- Idea 1 exactly as specified (per-direction slope b and precision in a whitened eigenbasis, calibrated on held-out repeats): +0.25 pt top-1,
  -0.04 NLL (mostly a temperature); naive version (basis from the same trials) overfits and is WORSE (-0.5 pt). Model-error variance H is
  irrelevant at n=1 (Vp ~0.01 per dim vs noise >= 0.5). Not in the final recipe.
- Idea 2 gain/state: the slope of a trial on its true template does depend on the population state (quintiles of population count:
  0.72-0.82 lowest ... 1.00-1.06 highest; mice2 s4 0.54 ... 1.14), but a per-trial gain on the templates changes top-1 by +-0.2 pt.
- Idea 2 drift: trial order in the cache carries NO time information (population-rate autocorrelation by file order or by id < 0.02);
  repeat-index means are at the null level; the test repeat is not shifted (e2_repeat.py). Nothing to extrapolate.
- Poisson count likelihood (rates mapped from templates): top-1 5.9% vs 11.0% Gaussian; diagonal Gaussian 7.8% -> the noise correlations
  matter a lot, count statistics do not.
- RBF kernel for the KRR encoder: FEV <= linear kernel (0.59/0.71 vs 0.62/0.72).
- Cross-unit PC features of the encoder predictions as extra regressors: much worse (estimation noise; 150 PCs -> top-1 4.5%).
- More than 4 KRR penalties, or decoupled stage penalties: no gain (K6/K9 <= K4).

## Engineering pitfall found
`import run_pipeline` calls torch.set_num_threads(os.cpu_count()); on this shared box that makes a 2200x2200 matmul take 20 s instead
of 0.1 s. Always call torch.set_num_threads(1) AFTER importing run_pipeline (this is the "numpy/BLAS is slow here" effect).

## Honest 2748-way proxy, OFFICIAL scorer (p1_ocf.py, p1.log): hold out repeat 3 of the block's session, 400 random rows per block
Everything fitted (z-score aside: train-trial mean/sd per unit-bin include the held-out trial, 1 of 10992) excludes the held-out repeat:
templates, noise covariances, EB variances, the Gabor-KRR predictors (refitted without that repeat) and the re-stack weights. No exp_enc /
exp_enc2 prediction is used here, so this measures the METHOD with a weaker (KRR-only) encoder; the delivered LLs add the CNN.
- base  = baseline pipeline (run_pipeline.decode_task3) + Hungarian
- t3r1  = exp_t3 round-1 likelihood with its honest own prior (w4+b5, block EB) + mbr_hung
- t3b_k = this stream, KRR-only variant of the final recipe (6 views, per-dim re-stack of own KRR x4) + mbr_hung

| block | metric | base | t3r1 | t3b_k |
|---|---|---|---|---|
| mice1 s1 | top-1 / top-20 % | 3.28 / 23.1 | 4.00 / 25.2 | **6.00 / 31.8** |
| | row NLL (best T) / mean true Sinkhorn posterior | 6.436 / .0089 | 6.324 / .0115 | **5.910 / .0158** |
| | official OCF (400 rows) | 17.14 (hung) | 19.91 | **23.03** (+5.89+-1.21 vs base; +3.12+-1.19 vs t3r1) |
| mice1 s4 | top-1 / top-20 % | 4.88 / 28.2 | 5.46 / 31.3 | **7.28 / 36.7** |
| | NLL / posterior | 6.078 / .0129 | 6.029 / .0164 | **5.792 / .0200** |
| | official OCF | 20.76 | 22.04 | **23.77** (+3.02+-1.13 vs base; +1.74+-1.06 vs t3r1) |
| mice2 s1 | top-1 / top-20 % | 2.44 / 18.2 | 2.84 / 20.2 | **3.57 / 22.7** |
| | NLL / posterior | 6.538 / .0050 | 6.432 / .0059 | **6.269 / .0071** |
| | official OCF | 16.75 | 18.38 | 18.19 (+1.44+-0.78 vs base; -0.20+-0.73 vs t3r1) |
| mice2 s4 | top-1 / top-20 % | 2.29 / 17.4 | 2.95 / 19.6 | 2.77 / **22.2** |
| | NLL / posterior | 6.693 / .0046 | 6.586 / .0058 | **6.480** / .0057 |
| | official OCF | 17.40 | 18.56 | 18.98 (+1.58+-0.65 vs base; +0.41+-0.62 vs t3r1) |
| MEAN | official OCF | 18.01 | 19.72 | **20.99** (t3b_k + plain Hungarian: 20.68) |
Honest reading: mice1 clearly better (+2.4 OCF over round 1, about 2 se); mice2 OCF is NOT significantly better than round 1 (+0.1+-0.5)
although its likelihood metrics are (NLL -0.11/-0.16, top-20 +2.5 pt). mbr_hung vs Hungarian on the new LL: +0.3 (noise level).

## Within-fold 550-way proxy for the delivered recipe (CNN priors were trained on all repeats, so identification is evaluated inside a char
fold where no candidate's encoder saw the test trial; hold out repeat 3; own KRR refitted without it). top-1 % / NLL
| block | exp_t3 round-1 final (w4+b5, native exp_enc stack) | final recipe, exp_enc CNN, 6 views | w4+b5 only, exp_enc CNN | w4+b5 only, exp_enc2 CNN |
|---|---|---|---|---|
| mice1 s1 | 13.06 / 4.476 | 15.39 / 4.267 | 14.92 / 4.305 | 15.83 / 4.223 |
| mice1 s4 | 16.88 / 4.241 | 17.90 / 4.151 | 17.50 / 4.168 | 18.96 / 4.129 |
| mice2 s1 | 8.92 / 4.691 | 10.01 / 4.633 | 9.68 / 4.661 | 11.03 / 4.600 |
| mice2 s4 | 9.03 / 4.887 | 9.28 / 4.839 | 8.66 / 4.874 | 9.03 / 4.857 |
| mean | 11.97 / 4.574 | 13.15 / 4.473 | 12.69 / 4.502 | 13.71 / 4.452 |
(6 views with the exp_enc2 CNN was not run as a proxy; it is what final.py delivers.)

## Real-test deliverables (final.py, run with the exp_enc2 CNN: `python final.py /home/user/work/exp_enc2/`, ~12 min)
- t3_{mice1,mice2}_{1..4}.npz: LL float32 [2748 samples in cache order x 2748 train chars], ids, assign (= Hungarian on expected utility of
  the Sinkhorn posterior, exp_t3/decide.py mode mbr_hung, T=1.5; a permutation), hung, argmax, maxp, T, views. All finite, ids match the cache
  (21984 unique), assign is a permutation in every block.
- enc1/t3_*.npz: same recipe with the round-1 exp_enc CNN (fallback).
- Yardstick only (2 checks, yard.py, python -I): rank of the public release's 2802 crisp T3 labels under our LL, top-1/5/20:
  exp_t3 round 1 .332/.699/.919 -> this recipe + exp_enc CNN .377/.743/.946 -> + exp_enc2 CNN (delivered) .402/.772/.956;
  assignment agreement .334 -> .373 -> .384. Mean max Sinkhorn posterior mice1 .055 -> .068, mice2 .019 -> .022.
- Not measured: 6 views + exp_enc2 CNN as a proxy (only w4+b5 was), and any end-to-end OCF with a CNN prior (would need a CNN retrained
  without the held-out repeat).

## Files
lib.py (EB templates, metrics), t3b.py (recipe: views, restack, view_prior, t3_ll2, optional calibration), own.py (multi-penalty Gabor-KRR in
the kernel eigenbasis, exact match to RP.enc_two_stage, 7 s per feature set), final.py, p1_ocf.py (honest OCF proxy), e14_full.py (per-view /
ensemble proxies), e15_enc2.py, e1..e13 (experiments above, logs e*.log), yard.py, proxyLL_{k,ck,r1}_{mouse}_{s0}_{rep}.npy (proxy LLs).

## Next steps
1. Rerun `python final.py <pred_dir>` whenever exp_enc2 publishes more CNN seeds (the re-stack needs only {w4,b5}_cnn2_cf or _cnn_cf, same folds).
2. Apply the same per-dim calibrated multi-penalty re-stack to the T2 templates (the over-dispersion it corrects is a property of the
   encoder predictions, not of T3).
3. Feed several CNN variants (seeds / regularisation strengths) as separate per-dim regressors, as done for the KRR penalties.
4. Honest end-to-end OCF with a CNN prior: retrain one CNN fold set without a held-out repeat.
