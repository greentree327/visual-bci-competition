# VERIFIER REPORT, stream enc2 (round 2), /home/user/work/exp_enc2

Scripts and logs: `/home/user/work/exp_enc2/verify/` (v1_static.py, v2_cf.py, v3_gabor.py, v4_blind.py, v5_s5gab.py, v5b_post.py, v6_sens.py; gab_*.log, s5gab_*.log, v4_blind.log, v4_s5.log, v6.log). One thread, no deliverable modified, nothing left running. The public release was not read by me at all (0 yardstick looks).

## Verdicts

### 1. Per-session glyph shifts are real and large — CONFIRMED (independent encoder family, split-half over chars)
Own Gabor-energy kernel ridge (no CNN, no exp_enc2 code). Fit on session r with one half of the chars, predict session s on the other half with the glyph rolled over a +-6 px grid, take the peak of the pooled correlation, solve the 4x4 pairwise table for positions. (dx right, dy down), relative to the mean of s1-4.

| block | ENC2 learned | Gabor, fit A / test B | Gabor, fit B / test A | Gabor, two halves of the test chars (A/B run) |
|---|---|---|---|---|
| mice1 s1 | (-3.18,+0.25) | (-3.35,+0.54) | (-3.40,+0.64) | (-3.30,+0.59) / (-3.41,+0.52) |
| mice1 s2 | (-1.06,+1.70) | (-1.16,+1.85) | (-1.17,+1.88) | (-1.25,+1.77) / (-1.05,+1.91) |
| mice1 s3 | (+2.81,-2.19) | (+2.95,-2.31) | (+2.98,-2.39) | (+2.99,-2.29) / (+2.89,-2.33) |
| mice1 s4 | (+1.43,+0.24) | (+1.56,-0.08) | (+1.59,-0.13) | (+1.57,-0.06) / (+1.57,-0.09) |
| mice2 s1 | (+0.72,-2.19) | (+0.32,-2.30) | (+0.31,-2.22) | (+0.33,-2.31) / (+0.29,-2.26) |
| mice2 s2 | (-1.00,+2.46) | (-0.58,+2.47) | (-0.58,+2.45) | (-0.67,+2.42) / (-0.50,+2.49) |
| mice2 s3 | (+0.27,-0.46) | (+0.12,-0.49) | (+0.16,-0.54) | (+0.18,-0.45) / (+0.07,-0.53) |
| mice2 s4 | ( 0.00,+0.20) | (+0.14,+0.32) | (+0.10,+0.31) | (+0.15,+0.34) / (+0.13,+0.31) |

- Agreement with the learned transforms: within 0.35 px (mice1), within 0.45 px (mice2, all of it in dx). Split-half spread is about 0.1 px. Same-session control peaks at (0,0) within 0.3 px. Pairwise table is self-consistent to 0.6 px.
- A first attempt with a badly regularised, aliased Gabor model gave shifts 5-10x too small; that was my model (held-out FEV negative), not the data. The numbers above use the model with held-out FEV about .6.
- **T1 blocks vs train block of the same session** (candidates with exp_t1 labels, so not label-independent): Gabor gives mice1 (+3.67,-1.66) (+0.24,-1.25) (-0.58,-1.61) (+1.15,-1.84), ENC2 says (+2.15,-1.20) (+0.32,-1.26) (-0.50,-1.50) (+1.02,-2.15). CONFIRMED for mice1 except s1 dx (1.5 px apart, the s1 scale difference may confound). mice2: Gabor (+2.04,-0.97) (+1.40,-1.09) (+1.26,-2.07) (+2.00,-0.06) vs ENC2 (+0.36,-2.44) (+0.33,-1.71) (+0.42,-2.58) (+1.36,-0.94): same direction (up and right), magnitudes differ by 1-1.7 px, correlation gain is tiny (.484 -> .491). "Above and to the right" is confirmed; the mice2 T1 numbers are only good to about 1.5 px.
- UNVERIFIED: mice1 s1 being 15% smaller; no drift within a session.

### 2. Session-5 position is label-free and stable — CONFIRMED for precision, with a systematic error of up to about 1 px
- Own marginal-likelihood code on `s5_{fs}_shift`, parabola sub-pixel, 200 row bootstraps:

| | mice1 (dy,dx) | bootstrap sd | mice2 (dy,dx) | bootstrap sd |
|---|---|---|---|---|
| b5, full cov, shared readout | (+1.59,+0.07) | (.05,.09) | (+1.74,-0.50) | (.14,.09) |
| b5, readouts of s1..s4 | dy 1.57-1.66, dx -0.03..+0.24 | | dy 1.14-2.24, dx -1.08..-0.28 | |
| w4, full cov, shared | (+1.58,+0.05) | (.06,.09) | (+1.67,-0.48) | (.14,.09) |
| b5, diagonal noise | (+1.60,+0.18) | | (+0.01,-0.06), fails as reported | |

  Matches `delta_fit` (dx,dy) = (+0.25,+1.50) and (-0.50,+1.75). Never at the grid edge.
- Independent encoder (Gabor KRR, 2-fold cross-fitted, per-session readouts, 3 disjoint sets of 700 rows): raw peaks are shrunk toward 0 by about 0.3x, so I regressed them on the known session positions. Session 5 mice1: (dx,dy) = (-0.21,+1.45), (-0.47,+1.42), (+0.68,+1.58). mice2 dy: +1.76, +0.87, +1.48 (dx not identifiable, the train sessions span only 0.9 px in dx). Same estimator on train s4 from readouts 1-3 only is off by about 1 px, so this supports "about 1.5 px below the mean" and nothing finer.
- **Caveat the report understates:** on the truly blind session (mice1 s4, model nos4) the label-free pick is (dy,dx) = (-0.6..-0.8, >= +3, at the edge of the +-3 grid) while the labelled optimum in the same gauge is (+0.06,+2.44). That is 0.8-0.9 px off, not "within 0.7". The label-free fits on the 8 train blocks also overshoot outward (mice1 s3 0.76 px, mice2 s1 1.3 px), and those 8 are not blind (the models saw those sessions). Cost on the blind proxy: top-1 .320 at the label-free pick vs .332 at the best grid point.
- The stream's "both halves identical" check starts the search at the full-data optimum with 0.25 px steps, so it is weaker than it sounds; my bootstrap replaces it.

### 3. Cross-fitted predictions are really cross-fitted over chars — CONFIRMED
- `pred_*.npz` `{b5,w4}_cnn2_cf` rebuild from `raw/p1_f{0..4}_s{0,1}.npz` with max diff 0.0; raw `te` equals `FOLDS==f`; `folds` equals exp_enc FOLDS; raw fold predictions rebuild from the checkpoints with max diff 0.0 (p1_f0_s0, p1_f3_s1).
- Code: training items are `FOLDS != fold` plus the 340 T1 candidates. No train glyph is duplicated (min cross-fold Hamming distance 55 px of about 800 ink px); no candidate equals a train glyph (min 77 px).
- Behavioural check, FEV by char fold (mean of 4 sessions):

| model | mouse | f0 | f1 | f2 | f3 | f4 |
|---|---|---|---|---|---|---|
| p1_f0_s0 (holds out f0) | mice1 | **.745** | .824 | .820 | .743 | .845 |
| p1_f3_s1 (holds out f3) | mice1 | .794 | .823 | .819 | **.692** | .842 |
| p1_f-1_s0 (all chars) | mice1 | .815 | .846 | .840 | .762 | .861 |
| p1_f0_s0 | mice2 | **.805** | .819 | .806 | .804 | .843 |
| p1_f3_s1 | mice2 | .878 | .824 | .815 | **.744** | .849 |
| p1_f-1_s0 | mice2 | .895 | .842 | .832 | .825 | .866 |

  The held-out fold drops by .07-.09, the others do not.
- Remaining non-char leaks, all minor and disclosed: z-score statistics use all trials; T1 rows use exp_t1 labels (other chars).

### 4. Headline encoder table — CONFIRMED (independent FEV estimator, fresh 340-char subsets, shuffled candidate order)

| encoder (b5) | mice1 FEV mine / theirs | mice1 id4 fresh | mice2 FEV mine / theirs | mice2 id4 fresh | wrong-truth control |
|---|---|---|---|---|---|
| exp_enc cnn | .668 / .665 | .539 | .750 / .750 | .361 | .001 |
| exp_enc stack | .703 / .701 | .593 | .787 / .789 | .381 | .001 |
| cnn2 | .766 / .765 | .677 (report .690) | .785 / .787 | .422 | .001 |
| stack2 | .780 / .780 | .706 | .809 / .812 | .446 | .002 |

My FEV uses a split-trial (2 vs 2) unbiased estimator. Not re-run: ablation table, w4 rows, retraining with a fresh fold split.

### 5. The session-4-blind model is blind to session 4 — CONFIRMED
- Checkpoint `nos4_f-1_s0.pt`: cfg SKIP=3. Every session-4 parameter is exactly at initialisation: th[:,3]=0, th1[:,3]=0, dW[3]=0, b[3]=0, b1[3]=0, g[3]=0.9998 (weight decay only). The same parameters in p1 models are far from init. The loss masks session 4 for both train rows and T1 rows.
- Re-run with own decode, two fresh permutations, constant model-error variance (so the cross-fitted file, whose core saw session 4, is not used at all):

| target s4, 2748-way top-1 | raw means | A0 | A | B0 | B | wrong truth |
|---|---|---|---|---|---|---|
| mice1, mine | .047 | .237 | .276 | .273 | .320 | .000 |
| mice1, report | .047 | .235 | .280 | .273 | .323 | |
| mice2, mine | .017 | .095 | .096 | .122 | .118 | .001 |
| mice2, report | .017 | .095 | .097 | .121 | .119 | |

  Shift picked on row half 0 and scored on half 1: B .321 / .333 (mice1). So no selection effect.
- Residual impurity: exp_t1 labels for T1 rows came from encoders that saw session 4 (labels are 98-99% right anyway); z-scoring of the target on itself is label-free.

### 6. Real session-5 yardstick numbers (.433 / .340) — UNVERIFIED (not re-run, to save yardstick looks)
`t2check.py` uses the release only to score (`refidx`), never as a target, and `logs/t2check_real.log` matches the report. Rule slip: it reads the kaggle_ds csv in a normal interpreter, not `-I`.

## Bugs and caveats (none blocking)
1. `s4blind_*.npz` grid is +-3 px but mice1 s4 sits at dx about +2.4 to +3 in that gauge: the optimum is at the grid edge. Downstream T2 validation on this file slightly under-rates shift-aware methods. A +-5 grid would fix it.
2. Label-free position has a systematic error up to about 1 px (see 2). For T2, treat the session-5 position as (dy +1.5 +-0.5, dx 0 +-0.5 for mice1, -0.5 +-0.5 for mice2) and prefer methods robust to it (self-trained position refinement, or marginalising over neighbouring shifts).
3. mice2 session-5 fit is weak: marginal-likelihood gain .05 nats/row, per-readout dy spread 1.1-2.2.
4. `s4blind` readout index 3 is untrained (disclosed); `cand`/`candT1` are in-sample for T1 (disclosed).
5. In-sample "FEV" of the all-char model (.83 mice1, .85 mice2) is measured against the trials it was trained on and is only .06-.07 above cross-fitted. At 30 epochs the in-sample lever is modest; longer training would be needed to memorise, and its honest value needs a held-out repeat or session.

## Safe to use
- `pred_{mice1,mice2}.npz` (`*_cnn2_cf`, `*_stack2_cf`): safe as cross-fitted priors for T3/T2.
- `s5_{mouse}.npz` (`s5_*_fit`, `s5_*_shift`, `delta_fit`): safe; finite, shapes [7,7,5,2748,D] and [5,2748,D].
- `s4blind_{mouse}.npz`: safe as an honest held-out-session proxy (use readouts 0-2 and 4).
- `s5in_*.npz`, `*_cand*`: in-sample by construction; not for validation.
- This stream produces no submission cells itself.

## Honest expected OCF per cell (what ENC2 changes)
| cell | expectation | basis |
|---|---|---|
| T1 mice1 / mice2 | 99 / 98, unchanged | ENC2 did not re-decode T1 |
| T2 mice1 | about 45 from ENC2 templates alone (plain argmax, top-1 .32 on blind s4); 55-60 claimed by t2b with self-training, not verified here | blind proxy on s4, not session 5 |
| T2 mice2 | about 28-30 from ENC2 templates alone (top-1 .12); 33-35 claimed by t2b, not verified here | same |
| T3 mice1 / mice2 | about 23 / 19.5, unchanged | t3b verifier, one-seed ENC2 prior |

OCF from top-1 assumes 100 for a hit and about 20 for a miss.

## Staleness note for other streams
`exp_t3b/t3_*.npz` are dated 15:12, before the two-seed `pred_*.npz` (15:55); they were built from the one-seed file. Rerun `python final.py /home/user/work/exp_enc2/` in exp_t3b to pick up the second seed (about +.017 FEV). `exp_t2b/t2_*.npz` (16:01) were written two minutes before the final `s5_*.npz` (16:03); check which `s5` file they read.

Memory: no stored notes existed or were used.
