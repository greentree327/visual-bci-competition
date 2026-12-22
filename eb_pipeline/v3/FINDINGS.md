# Findings so far (rounds 1–4) — status 2026-12-21

This file is the entry point for anyone (human or agent) picking the work up.
Code for each experiment stream is in the sibling `exp_*` directories (scripts, READMEs, logs only;
arrays and model weights are not in git). Full agent reports: `round1_reports.txt`, `round2_reports.txt`.
The earlier, runnable pipeline is `eb_pipeline/v2/`.

## Score status

**No file from this method has been scored on the real leaderboard yet.** All numbers are held-out
estimates from the training data.

| Cell | Our estimate | Public 59.31 method | Status |
|---|---|---|---|
| Task 1 mice1 / mice2 | ~99 / ~98 | ~98.8 | independently checked |
| Task 2 mice1 | ~60 (GPU-encoder version may be higher; in progress) | 67.0 | round 2 checked |
| Task 2 mice2 | ~35 | 36.6–38.8 | round 2 checked |
| Task 3 mice1 / mice2 | ~24.5 / ~19.7 | ~26 / ~26 | round 3 not yet checked |
| **Mean** | **~56–58** | 59.31 | leader: 68.8 |

Leaderboard maths: score = mean of 6 cells, so 1 LB point = 6 cell points. Task 1 is saturated.
69 needs 414 cell points in total; with Task 1 at ~197 the other four cells must sum to ~217.

## Method in one paragraph

Closed-set identification: an encoder predicts each neuron's response (5 bins of 42 ms, 40–250 ms,
Anscombe, z-scored per session) to every candidate glyph; a Gaussian likelihood with full (shrunk)
noise covariance scores each candidate; Sinkhorn enforces that every glyph is used as often as it was
shown; the final pick is the assignment / expected-score maximiser. Task 2 adds a label-free estimate
of the glyph position in session 5 and one round of leave-one-trial-out self-training. Task 3 blends
the encoder prediction with the four real training trials of the same session (empirical-Bayes shrinkage).

## Verified findings

1. **The glyph is at a different retinal position and scale in every session** (up to ~3 px).
   Learned shifts (dx right, dy down, px; relative to the mean of sessions 1–4):
   mice1 s1 (−3.18,+0.25) s2 (−1.06,+1.70) s3 (+2.81,−2.19) s4 (+1.43,+0.24);
   mice2 s1 (+0.72,−2.19) s2 (−1.00,+2.46) s3 (+0.27,−0.46) s4 (0,+0.20).
   Session 5, label-free: mice1 ≈ (0…+0.5, +1.5…+1.75), mice2 ≈ (−0.5…−1.5, +1.75…+2.0); mice2 dx uncertain by ~1 px.
   See `exp_enc2/SHIFTS.md`.
2. **Position-aware CNN encoder** (`exp_enc2/cnn2.py`): per-session shift+scale warp of the feature map.
3. **Longer GPU training is the biggest lever** (`exp_gpu/`): held-out-character FEV 0.77 → 0.88;
   4-trial 340-way identification 0.69 → 0.81 (mice1), 0.42 → 0.52 (mice2). Best: 48-ch core 120 epochs,
   64-ch core 60 epochs; more epochs overfit. Trained in private Kaggle GPU notebooks.
4. **Task 1**: joint matching across a mouse's four blocks with annealed Sinkhorn → ~99 / ~98.
5. **Task 2 is template-limited.** Clean session-4-as-session-5 proxy, mice1 top-1:
   0.19 (first pipeline) → 0.32 → 0.39 → 0.43 (in-sample ensemble) → ~0.49 with GPU encoders (last figure unverified).
   mice2: 0.10 → 0.13 → 0.155 → 0.17.
6. **Task 3 is information-limited**: perfect templates would give only ~17% / ~7% top-1.
   GPU cross-fitted encoders as the prior add ~+0.5 / +0.2–0.3 OCF over round 2.

## Things that did not help (do not repeat)

- 10×21 ms bins, Poisson likelihood, drift covariance, per-trial gain.
- Per-direction calibrated likelihood (slope/intercept/model-error variance per eigen-direction): neutral.
- **Fisher (E⁻¹H) reduced-rank likelihood**: every truncated rank is worse than full rank with our templates
  (mice1 Sinkhorn top-1 0.49 full → 0.36 at r=60, 0.43 at r=240). Fitting and scoring the calibration on the
  same proxy rows inflates results by ~1–1.5 points. `exp_fisher/fz.py`, `exp_fisher/fz.log`.
- Gray / hedged output images: never beat a crisp guess at our confidence levels.
- MBR vs Sinkhorn-argmax for Task 2: neutral on fresh rows.
- More than one self-training round, or soft targets at T=4: hurts.
- Adding in-sample CNNs on top of the GPU cross-fitted ensemble for Task 3: slightly worse.
- Diagonal-noise fit of the session-5 position: fails; full covariance is required.

## Shortcuts checked and ruled out

- Test rows are **not** aligned across mice or sessions (same-row posterior agreement at chance).
- Spike times are relative to image onset; there are no absolute timestamps.
- No slow drift across consecutive rows in train or test order (lag-1 autocorrelation of residual
  population rate ≈ 0.00–0.02), so neighbouring trials carry no usable state.
- Presentation order differs between repeats and sessions.

## Open directions

- Task 2 with GPU encoders on real session 5 (running), position beyond the ±3 px grid for mice1.
- Stronger encoders: more seeds, wider cores, in-network session-5 readout slot, per-session readout adaptation.
- A real leaderboard submission to calibrate the held-out estimates.

## Rules used throughout

- The public 59.31 release is used only as an external agreement yardstick, never as labels or outputs.
- Proxies must use encoders blind to the held-out session/repeat, with target rows shuffled.

## Leaderboard calibration (2026-12-22)
| file | held-out estimate | public leaderboard |
|---|---|---|
| submission_v3.zip (T1 exp_t1, T2 exp_t2b, T3 exp_t3b) | 55–57 | 55.97279 |
| submission_v4.zip (T1 exp_t1, T2 exp_t2c/t2gpu, T3 exp_t3c) | 57–59 | 58.38912 |

Both scores fall inside the predicted ranges, so the session-4-blind proxy and the fresh-row Task 3 estimates can be used to rank methods.
The v3 -> v4 gain is +2.42 mean = +14.5 cell points (predicted about +12 to +13 from the T2 and T3 proxies).

## Session-5 self-training ceiling (exp_gpu2, 2026-12-22)

In-network EM self-training of the Task 2 encoders (pseudo-labels from the Sinkhorn posterior, session-5 readout slot,
optionally shared readout or core unfrozen). Session-4-blind proxy, 8 models, mean(b5,w4), Sinkhorn T=1.5 argmax:

| | mice1 | mice2 |
|---|---|---|
| no self-training | 0.485 | 0.168 |
| in-network EM, best setting (tuned on the proxy) | 0.513 | 0.210 |
| same, row cross-fitted | 0.499 | 0.204 |
| oracle: fine-tune on TRUE labels of 75% of rows, cross-fitted | 0.523 | 0.231 |
| exp_t2c closed-form self-training (in submission v4) | 0.519 | 0.210 |

- No gain over exp_t2c. Even perfect labels reach only 0.523 / 0.231, so session adaptation is nearly exhausted;
  the remaining Task 2 error is per-character template error and trial noise.
- Temperature 4 (the public recipe's value) is destructive on our calibrated likelihood; T <= 1 with 2-3 short rounds is best.
- Full tables: `exp_gpu2/results.md`.

## Spikes-to-glyph decoder, quick CPU test (exp_gen/g2.py, 2026-12-22)

MLP from single-trial features to a 256-dim glyph embedding (cross-entropy over the 2,748 glyphs + MSE), trained on
repeats 0-2 and tested on repeat 3, alone and added to the exp_t3c likelihood with a weight chosen by NLL.
Decoder alone 0.3-1.4% top-1 against 3.9-8.8% for the matching pipeline; the fitted weight was 0 in 7 of 8 cases.
A GPU version with richer input, augmentation and multi-window views is being tested in exp_dec.
