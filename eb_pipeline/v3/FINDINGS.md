# Findings so far (rounds 1–4) — status 2026-12-21

This file is the entry point for anyone (human or agent) picking the work up.
Code for each experiment stream is in the sibling `exp_*` directories (scripts, READMEs, logs only;
arrays and model weights are not in git). Full agent reports: `round1_reports.txt`, `round2_reports.txt`.
The earlier, runnable pipeline is `eb_pipeline/v2/`.

## Score status

Best scored file: submission_v8.zip, **61.22609** (see "Leaderboard calibration"). The table below holds the
estimates made before the first submission.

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

- 10×21 ms bins (superseded: they help with GPU encoders, see the 2026-12-22 section), Poisson likelihood, drift covariance, per-trial gain.
- Per-direction calibrated likelihood (slope/intercept/model-error variance per eigen-direction): neutral.
- **Fisher (E⁻¹H) reduced-rank likelihood**: every truncated rank is worse than full rank with our templates
  (mice1 Sinkhorn top-1 0.49 full → 0.36 at r=60, 0.43 at r=240). Fitting and scoring the calibration on the
  same proxy rows inflates results by ~1–1.5 points. `exp_fisher/fz.py`, `exp_fisher/fz.log`.
- Gray / hedged output images without registration in the objective (superseded: the registration-aware, gated version helps, see below).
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
| submission_v5.zip (v4 + spikes-to-glyph decoder on T2 and T3) | 59.2–59.6 | 60.08155 |
| submission_v6.zip (v5 + gated gray images) | about 61 | 60.86511 |
| submission_v7.zip (v6 + 21-ms view on T2) | a little above v6, about 61 | 61.11144 |
| submission_v8.zip (v7 + real-trial decoder, mice1 T2) | about v7 + 0.1 | 61.22609 |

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

## 2026-12-22: decoder, gray images, sweeps, ceiling

Task 2 numbers are the session-4-blind proxy (n = 2,748 per mouse; SE about 0.010 mice1, 0.007 mice2).

- **Decoder** (`exp_dec/`): contrastive spikes-to-glyph network added to the matching score. One-to-one accuracy
  0.519 -> 0.561 (mice1), 0.210 -> 0.236 (mice2), weights cross-fitted (`exp_dec/comb_t2f.py`).
- **Gray images** (`exp_img/`, `render_job/`): registration-aware expected-score optimisation, used only where it beats the crisp glyph
  by 2 points. On 780 held-out rows: T3 +2.2 / +1.6, T2 +0.5 / +2.3 OCF. Weights over the top 32 glyphs are rescaled to sum to 1
  (they hold 0.47 / 0.31 of the T3 probability); the held-out test used the same rescaling. Not tested: more candidates.
- **21-ms bins with GPU encoders** (`exp_b10/`, 4 models): b10+w4 against b5+w4, one-to-one (T=1.5) 0.471 -> 0.479 and 0.167 -> 0.179,
  NLL 2.34 -> 2.29 and 4.37 -> 4.27. The three views together: 0.482 / 0.187. Consistent on both mice, each about 1-2 SE.
- **Encoder training sweep** (`exp_aug/table.md`, 13 arms x 4 models): image shifts, trial mixing, mixup, dropout, gain jitter, EMA/SWA/snapshots
  and distillation do not help; Poisson loss is much worse. Only the Huber loss improves NLL on both mice (-0.02..-0.03 / -0.08).
  Doubling the ensemble gives +0.016..0.019 (mice1), about 0 (mice2).
- **Task 2 likelihood / shrinkage / stacking variants**: no established gain.
- **Wider encoders** (one run each, CPU): 96 and 128 channels are worse than 48 at these epoch counts.
- **Fine timing** (`exp_fine/`): with weights estimated without the held-out trial, bins below 25 ms identify worse, down to chance at 1 ms.
  Computing the weights with the held-out trial included gives a false gain at 1 ms. Co-firing, latency and burst features were compared
  only with that leaky version, and even there did not beat counts.
- **Pre-onset (0-40 ms) regression**: explains 4-7% of trial noise; almost no gain once the full noise covariance is used.
- **More shortcuts ruled out**: no test/train spike overlap above the background level, no scorer loophole with degenerate images.
- **Ceiling study** (`exp_ceil_results.md`): simulated, assumes Gaussian noise on binned counts.
- Architecture comparison (`exp_arch/`): not run yet. The first attempt had no GPU and was cut off after one arm.

## 2026-12-22 (evening): third view, session adaptation, learned matching

Session-4 proxy, decoder included, cross-fitted weights, one-to-one top-1; v5 = 0.5611 / 0.2358 (mice1 / mice2).

- **Huber loss did not replicate** with 8 models per arm (`exp_hb/`): no better than the reference loss.
- **21-ms view added to v5** (`exp_t2h/comb0.py`): +0.0098 +- 0.0043 / +0.0084 +- 0.0039, NLL 2.041 -> 1.997 and 3.836 -> 3.796. Used in v7 (`v7/t2v7.py`), without self-training of that view.
- **Self-training the 21-ms view** (`exp_t2h/run.py`, `comb.py`): becomes overconfident and is no better than the plain view. A different model-error estimate did not change this.
- **Session adaptation from the pipeline + decoder posterior** (`exp_t2h/joint.py`): no gain. With true labels (upper bound for this regression) only +0.008 +- 0.006 / +0.022 +- 0.006.
- **Scorer check**: binarised glyphs (>= 128) score 100; the antialiased originals score about 70 against the binary reference.
- **Learned matching** (`exp_lm/lm.py`): network correction of the Gaussian matching score, trained on real and synthetic trials (template + real residuals of other
  glyphs). First result, one 5-bin network (step 900): +0.0113 +- 0.0040 / +0.0073 +- 0.0028 over v5; over v7 (`stack.py`) +0.0069 +- 0.0025 on mice1 and 0 on mice2.
  A second seed plus the 4-window view (`lm2.py`, `stack2.py`) do not add more: +0.0066 +- 0.0033 on mice1 and 0 on mice2 over v7. Saturated.
- **Decoder architecture comparison** (Teammate 2, branch claude/nice-feynman-4v3qrw, eb_pipeline/teammate2/arch): single trial, 2 seeds, top-1 mice1 / mice2.
  Current decoder `Rfin42` 0.0668 / 0.0274 is the best. Trial-pair loss 0.0581 / 0.0231 (its own reference R42: 0.0526 / 0.0199), siamese templates 0.0510 / 0.0180,
  25-ms bins 0.0532 / 0.0215, templates 0.043-0.046 / 0.016-0.019, factorised 0.038 / 0.017, temporal conv 0.032 / 0.013, prototypes 0.015 / 0.007, transformers below 0.01.
- **Decoder with synthetic trials** (`exp_syn/`, 3 models per arm): harmful. Decoder alone, one-to-one mice1 / mice2: real trials only 0.357 / 0.141, 50% synthetic 0.306 / 0.117,
  80% synthetic 0.263 / 0.095. Nothing is gained when they are added to v7.
- **Real-trial b5 decoder added to v7** (`exp_syn/comb2.py`): +0.0066 +- 0.0036 (mice1), -0.0029 +- 0.0019 (mice2); with learned matching +0.0087 +- 0.0041 / -0.0029 +- 0.0019.
  Alone it beats the older 10-model decoder (0.357 against 0.321, 0.141 against 0.134).
- **Same decoder on Task 3** (`exp_syn/syn3.py`, `comb3.py`, 6 models, proxy sessions 1 and 4): no gain. Added to pipeline + old decoder, one-to-one accuracy changes by
  -0.0007, -0.0004 (mice1) and +0.0007, -0.0011 (mice2), each with SE 0.001-0.003; NLL improves slightly (up to 0.04). Production scores for the real Task-3 rows and session 5 are saved locally, unused.
- **v8** (`v8/`): v7 with the real-trial b5 decoder added to the mice1 Task 2 scores (10.2% of those answers change). Tasks 1 and 3 and mice2 as in v7. Proxy gain +0.0066 +- 0.0036 on one of six cells, about 0.1 LB. Built and checked: 446 Task 2 rows differ from v7, Tasks 1 and 3 identical. Scored 61.22609.
- **Rules check**: section 6 of the competition rules allows external data and pretrained models that are public and free to all, if they are declared. Hand labeling of test records is not allowed.
- **Status**: every model trained on the competition data alone now levels off at about 0.58 / 0.24 on the Task 2 proxy.
- **Pretrained mouse visual cortex model** (`exp_fm/`): MICrONS digital twin core (Wang et al., Nature 2025; code cajal/fnn, MIT), frozen, glyphs at 72 and 112 px on its 144x256 monitor. Not useful.
  Alone, ridge readout, unseen glyphs: FEV 0.704 / 0.759 (72 px) and 0.682 / 0.728 (112 px), against 0.397 / 0.467 for pixels and 0.827 / 0.821 for our encoder.
  Added to our encoder's errors it removes none of them (mice1 -0.002 +- 0.002, mice2 -0.008 +- 0.002 at 72 px). The best plain blend removes 0.7% (mice1) and 2.4% (mice2) of the error, too little to matter.
  Only the frozen core was tested, not a fine-tuned one.
- **21-ms view on Task 3** (`exp_t3b20/`): no gain. Added to pipeline + decoder, one-to-one accuracy changes by -0.0015, +0.0007 (mice1 s1, s4) and +0.0004, -0.0007 (mice2), SE 0.001-0.002.
  Without the decoder: +0.0011, +0.0007, +0.0036, +0.0018. Its encoder prior was mapped from the 42-ms and 50-ms heads; no 21-ms encoder blind to the held-out repeat exists.
- **Trial-pair training of the best decoder** (`exp_syn/pair.py`, weights 0.5 and 1.0, 3 seeds each, against arm `real`): no gain. Decoder alone, one-to-one mice1 / mice2: real 0.357 / 0.141, weight 0.5
  0.357 / 0.140, weight 1.0 0.347 / 0.136 (SE of the differences 0.007 / 0.005). Added to v7: +0.004 +- 0.004 on mice1, within 0.002 of zero on mice2, no better than the decoder already in v8.

## 2026-12-23: presentation order carries over between sessions

- Source of the idea: public thread 766622, where a participant reports that the character order looks the same in every session and in both mice. The host answered that the order is not in the
  released dataset and welcomed further exploration within the rules. A direct yes/no question on using it (thread 770969) has no answer yet.
- `exp_prev/t2.py`, training data only: activity at 0-40 ms (still the response to the previous character) covaries between trials of the same character in different sessions
  (about 0.004 of the variance, both mice) and not between repeats in the same session (about -0.001). Shuffled characters give 0.000. This fits one order per repeat round, different between rounds, reused every day.
- `exp_prev/t3.py`: decoding the previous character from 0-40 ms, the two mice agree above chance (top-5 of one mouse in the top 10 of the other: 0.0085, chance 0.0036, scrambled groups 0.0055). Weak, first version.
- Not used in any submission.
- `exp_k/`: test of 32, 96 and 192 candidates in the gray image optimiser on held-out rows; no result yet.
- Public open solution at 63.03739 (shipeixing, v10): not run and not copied.

## Per-trial gaze, more grey-image candidates (Dec 23)

Idea taken from the public v10 solution (shipeixing, Apache-2.0 code, LB 63.04): let every single trial have its own small image offset
and average the likelihood over offsets with a Gaussian prior, instead of one glyph position per session.

- `exp_gaze/g1.py`, Task 2 held-out session 4, one view (42-ms bins), one-to-one accuracy: mice1 0.4578 -> 0.4975 with offset SD 1.5 px
  (+0.040 +- 0.005); mice2 0.1721 -> 0.1794 with offset SD 1.5 px and gain SD 0.2 (+0.007 +- 0.004). Gain alone: no clear change.
  Not yet the full three-view + decoder blend (`g2.py`, `c2.py`).
- `exp_gaze/g3.py`, Task 3 held-out repeat 3: per-row top-1 on mice1 session 4 0.0852 -> 0.0964 (+0.011 +- 0.003), NLL 5.667 -> 5.550,
  but one-to-one accuracy unchanged (0.0873 vs 0.0866). Blend with the decoder not yet measured (`c3.py`).
- `exp_k/`: grey image optimised over the top 192 glyphs (was 32), grey-or-crisp gate also scored over 192: Task 3 +0.93 +- 0.34
  (750 held-out rows, four cells), Task 2 mice2 +0.97 +- 0.31; with gate margin 0 +1.03 / +1.47. Best of about ten variants, so slightly optimistic.

### Full blends on held-out session 4 (Task 2) and repeat 3 (Task 3), OCF, crisp images, weights cross-fitted

| Task 2 recipe | mice1 | mice2 |
|---|---|---|
| v8 | 66.43 | 38.20 |
| + per-trial gaze and gain in the pipeline | 69.00 (+2.57 +- 0.41) | 38.73 (+0.53 +- 0.30) |
| + contrastive network of the v10 solution (6 nets) | 72.21 (+5.79 +- 0.55) | 40.23 (+2.04 +- 0.42) |
| + 0-40 ms fingerprint | 73.31 (+6.86 +- 0.57) | 40.18 (no gain) |

Gaze settings were chosen on the same rows (seven tried), so slightly optimistic. The network alone: about 0.33 / 0.12 one-to-one per net.
The real-trial decoder (`exp_syn`) gets weight 0 once the network is in and is dropped.

- Task 3 gaze (`exp_gaze/blend_t3.log`): mice1 +0.64 / +0.69 (sessions 4 / 1, SE 0.25); mice2 +0.07 / -0.02, so mice1 only.
- Presentation order (`exp_prev/`): not recoverable from the spikes. Simulated Task 3 ceiling if the order were known: about +6.5 LB points.
  By-product: 0-40 ms activity repeats per character across days, probably because the daily order repeats. Session 5 shows it too: score at the v8
  character 0.13-0.15 nats on confident mice1 rows, scrambled -0.09 to -0.15. At the time the host had not ruled; since then inferring the order from the recordings alone is permitted (see the next section).

### Is the 0-40 ms fingerprint the source of the 77-96 leaderboard scores? No.

Alone it ranks the right character first for 0-0.15% of rows (chance 0.04%); top 20: 0.8-1.6% (chance 0.7%). It adds about +1.1 OCF to one of six
cells. Knowing the true order would be worth about +6.5 LB points in our Task 3 simulation, still far from 90. How the top teams score 77-96 is not known to us.

### Contrastive network on Task 3 (held-out repeat 3, networks trained on repeats 0-2, 6 nets per mouse, `exp_nc/blend_t3_net.log`)

OCF change against v8, crisp images: mice1 s1 +1.34 +- 0.34, s4 +0.83 +- 0.40 (including per-trial gaze, +0.69 / +0.64 of it); mice2 s1 +0.08 +- 0.29, s4 +0.46 +- 0.25.
NLL improves in all four cells (5.44 -> 5.32, 5.26 -> 4.98, 5.97 -> 5.84, 6.23 -> 6.14). Used in v9 (weights `v9_build/w3.json`).

## 2026-12-23 (morning): presentation order, second attempt

- **Rule clarified.** Host, thread 770969: "inferring or reconstructing the stimulus presentation order solely from the released neural recordings is permitted"; unlabelled test recordings may be used for
  normalisation, calibration, session parameters / EM and joint assignment. The host is also reviewing the recent high scores (thread 771660).
- The previous character leaves a trace beyond 0-40 ms, up to about 130 ms, in both mice (`exp_ord2/a2.py`, same-character minus different-character control).
- EM for the previous character (`em6.py`, cross-fitted over characters, every picture used equally often): the two mice name the same predecessor above chance (mice1 top-5 in mice2 top-20: 0.0132, scrambled 0.0060 +- 0.0005).
  Real, but far too weak to use. Without the equal-use constraint a few "popular" pictures give a false overlap of about 0.09.
- One trial tells about the next: at most about 2.6 nats (mice1) and 0.85-1.85 nats (mice2), measured inside trials (`exp_prev/g1.py`), i.e. optimistic. Recovering five round orders plus the unknown round of every trial needs roughly
  as much as all recordings contain, so recovery is not realistic with these methods.
- **No evidence that Task 3 is one separate round, but not ruled out.** Its mean activity does not differ from the training trials of the same session (chi2/df 0.75-1.12), also not along the slow session clock
  (shift -0.03 to 0.04 sd, SE 0.021, `dr.py`). Limits: the clock is clearly detectable only in mice2 session 4 and weakly in mice1 sessions 1-2, and a round in the middle of a session would show no shift.
  A similarity test had looked positive (z 10-50); that was trial-wise excitability, not order (`tt*.py`; do not reuse those z values).
- Learned re-ranker on the blend (`exp_nc3/rr.py`): +0.4 / -0.2 at best, not used. More copies of the same network: 1 -> 6 nets gives +1.4 / +0.9 OCF in the blend, flattening.

### Blend is exhausted; where the headroom is

- `exp_all/s1.py`, Task 2 held-out session 4, OCF over the v9 blend: learned matching +0.05 +- 0.18 / 0.00, real-trial decoder 0 / 0, no-gaze pipeline -0.39 +- 0.12 / 0.00 (mice1 / mice2).
- Reminder from `exp_ceil_results.md` (simulated, not measured, +-5 points on Task 2): matching trials to PERFECT templates gives about 65 on the leaderboard, about 68 with 21-ms bins. It has no per-trial gaze, which may raise it.
  On this estimate better templates alone do not reach 70.

## 2026-12-23: presentation order from single-trial links (`exp_link/`) - works

Host: inferring the order solely from the released recordings is permitted (thread 770969). Idea: the end of one trial continues into the start of the next, so score every pair of trials for "j directly follows i".
This corrects the earlier conclusion that the order is not usable; the character-average approach (`exp_ord2`) was too weak.

- Link score: linear-Gaussian model, history before a cut -> next 40 ms, trained on cuts INSIDE trials (no labels). Held-out information about 2.6 / 1.4 nats per link (mice1 / mice2).
- Applied to real trial boundaries, all 28 pairs of recordings (4 days x 2 mice) agree on which character follows which: z 16-93; reversed direction and scrambled characters -2 to 3.6.
- Eight recordings combined: 629 links above 0.9 (scrambled 22), 179 above 0.99 (scrambled 0) of about 13,700. A linked pair is adjacent in exactly one of the five rounds.
- Held-out Task 3 (repeat 4, own labels and trials excluded), OCF gain over the v9 blend: mice1 s4 +1.93 +- 0.39, s1 +0.67 +- 0.33, mice2 s4 +0.27 +- 0.24, s1 +0.27 +- 0.25; scrambled -0.23 to +0.12 (`t3o.py`).
- Did not help: training on the probable real links (`em1.py`, overfits); the residual after the first 40 ms (`r4.py`: large gain inside trials, none at real boundaries).

### Order evidence on Task 2, and submission v10a

- Held-out session 4 with ALL its characters unknown, order from the other 7 recordings (`t2o.py`, `full.py proxy`), OCF over the v9 blend: mice1 72.21 -> 79.04 (+6.82 +- 0.56), mice2 40.23 -> 42.24 (+2.01 +- 0.47);
  scrambled order -0.19 +- 0.16 / -0.24 +- 0.14. If the neighbours' identities were known: +7.7 / +4.6. Scale 0.8 and the settings were chosen on these rows, so slightly optimistic.
- Session 5 follows the same order: at v9's confident mice1 characters the order score is +1.13 / +1.44 nats (predecessor / successor), scrambled -0.01 / -0.04.
- Different order estimators (pairs, turbo, five-round clustering) agree within 0.03 NLL; feeding identities back does not snowball. The full order is not recovered: roughly 10 of the ~15 nats per link needed (rough estimate).
- 0-40 ms is the best window at real boundaries (50 and 60 ms worse), averaging with the network adds nothing (`r6.py`, mice2 only).
- `v10_build/`: v10a = new Task 2 and Task 3 answers; grey images reused from v8 / the v9 render where they still fit, new grey images are rendering.

**Leaderboard: v10a (order method, partly reused images) = 64.17374**, up 2.95 from v8 (61.22609); the estimate before upload was about 64.

### Link networks and v11

- Small network on top of the linear link model (`l3.py`, `l3s.py`; all recordings, unit dropout): information per link on held-out trials 2.64 -> 2.91-2.95 nats (mice1), 1.31 -> 1.58 (mice2).
- Held-out Task 2 over the v9 blend: average of three networks mice1 80.37 (+8.16 +- 0.56), mice2 42.53-42.61 (+2.3 to +2.4 +- 0.5); linear links gave 79.04 / 42.24.
- The networks do NOT pin down more of the order (links above 0.9: 583 vs 629 linear; scrambled 13) and do not change Task 3 (+0.2 to +1.9, `t3o.py`).
- Refitting the linear model on probable real links, anchored to the surrogate (`em2.py`): mice1 worse (76.1-78.6), mice2 41.5-42.4 vs 42.24, no gain. Mean late response of the preceding character (`tp.py`): +0.09 / +0.07 nats inside trials, not used.
- Two steps ahead (a->b->c) also carries evidence, too few pairs to use (`st.py`).
- v11 = network links for Task 2; Task 3 = geometric mean of the linear and network runs (the mean itself was not validated separately).

### Contrastive decoder variants (siclink-enc-nc-a1, `exp_nc3/cmp_*.log`): no gain

- Five training variants (avg, xday, tmpl, bs, all; two seeds each) are all weaker alone than the base recipe at two seeds (top-1 mice1 0.27-0.33 vs 0.33, mice2 0.10-0.12 vs 0.13).
- Added to the v9 blend on held-out session 4: mice1 +0.14 to +0.40 (+- ~0.2), mice2 -0.29 to +0.08 (+- ~0.2). Best of ten comparisons, so no reliable gain; the base recipe stays.

### v11 full images; six larger link networks (GPU, teammate 2)

- v11_full: all grey images rendered for the order-aware answers. Task 3 images were made for the v10a posterior; on 640 sampled rows, scored under the v11 posterior, they add +1.28 +- 0.10 over the reused images (this assumes the posterior is right).
- `tm2/linknet_gpu.py`: links above 0.9 per design 578-611 (gru best), average of all six 542, scrambled 9-18. No design pins down more of the order than the linear model (629; scrambled 13-22), so bigger networks on the same inputs do not look like the way to the full order.

### State carry-over between consecutive trials (correction, works)

- CORRECTION: activity after 40 ms DOES share state with the previous trial. Pairs supported by the order from the other seven recordings vs pairs with the same link score that it rules out (`clk2.py`): whitened residual similarity 40-250 ms +1.4 to +2.0 (mice1, SE 0.32) and +0.6 to +0.8 (mice2, SE 0.23-0.25), in all 8 recordings. The earlier "0.005" note was wrong.
- Used as a Gaussian term in the link score (`late()` in `full3.py`; cross-covariance = RHO x within-trial early/late covariance; RHO tried .3, .45, .6 on these rows).
- Held-out Task 2 (v9 -> network links -> + carry-over): mice1 72.21 -> 80.37 -> 83.59 (+11.37 +- 0.60), mice2 40.23 -> 42.6 -> 43.19 (+2.96 +- 0.51).
- Control with trials shuffled separately per recording: 77.97 against 80.29 without the term (one network), i.e. worse, as expected. One shuffle shared by all recordings is NOT a valid control (81.68): it keeps the recordings aligned.
- Task 3 proxy, carry-over evaluated per candidate character (`t3p.py`): mice1 s4 +2.82 +- 0.43, s1 +1.35 +- 0.39; mice2 s4 +0.40 +- 0.26, s1 +0.51 +- 0.26 over v9.
- v12 = this model for Task 2 and Task 3 (`full3.py real`, `t3r.py`), images reused where they still fit.
- Richer carry-over terms (`full4.py`, one network, mice1): base 82.96, whole trial i 82.34, four history windows 80.32, plus three windows of trial j 80.10. The simple base term stays.

### Carry-over: self-match bug, clean control, label-free order metric

- Metric: evidence of one recording for the order estimated from the other seven, sum log(1-P+P*LR). No labels needed; much less noisy than OCF. Characters of the order permuted = control.
- Bug (in v12 too): a trial could be matched with itself in the Sinkhorn step, and the carry-over term gives that pair a huge score. Fixed in `full3.py` (MASK). Held-out Task 2 hardly moves: mice1 83.59 -> 83.30, mice2 43.19 -> 43.38 (nll slightly better in both).
- With the fix the carry-over adds evidence +1221 +- 38 on 7852 (mice1) and +305 +- 17 on 3190 (mice2); before the fix it looked like +40 +- 39 for mice1. rho .6 is a little better than .45 (+137 +- 14, +49 +- 6).
- `did.py`: supported minus unsupported pairs at equal link score, links without late activity: +2.16 +- 0.12 (mice1), +0.89 +- 0.11 (mice2); permuted order -0.25 +- 0.16, -0.22 +- 0.14. A first version included pairs of a character with itself and gave a false positive in the control.
- Covariance learned from real links (`ll.py`): far worse than the assumed shape, but measured before the self-match fix, so not a valid comparison yet.
- Chain message passing with a state carried along the chain (`bp2.py`): evidence of the unused recording 2444 -> 2546 after 3 rounds, then falls to 2284 after 18 (overconfident). No Task 2 gain (83.2, and 81.5 after 18 rounds).
- Tuning the carry-over term with the label-free metric (`ll3.py`, after the fix; about 18 settings compared on the same recordings, so the best ones are slightly optimistic): best changes are worth about 1% (raw 40-250 ms activity of the second trial: +83 +- 18 mice1, +23 +- 6 mice2; whole first trial +61 +- 15, +15 +- 8). Mixing in 10% of the covariance learned from real links helps mice1 (+96 +- 15) but not mice2 (-16 +- 8); 20% or more hurts both. The term is close to its limit in this form.

### Session clock (new, works)

- `clock.py`: slow drift leaves a mark without any order or label: along one direction of the activity the character means vary LESS than chance, because the repeats sit in different rounds. Held-out F (chance 1.00): mice1 .66 .53 .95 .72, mice2 .96 .82 .96 .49 (sessions 1-4). Trials shuffled: 0.97 to 1.03. Artificial drift reproduces it.
- `clk8.py`: time posterior per trial (5 rounds x 3 positions), EM, cross-fitted over characters, strength calibrated on unseen characters. Earlier versions (`clk5`-`clk7`) were overfitted or used an approximate likelihood that rewarded shuffled data.
- `jclk.py`: one position per character and round shared by all recordings: +2.5 nats per unseen character (early stopping is needed; it overfits after about 4 steps).
- Links tied to the same round in all recordings, balanced within the round. Judged by a neutral test (left-out recording, 0-40 ms links only): order evidence +490 +- 37 on 7945 (mice1), +257 +- 23 on 3227 (mice2). WARNING: tests that include the clock or carry-over in the test recording give inflated gains (+38%, or far more with the shared clock), because two trials from the same time look alike without being neighbours.
- Held-out Task 2, `full7.py`, one network, RHO .6: mice1 no clock 83.14 -> clock 86.08 (nll 1.249 -> 1.127); test clock reversed 77.63.
- Network instead of the Gaussian for the carried-over state (`gate.py`): +3% (mice1), 0 (mice2). Not worth a GPU run.
- Three networks with the clock, held-out Task 2: mice1 86.11, mice2 44.00 (one network 86.08, 43.95).
- Task 3 proxy (`t3q.py`), new order without / with the session's own clock: mice1 s4 30.92 / 30.70, s1 26.86 / 27.01; mice2 s4 20.22 / 20.17, s1 21.61 / 21.80 (v12 method 30.16, 26.73, 20.12, 21.41). In that script the clock direction is flipped for mice1, so its "reversed" row is the right one there. Only 3 known repeats, so 2 rounds are missing in the proxy and 1 in the real data.
- Loop of links and round assignments (`full8.py`): mice1 nll 1.127 -> 0.98-1.00 but OCF does not rise (85.2-86.1); mice2 falls to about 43. Not used.
- Test sessions (`clk_s5.py`): mice1 session 5 has a weak clock (direction clear: order score 1.19 vs 0.26 reversed), mice2 session 5 none, so the Task 2 gain on the test data should be smaller than held out.
- v13 = `real9.py` for Tasks 2 and 3; images reused where they still fit (exact scoring for all Task 2 rows, overlap rule for most Task 3 rows).

### The previous character changes the response to the next one (new, works)

- Map from the mean response of the previous character (40 PCs, other sessions) to the residual activity 40-110 ms after the next onset (what 0-40 ms explains removed), rank 5, learned on probable real links that were chosen with 0-40 ms links only. Strength 0.1 (`prev2.py`, `fitb.py`).
- Neutral test (left-out recording, term added to its 0-40 ms links): mice1 8434 -> 8675 (+241 +- 29), mice2 3485 -> 3936 (+450 +- 41). Wrong previous character: -193 and -331. Strongest window for mice2: 60-80 ms (+367 +- 32).
- `prev.py` also shows big gains before 40 ms; ignore them, the pairs were chosen with that window.
- Held-out Task 2, one network, clock on: mice1 86.08 -> 86.24 (nll 1.127 -> 1.090), mice2 43.95 -> 44.79 (nll 3.400 -> 3.363). Strength .15 and relearning from the better order: no better (`ordsave2.py`).
- Task 3 proxy, session 4 (`t3s.py`): mice1 30.70 -> 31.30, mice2 20.17 -> 20.45. The map was learned with the held-out repeat's session in the data (5 directions only), so a small optimistic bias is possible.
- v14 = `real10.py`. Same image reuse as v13.

### After v14: what the previous-character signal is, and images

- Clean check (left-out recording scored with 0-40 ms links only): orders built with the previous-character term are better, mice1 8435 -> 8958 (+523 +- 29), mice2 3484 -> 3766 (+282 +- 21). Caveat: the shared rank-5 map had seen the left-out recording's probable links.
- `adapt.py`: pair-specific adaptation per neuron (response to b scaled by the response to a): no gain, mice1 -14 +- 8, mice2 -83 +- 16.
- `pic.py`: picture of the previous character instead of its mean response: equal, not better (mice1 +323 vs +347, mice2 +926 vs +960). INK AMOUNT ALONE (one number) gives most of it: mice1 +272 to +349, mice2 +857 to +901. Response + picture at .06 each: mice1 +439, mice2 +943. The orders used here already contain the term, so these totals are larger than in the neutral test and only their ranking matters. The signal mostly says how heavy the previous character was, so it saturates.
- Images: freshly optimised Task-3 images are NOT better than the images v14 picks (+0.02 +- 0.21 on 160 rows, scored on 48 characters sampled from the posterior). The earlier estimate of +0.2 to +0.4 was wrong; no GPU render needed. Spreading the optimisation over sampled unlikely characters is worse (-0.97 +- 0.13 vs the top 32).
- Scoring all 11,467 reusable images exactly (`exact.py`, `combine.py`): 1,854 rows change, about +0.09 on the leaderboard by our own posterior. v15 = v14 answers with this choice.

### Clean mean response of the previous character as predictor of the next 0-40 ms (tail.py): mostly a false gain

- Neutral evidence on top of links + previous-character term: mice1 +574 +- 26 (+6%), mice2 +845 +- 50 (+16%, rank 5 x .1); wrong-character control about -1000. But inside trials the character mean adds nothing to the prediction (unexplained variance 0.6001 vs 0.6002).
- Held-out Task 2 (TB=.07, one network): mice1 86.24 -> 86.77 (nll 1.090 -> 1.083), mice2 44.79 -> 44.93 (3.363 -> 3.349). Adding the inside-trial map (TA=.4): not better.
- Task 3 proxy session 4, leak-free (t3u.py): order term only, mice1 31.30 -> 31.36, mice2 20.45 -> 20.42 (no gain); with the term scoring the candidate characters themselves, likelihood gets worse (4.720 -> 4.729, 6.002 -> 6.015). A real identity signal would have helped there.
- LESSON: the neutral evidence can rise for character-level look-alikes that repeat in all recordings. Terms must also pass the held-out Task 2 / Task 3 test before use.
- Removing from 0-40 ms what the character's own later response explains (DB=60): worse, mice1 86.24 -> 84.23; mice2 nll 3.4127 top1 0.2951 OCF 43.38 (before: nll 3.363, OCF 44.79). That part is useful signal.
- Not in any submission yet. TB=.07 for Task 2 only is worth about +0.1 on the leaderboard; bundle it with the next real gain.

### Feedback, tempering and passes (v16)

- Feeding the better Task-3 guesses back into the order (ptn.py; guesses regenerated without the held-out session): WORSE. mice1 86.24 -> 85.88 (full order) / 85.46 (own links left out); mice2 44.79 -> 44.23 / 44.10. The order gets sharper (sum p^2 1600 -> 1835) but less right. Keep the v9 guesses.
- Tempering the order evidence (temper.py): x.7, .85, 1.2, separate factors per mouse, prior +-.7: none better in likelihood than 1/1/0.
- More passes answers -> neighbour evidence -> answers (passes.py, TB=.07, one network): mice1 86.77, 86.70, 86.80, 86.94, 86.83, 86.67; mice2 44.93, 44.83, 45.25, 45.01, 45.32, 45.35. Best likelihood at pass 3-5. Baseline v15 setting (2 passes, no TB): 86.13 / 44.95. Differences of a few tenths are close to the noise.
- v16 = v15 + Task 2 with TB=.07 and three passes with their own weights (real11.py). Task 1 and Task 3 unchanged. Expected about +0.1 to +0.15.

### Millisecond timing and real-boundary correction (after v16)

- `isi.py`: per-unit table of (time since last spike, time to first spike) in 1-ms steps, tested inside trials of session 4 at 200/210 ms: adds +0.06 to +0.08 nats for mice1 (network alone 3.7 nats above chance), 0 for mice2. Refractory/burst rules are weak in these units. Closed.
- `fitc.py`: low-rank (5) correction from the previous TRIAL to the next 0-40 ms, learned on probable real links. Directions repeat across recordings (z 5 to 28 in left-out ones, one direction of mice2 session 4 flips). Strength .1 (TCS=.1, with TB=.07): Task 2 third pass mice1 86.80 -> 86.79 (nll .981 -> .976), mice2 45.25 -> 45.67; Task 3 proxy session 4 mice1 31.36 -> 31.45, mice2 20.42 -> 20.62 (v14: 31.30 / 20.45). Strength .25: worse. Worth about +0.1; not in a submission yet.
- Kaggle read access works again. Latest scored submission is still v10a (64.17374); v11-v16 were never uploaded. No new public notebook above 63.04.

### Task 1 trials as extra data (new direction)

- `t1mix.py`: Task-1 trials (6,800 per recording) are NOT interleaved with the training trials (cross links at the lowest rate in all 3 recordings tested). The order model misses no neighbours.
- `g3t.py`, `blt1.py`: noise covariance of the Task-3 pipeline from training residuals + Task-1 group residuals (no labels needed), and less shrinkage (.5 -> .2). In the full v9 blend, session 4: mice1 nll 4.977 -> 4.957, OCF 27.34 -> 27.80 (+.46 +- .22); mice2 (arm 'none') nll 6.140 -> 6.112, OCF 19.72 -> 19.78 (+.06 +- .16). Shrinkage was compared on the same rows, so slightly optimistic. Not in a submission yet.
- `exp_nc4/`: contrastive network trained with the 340 unseen characters as extra classes (pictures from our own Task-1 answers; 27,200 extra trials per mouse). The numbering agrees 340/340 across all 8 recordings. Smoke test passes; GPU run pending. The Task-1 pictures (`t1.npz`) are deliberately not in this public repository.
- Task-1 noise + order terms together, Task 3 held-out session 4 (`t3v.py`, `blt2.py`): mice1 31.45 -> 31.86 (+.40 +- .23, nll 4.711 -> 4.691); mice2 20.62 -> 20.60 (nll 6.010 -> 5.982). Used in v17 (`real17.py`, `v17_build/comb17.py`).
- Task 2, one view (b5), noise covariance pooled over all sessions with less shrinkage (`covt2.py`): nll mice1 2.386 -> 2.337, mice2 4.184 -> 4.176; adding Task-1 trials there does not help. Not in the full blend yet.

### Search for a simple leak (Dec 24)

- Files hold spike times, unit numbers and labels only. Same rows in different files do not share labels.
- `ostruct.py`: the recovered order looks random: no blocks (singular values equal to shuffled), no label steps, no repeated successors. The excess of a->b together with b->a (62 vs 25) most likely shows that similar-looking trials are confused in direction.
- `ovl.py`: probable neighbours share no spikes, so trials do not overlap.
- `edge.py`, `edge2.py`, `cut.py`: NEW FACT. In every file about 6% (mice1) / 9-10% (mice2) of the trials have an empty last ~80 samples (2.7 ms), all or nothing. Probably these presentations were one display frame short and were cut at the next onset. The marked trials are not the same characters in different recordings (|r| <= .06), so this gives no identity.
- `spec.py`: no external rhythm (mains, monitor) in single-trial spectra up to 3 kHz, so no hidden clock.
- About 10 of the ~15 nats per link needed for the exact order are available; the exact order would fix nearly every unknown trial of mice1.

### Leaderboard, Dec 24

| file | change | estimate | leaderboard |
|---|---|---|---|
| v13 | clock, network links | 66.2 | 66.04842 |
| v14 | + previous-character term | 66.4 | 66.36121 |
| v15 | v14 answers, exact choice of Task 3 images | 66.5 | **66.49854** |
| v16 | v15 + three passes and tail term on Task 2 (596 rows) | 66.6 | 66.39393 |

The v16 changes to Task 2 are dropped. Base for further work: v15. No new file until held-out tests predict a large gain.

### Agents' tests of the order design (Dec 24; agents' numbers, not repeated by a second person)

- Task 3 is a random repeat per character, not one round (share of the one-round effect: mice1 .01 +- .02, mice2 .07 +- .05). The missing round is not the same in every recording. Task 1 has its own shared order (all 28 recording pairs agree) in its own part of the session. No use for Tasks 2 and 3.
- Planted order with real inside-trial link scores: without the rounds 10% of posterior mass on true links; with known rounds about 80% of successors right (oracle). So assigning trials to rounds is the main bottleneck.
- Eye position carries over between neighbours (mice1): left-out evidence +220 +- 19 on 9026 (+2.4%), order permuted -98. Small; effect on Tasks 2 and 3 untested.
- The previous character's response after 250 ms adds little (.05/.04 nats beyond the last 60 ms of its own trial).
- Contrastive network with 340 Task-1 characters as extra classes: held-out single-trial nll .2 to .35 lower in both mice; effect in the full blend not yet tested.
- Correction on the "cut" trials: `catalog.json` gives the rule `rising_interval_halves_cap250_round_end`: one sync interval covers TWO images, so a short interval cuts two consecutive trials (agent's count of probable pairs with both cut: 28 vs 11 expected in mice1, 21 vs 10 in mice2). As a link term (`cutlr.py`) held-out Task 2 nll .981 -> .957 / 3.314 -> 3.288, OCF +.41 +- .27 / +.11 +- .33; shuffled 0.00 / -.44. Small.
- Can activity tell the first from the second image of a sync pair? No. `parity.py`: directions with alternating sign, learned on 3 sessions, reach r = -.05 to -.1 in mice1 (faint) and nothing consistent in mice2. `parity2.py`: response onset shift of consecutive trials is positively correlated (slow state), not alternating.
- Joint order by belief propagation (agent): claims a much sharper order (sum p2 4202 vs about 1500) but held-out Task 2 mice1 is 86.57 after one pass (nll 1.052), level with the current method. Overconfident, not better.
- Simulation (agent): with a precise clock (sigma .06 of the session) the order becomes recoverable, 68-79% mass on true links. The real clock is far weaker so far.
- The Task-1 network in the full blend, held-out Task 3 with order: mice1 31.45 -> 31.86 (nll 4.711 -> 4.659), mice2 20.62 -> 20.55 (6.010 -> 5.960). Most of the single-network gain was calibration.
- Round clocks (agent, `fin.py`, `rb.py`): drift gives 0 to .6 nats per trial about the round (maximum 1.61); about .8 to 1.1 would be needed for the full order in simulation. A blend of old and new clocks raises left-out order evidence (mice1 s4) from 2603 to 2992 (best of four variants). Smoothing over links mostly adds overconfidence.
- mice2 session 4, unit 56 is silent in one block inside a single round (apparently the last ~74% of round 5): 1,623 characters have one silent training trial, none has two. So a silent Task 3 trial must be a character without a silent training trial, and the reverse. Checked on held-out repeat 4 (`sil.py`): nll 5.982 -> 5.886, OCF 20.60 -> 20.76 (+.16 +- .18; silent rows +.91); flags shuffled -.40. A sure fact, but worth little by itself.

### Joint order by belief propagation, second version (Dec 24, preliminary: audit and fair-clock rerun pending)

Code: `swarm_bp/`. Changes against the first version: sharper round clocks (mean of old and new), sync-pair term, Task-3 rows, session 5 of both mice added to the order through its inferred identities, exact sum over trial-to-round assignments when reading identities.

| held-out session 4 | v15 method | new order | characters of the order permuted |
|---|---|---|---|
| Task 2 mice1 | 86.8 | 94.4 | 72.2 (visual only 72.2) |
| Task 2 mice2 | 45.3 | 50.5 | 40.2 (visual only 40.2) |
| Task 3 mice1 (clock without repeat 4) | 31.5 | 37.4 | 27.8 (visual only 27.8) |
| Task 3 mice2 (clock without repeat 4) | 20.6 | 24.1 | 20.1 (visual only 19.8) |

Known caveat: in the Task 2 rows the test session's new clock subtracts the character mean of other sessions, which needs the identity. The rerun with the old clock and with no clock decides.

### Audit and fair-clock test of the new order (Dec 24)

- Independent audit: no path hands over true identities. Groups and trials shuffled before the links are computed: result identical. Task 2 inflation 0 to 1; Task 3 (clock without repeat 4) up to about 2 too high on mice1 (same-group mask on the hidden trial, previous-character map that saw session 4). Dropping every doubtful input (7 recordings, old clocks) still gives mice1 87.5 against 72.2 visual (a floor).
- Fair test clock, held-out Task 2 mice2: old clock 48.04, NO clock 50.89 (nll 3.015), permuted 40.23. The real session 5 of mice2 has no usable clock, so 50.9 is the relevant row. mice1 rerun pending.
- Second read-out written separately (`BP3`, Task 3 session 4): mice1 38.89 against 37.71 for the first (+1.18 +- .40), permuted 27.37; mice2 23.60 against 23.69.
- Real run: Task 2 mean top posterior mice1 .94 (v15 .83), mice2 .38 (v15 .30); order sum p2 10023 of 13740 with all ten recordings.

### v18 (Dec 24)

- v18 = v15 with new Task 2 and Task 3 answers from the belief-propagation order (`swarm_bp/`, `swarm_t3/`, `v18_build/`). Task 1 unchanged. mice2 Task 2 read without a clock.
- Fair held-out numbers, session 4: Task 2 mice1 94.08 (old clock, pass 4), mice2 50.89 (no clock); Task 3 mice1 38.85 after removing both leaks the audit found (old terms 31.84, visual 27.80); mice2 about 23.6 (leak-free rerun pending).
- By the new posterior the characters alone gain +3.4 on the leaderboard over v15. Real mice2 Task 3 gains less in sessions 1-3 (+1.5) than in session 4 (+4.2). Estimate for v18: about 69.5.
- Images: old grey images help only where the new posterior is still flat (sharp rows: -3 to -7 at overlap < .65). 4,384 kept in Task 3, 552 in Task 2; no new images rendered yet.
- Learned link term from real neighbour pairs (`swarm_links/`), same order, test-session links only: held-out Task 2 mice1 94.08 -> 95.17 (nll .602 -> .522), mice2 48.36 -> 49.04 (3.143 -> 3.069). Not in v18.

### v18 on the leaderboard: 70.32099 (Dec 24)

- v15 66.49854 -> v18 70.32099 (+3.82). Predicted +3.50 +- 0.36 by scoring the v15 and v18 images under the new posterior (`v18_build/cmp18.py`), so the new posterior is honest, if anything a little cautious.
- Leak-free Task 3 proxy, session 4: mice1 38.85, mice2 23.55 (BP read-out, Task-1 noise base). Permuted order +0.08 +- .17 (mice2). Clocks that cannot have seen session-4 labels: Task 2 mice1 93.3.
- Simulation (agent): mice1 Task 3 reaches 45 with .38 of the order mass on the true links, 60 with .6, about 69 with the exact order; mice2 32.5 with the exact order.
- Next: learned links in the whole order, second outer loop, visual decoder cleaned with the known order, fresh images. Base is now v18.
