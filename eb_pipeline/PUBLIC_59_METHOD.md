# How the public 59.31 solution works (and where it stops)

Source: Kaggle forum topic 767161 by bowen1314 (posted 2026-12-11),
`/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/767161`.
The team published a write-up and their per-sample predictions; **no training code is public**.
This file is our summary of the write-up, used as the specification for our own re-implementation.

## Per-task scores they measured with leaderboard probes

| Cell (task x mouse) | Score |
|---|---|
| Task 1, both mice (mean) | 98.8 |
| Task 2, mice1 | 67.0 |
| Task 2, mice2 | 36.6-38.8 (their forecast, never probed) |
| Task 3, each mouse | about 25.5-26.5 (by subtraction) |

Leaderboard score = mean of the six cells, so 1 leaderboard point = 6 cell points.
Going from 59.3 to 69 needs about +58 cell points, and Task 1 has only 2.4 left.

## Pipeline

1. **Closed-set identification.** Every task is "which known glyph was shown", never image generation.
   Task 1 candidates = 300 unseen level-1 characters (13 strokes or fewer) + 40 rare two-component characters
   (the same 340 we derived). Glyphs are rendered exactly with Source Han Sans SC Regular 2.005
   (size 1600 on 2000x2000, bbox-centred, LANCZOS to 500 then 64, threshold 128).
2. **Features.** Spike counts 40-250 ms in 5 bins of 42 ms, Anscombe sqrt(c + 3/8), z-scored per unit-bin per session.
3. **Encoder (glyph -> response), one CNN per mouse.** Conv 9x9, 7x7, avg-pool, 5x5, 5x5, avg-pool
   (64 channels at 16x16, BatchNorm + ELU), 2 residual 3x3 blocks. Readout per unit: 16x16 spatial mask,
   rank-3 channel weights, shared 5-bin x 3 temporal basis, per-session gain/bias and per-session deltas
   pulled to the shared readout (L2 weight 3). Loss: MSE whitened by (0.4 S + 0.6 diag S)^-1/2, S = trial-noise covariance.
   AdamW lr 3e-3, wd 1e-4, one-cycle, 120 epochs, batch 64 characters, L1 1e-3 on masks, +-1 px shifts.
   10-20 seeds, test-time average over 9 one-pixel shifts, gray glyph input.
4. **Likelihood.** Candidate c scored as N(a + b*mu_c, V/n + kappa*H) in a whitened eigenbasis (0.7 S + 0.3 diag S):
   b = per-direction slope, H = per-direction model-error variance (both calibrated on held-out proxies),
   V = trial noise, kappa = 1.0 (Task 1) / 0.5 (Task 2). Templates for seen characters are empirical-Bayes:
   encoder prediction shrunk toward the character's training-trial means.
5. **Decision.** Each block is a permutation of its candidates: Sinkhorn on loglik/T (T = 1.5, 2, 2), then
   minimum-Bayes-risk output argmax_j sum_i P[r,i] * OCF(j,i). For flat posteriors, an 8-bit gray image is
   optimised for expected OCF through a differentiable scorer (30 Adam steps, lr 0.25, 16 posterior samples per step);
   19,182 of 21,984 Task 3 rows and 1,326 Task 2 rows are gray.
6. **Task 1 extras.** Cross-block linking of the 8 blocks (to find the 40 rare characters and for mice2 templates),
   a self-trained "task-1" readout slot.
7. **Task 2 extras.** A session-5 readout slot self-trained from Sinkhorn soft targets (T 4, 80 epochs per round;
   mice1 read at round 10, mice2 at round 1), a label-free global glyph shift ((2,-1) mice1, (2,0) mice2),
   a per-trial gain term for mice1 from the top 8 noise eigenvectors.

## Where they say it stops

- Task 1 is exhausted (197.6 of 200 cell points).
- The encoder explains 0.76 / 0.85 of explainable variance on unseen characters; more seeds, depth, pretrained
  cores each recover only 1-3% of what is missing.
- Task 3: they consider it near its data limit under this approach.
- Open lead they did not pursue: 10 x 21 ms bins carry 8-9% more cross-session information than 5 x 42 ms.
- Things that failed for them: Poisson loss, ImageNet/Sensorium cores, cross-entropy fine-tuning, 25 ms bins,
  Task 2 pseudo-labels as encoder training data, fitting the session-5 slot only on confident rows.
