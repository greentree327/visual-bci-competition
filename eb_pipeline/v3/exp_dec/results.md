# exp_dec: spikes -> glyph decoder (side experiment)   status 2026-12-22 11:10 UTC

## Verdict (Task 3)
**Yes, the decoder adds information beyond the matching likelihood, but the gain is small.** On the honest proxy (train repeats 0-2, test repeat 3,
weights fitted on the other half of the rows) the GPU 8-model `viewens` decoder ensemble moves top-1 by **+0.83 / +1.75 pp (mice1 s1 / s4) and +0.22 / +0.07 pp
(mice2 s1 / s4)**; with the Sinkhorn decision +1.09 / +2.15 and +0.44 / +0.15 pp. NLL improves in all four blocks by 0.13-0.40 nats (and in all four blocks
of the independent 3-model CPU ensemble). In cell points (score ~ 20 + 80 x accuracy): about +1.3 (mice1) and +0.2 (mice2), i.e. about +0.25 leaderboard points.
mice2 top-1 gains are inside noise (flips +40/-34, +31/-29); mice1 s4 is the only individually clear block (+119/-71).

## Main table (2748-way, single trial; top-1 % / NLL; pipeline = exp_t3c pLL v6; every number on rows not used to fit weights)
| block | pipeline as is | pipeline T-tuned | decoder alone (viewens, 8 GPU models) | combined | Sinkhorn top-1 pipe -> combined | weights a(LL), w(dec) | flips +/- |
|---|---|---|---|---|---|---|---|
| mice1 s1 | 7.79 / 5.918 | 7.79 / 5.674 | 6.08 / 5.735 | **8.62 / 5.442** | 7.79 -> 8.88 | 0.40, 0.43 | +82 / -59 |
| mice1 s4 | 8.52 / 5.975 | 8.52 / 5.667 | 7.90 / 5.448 | **10.26 / 5.264** | 9.02 -> 11.17 | 0.30, 0.57 | +119 / -71 |
| mice2 s1 | 4.29 / 6.164 | 4.29 / 6.106 | 3.13 / 6.171 | **4.51 / 5.971** | 4.26 -> 4.69 | 0.48, 0.45 | +40 / -34 |
| mice2 s4 | 3.28 / 6.398 | 3.28 / 6.378 | 2.73 / 6.390 | **3.35 / 6.228** | 3.49 -> 3.64 | 0.50, 0.48 | +31 / -29 |
(decoder NLL after its own cross-fitted temperature. Source: dl/userfin1/comb_viewens.json, score files downloaded by the owner.)
Baseline to beat (exp_gen/g2): MLP decoder 0.4-1.4% alone, combination weight 0. This decoder: 2.7-7.9% alone, weight about 0.5.

## Ablations (fin1 kernel, GPU, train reps 0-2 -> rep 3; single-model top-1 % mean over 4 sessions and seeds | ensemble top-1 % on s1, s4)
| group | models | mice1 single | mice1 ens s1/s4 | mice2 single | mice2 ens s1/s4 |
|---|---|---|---|---|---|
| noaug (4 views as one input, 10 ep) | 2 | 2.25 | 2.07 / 3.17 | 1.26 | 1.71 / 1.20 |
| augA (same input, moderate aug, 16 ep) | 3 | 4.45 | 3.97 / 5.82 | 2.19 | 2.55 / 2.11 |
| augA2 (strong aug + dropout .5, 30 ep) | 3 | 6.14 | 6.26 / 7.06 | 2.51 | 3.06 / 2.47 |
| v5  (5 ms bins 0-250, aug A) | 2 | 4.40 | 3.53 / 4.69 | 2.15 | 2.69 / 1.35 |
| v10 (10 ms bins 0-250) | 2 | 4.69 | 4.55 / 6.11 | 2.29 | 3.06 / 2.18 |
| v25 (25 ms bins 0-250) | 2 | 6.04 | 5.79 / 6.99 | 2.38 | 2.58 / 2.29 |
| v42 (42 ms bins 40-250 = the pipeline's own binning) | 2 | 6.43 | 5.93 / 7.86 | 2.54 | 3.28 / 2.55 |
| viewens (v5+v10+v25+v42 as separate models) | 8 | 5.39 | 6.08 / 7.90 | 2.34 | 3.13 / 2.73 |
| lin (linear spike encoder, L2 score) | 2 | 2.41 | 1.93 / 2.69 | 1.31 | 1.06 / 1.60 |
| all (16 aug models) | 16 | 4.98 | 5.79 / 7.86 | 2.21 | 3.38 / 2.44 |
Reading: (1) augmentation is the biggest lever: x2 (moderate) to x2.7 (strong) on mice1, x1.7-2 on mice2; without it the MLP memorises the trials (val NLL above chance).
(2) Finer time bins are WORSE, monotonically (5 ms < 10 < 25 < 42 ms): there is no usable fine-timing information; the best single view is the pipeline's own 5 x 42 ms binning.
(3) Multi-view helps only as an ensemble of separate models (viewens ~ v42 alone in top-1, better NLL: mice1 s1/s4 5.83/5.49 vs 5.81/5.48 for v42 -> a tie); as one concatenated input it is worse.
(4) Reconstruction ("generative") head: 16x16 image BCE, scored against the 2748 glyphs rendered at the session position: 0.6-1.0% top-1 alone, and zero added value
in the combination (pipeline+recon = pipeline; all three = pipeline+contrastive). The closed-set contrastive head carries everything.
(5) Transformer over unit tokens did not train in 12 epochs (smoke) and was dropped; a linear spike encoder is far worse than the MLP.
CPU fallback runs (smaller models, 5-ms base bins, used while downloads were blocked) agree: 3-seed ensemble combined top-1 mice1 8.77 / 9.79, mice2 4.88 / 3.75
(Sinkhorn 9.17 / 10.41, 5.06 / 3.89); no-augmentation model 1.5-3.2% vs 4.7-7.9% with augmentation (logs/comb_cpu1.log, logs/comb_cpum.log, logs/cpu*.log).

## What was built (dec.py, one self-contained file; gen.py NAME push; comb.py / comb2.py combination; tab.py curves)
* Input: raw spikes -> 1-ms counts on GPU -> augmentation (per-spike jitter, whole-trial latency shift, thinning, random 20-80 ms window crop in z-space, unit dropout,
  Gaussian noise, averaging with another training trial of the same glyph) -> multi-view binning (any list of [bin ms, t0, t1]) -> sqrt(count + .375),
  z-scored per session with train-repeat statistics only.
* Spike encoder: sessions pooled, shared residual MLP trunk (1024 x 2 blocks), per-session unit gain and hidden bias -> 256-d embedding (+ 16x16 reconstruction head).
* Glyph encoder: glyph warped by a learnable per-session shift/scale initialised from the known shifts (verified: the + sign trains better than the flipped sign,
  theta stays within 0.2 px of the init), random sub-pixel glyph jitter, small CNN -> 256-d embedding.
* Loss: InfoNCE / cross-entropy of the trial against 1024 sampled glyphs (cosine, learnable temperature) + BCE reconstruction. Test score = log-softmax over all 2748 glyphs
  at that session's position; ensembles average log-probabilities.
* Honesty: variants were first compared on train reps 0,1 -> val rep 2 (smoke, sel1); fin1 then trained reps 0-2 -> rep 3 with fixed epochs. Combination weights are 2-fold
  cross-fitted over rows. Optimism that remains: the choice of `viewens` as the group to carry forward was made after seeing rep-3 group results (v42 alone, all, and the CPU
  ensembles give the same picture, so this is worth at most a few tenths of a pp); only sessions 1 and 4 have pipeline proxy likelihoods; sel1 curves were never read (429).

## Kernels (all private, heyyousum, internet off, no submissions) and GPU time
| kernel | purpose | GPU wall |
|---|---|---|
| siclink-enc-dec-smoke v1 / v2 | v1 failed in 44 s (autocast flag), v2 8 jobs | 1 + 10 min |
| siclink-enc-dec-sel1 | 21 variants, reps 0,1 -> 2 (results not yet read) | 24 min |
| siclink-enc-dec-fin1 | 36 models, reps 0-2 -> 3, the tables above | 49 min (2939 s) |
| siclink-enc-dec-t2a | Task-2-style proxy, 10 models, session 4 unseen | 17 min |
| siclink-enc-dec-final | REAL Task-3 scores: 24 models on reps 0-3, test/task3 rows -> C_final_{mouse}.npy, ids_final_{mouse}.npy | pushed 11:02, est. 40-50 min |
| siclink-enc-dec-big | capacity study (width x2, x4, deeper, longer), results.json only | pushed 11:03, est. 1.5 h |
Total so far about 1.7 h; with final and big about 4 h of the 6 h budget.
Kaggle note: kernels/push and kernels/status work; kernels/output (and list) have returned 429 since 06:24 UTC, so outputs are downloaded by the owner in the browser.

## Task 2 (decoder on an unseen session)
dec.py `hold` mode: sessions 1-3 only, session 4 z-scored with its own statistics, session parameters = mean of trained sessions, glyph position scanned label-free
(max mean max-log-posterior), 4-trial mean score. Kernel t2a is complete but unread. To evaluate: put H_t2all_{mouse}.npy under dl/NAME/ and run `python comb2.py NAME t2all`
(pipeline = exp_t2c/proxy_{mouse}_s4_gpu_2v.npz; baselines 0.519 / 0.210 Sinkhorn top-1).

## Chronological log
- 05:28 UTC pushed siclink-enc-dec-smoke v1 (8 jobs, 12 epochs, train reps 0,1 -> val rep 2).
- 06:1x smoke v1 failed after 44 s (autocast enabled= must be bool); fixed, pushed v2. Note: kernels/output endpoint is heavily rate limited (429 for ~40 min); poll sparingly.
- 06:14 smoke v2 complete (602 s). Findings (train reps 0,1 -> val rep 2, 12 ep, 1 seed): sign of the shift init is right (+: mice1 1.5-2.8% vs flipped 0.8-2.2%;
  theta stays at the init); plain MLP on 10-ms bins overfits after ~6 epochs (val NLL > chance by ep 9); multi-view + augmentation lifts mice1 to 2.6-4.5% top-1;
  transformer did not train in 12 epochs; reconstruction head alone 0.3-0.7% top-1.
- pushed siclink-enc-dec-sel1 (21 jobs, selection on val rep 2 only; repeat 3 untouched).
- 06:50 sel1 complete (about 24 min). Output endpoint rate limited again (shared with the other agent's fetches); waiting for results.json.
- comb.py checked on the smoke exports as a POSITIVE CONTROL only (decoder scored on repeat 2, pipeline on repeat 3 = two different trials, so not a valid
  result): combined top-1 rises 7.8 -> 10.5-12.7% (mice1), showing the combination code does pick up independent information when it exists.
- ~07:20 pushed siclink-enc-dec-fin1 before sel1 results could be read (rate limit): 36 jobs, train reps 0,1,2 -> test rep 3, exports sessions 1 and 4.
  Groups: augA (moderate aug, 3 seeds, 16 ep), augA2 (strong aug + dropout .5, 3 seeds, 30 ep), noaug (2 seeds, 10 ep), single views v5/v10/v25/v42 (2 seeds each, aug A),
  viewens (the 8 single-view models), lin (linear spike encoder + L2 score), mlpall, all. Choice between augA and augA2 is to be read from sel1 (val repeat 2), not from repeat 3.
- 08:21 fin1 complete (~55 min GPU). GPU so far: smoke 10 min + sel1 24 min + fin1 55 min = ~1.5 h. Waiting on the rate-limited output endpoint for sel1 and fin1 results (kernels are self-contained; rerun: ./slowfetch.sh NAME).
- 08:50 CPU fallback (dl/cpu1, logs/cpu1.log): ONE reduced-size model per mouse (aug A, 4 views, 5-ms base bins, 256 candidates, 16-ch glyph CNN, 14 ep), train reps 0-2 -> rep 3.
  decoder alone top-1 mice1 4.7/7.9/5.0/5.9 % (s1..s4), mice2 2.4/2.6/2.9/2.2 %.  comb.py (weights cross-fitted on halves):
  mice1 s1 pipeline 7.79% / NLL 5.674 (T-tuned) -> combined 8.15% / 5.487 ; s4 8.52% / 5.667 -> 9.10% / 5.351
  mice2 s1 4.29% / 6.106 -> 4.69% / 5.993 ; s4 3.28% / 6.378 -> 3.53% / 6.240.  (recon-head score adds nothing: all3 == combined.)
- 09:22 CPU fallback, 3-seed ensemble (dl/cpu1, logs/comb_cpu1.log), rep-3 test, weights cross-fitted on row halves; top-1 / NLL:
  | block | pipeline (T-tuned) | decoder alone | combined | Sinkhorn top-1 pipe -> comb |
  | mice1 s1 | 7.79% / 5.674 | 5.75% / 5.810 | 8.77% / 5.441 | 7.79 -> 9.17 |
  | mice1 s4 | 8.52% / 5.667 | 7.53% / 5.517 | 9.79% / 5.265 | 9.02 -> 10.41 |
  | mice2 s1 | 4.29% / 6.106 | 3.42% / 6.205 | 4.88% / 5.962 | 4.26 -> 5.06 |
  | mice2 s4 | 3.28% / 6.378 | 2.69% / 6.388 | 3.75% / 6.207 | 3.49 -> 3.89 |
  => first evidence that the decoder DOES add information (unlike the exp_gen MLP baseline: 0.4-1.4% alone, weight 0).
- dec.py extended with a Task-2-style mode (`hold`: unseen session, own z-score statistics, session-mean parameters, label-free position scan).
- 09:3x pushed siclink-enc-dec-t2a (Task-2-style proxy: 10 jobs, sessions 1-3 only, session 4 unseen).
- 10:08 output endpoint still 429 since 06:24 (3 h 45 min). fetchall.sh (nohup) probes every 5 min and fetches sel1, fin1, t2a in turn -> logs/fetchall.log. CPU fallback ablations running (logs/cpu2.log, cpu3.log).
- 11:02/11:03 pushed siclink-enc-dec-final (real Task-3 scores) and siclink-enc-dec-big (capacity arms); final started 11:25 after 23 min in the queue.
- Task-2 proxy result (coordinator's comb on owner-downloaded t2a files, Sinkhorn top-1): mice1 0.519 -> 0.549-0.552 (label-free position), 0.557-0.563 (known position);
  mice2 0.210 -> 0.212-0.226 depending on the position fit (one per-model fit ran to the grid edge), 0.232-0.238 with the known position.
- 11:38 built siclink-enc-dec-t2final (push refused: "Maximum batch GPU session count of 2 reached" while final and big run; autopush.sh pushes it when final ends): (1) session-4-blind proxy again with an ENSEMBLE-level position fit restricted to +-3 px around the mean training transform,
  Sinkhorn-balanced objective, coarse-to-fine (dec.py fit_group); (2) same family trained on all four sessions, scores test/task2 session 5 -> H5_{mouse}.npy [fit, mean transform],
  ids5_{mouse}.npy, Hp_{mouse}.npy [fit, mean, known] for the proxy, results.json. Local tiny smoke passed (shapes, both parts).
