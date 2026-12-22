# exp_t2c results — Task 2 (session 5, 2748 seen chars x 4 trials), streams T2C + T2D

## Recommendation
Submit `exp_t2c/t2gpu_{mice1,mice2}.npz`, key `assign` (= `assign_sinkhorn_argmax`, Sinkhorn posterior at T = 1.5; column = train char index,
rows in the order of `ids` / `sample_ids` = `test_task2_pic{id}`). Fallback: `exp_t2c/t2_{mouse}.npz` (ens3, same keys).
Keys of t2gpu: ids, sample_ids, LL [2748,2748] f32, LL_init, assign, assign_sinkhorn_argmax, assign_mbr, assign_mbr_hung, assign_hungarian,
maxP, temperature (1.5), decision ("argmax"), delta / deltas (dx, dy, log-scale per view), models (12), view_files.

## Clean proxy (target = train session 4, rows shuffled; encoders that never saw session-4 responses; 3 source sessions)
Two-view (b5 + w4) LL mean after leave-one-trial-out self-training. OCF = official scorer on 800 rows (seed 7), +- = s.e.m.
| mouse | encoders | raw top-1 | Sinkhorn-argmax T1.5 | NLL T1.5 | OCF800 argmax@1.5 | OCF800 mbr@1.5 | OCF800 Hungarian |
|---|---|---|---|---|---|---|---|
| mice1 | ens3 (3 CPU models) | 0.436 | 0.464 | 2.361 | 59.58 +-1.41 | 59.33 | 57.09 |
| mice1 | GPU (8 nos4 models) | 0.492 | 0.519 | 2.046 | 61.57 +-1.40 | 61.59 | 61.96 |
| mice1 | 0.75 GPU + 0.25 ens3 (LL) | - | 0.515 | 2.062 | not scored | | |
| mice1 | 0.5 GPU + 0.5 ens3 (LL) | - | 0.507 | 2.116 | not scored | | |
| mice2 | ens3 | 0.171 | 0.179 | 4.201 | 33.81 +-1.18 | 34.20 | 32.84 |
| mice2 | GPU | 0.201 | 0.210 | 3.975 | 37.16 +-1.24 | 37.12 | 35.55 |
| mice2 | 0.75 GPU + 0.25 ens3 (LL) | - | 0.208 | 3.988 | not scored | | |
| mice2 | 0.5 GPU + 0.5 ens3 (LL) | - | 0.206 | 4.030 | not scored | | |
Per view, GPU: mice1 b5 0.473 raw / 0.493 Sinkhorn, w4 0.463 / 0.497; mice2 b5 0.189 / 0.193, w4 0.170 / 0.181. Before self-training
(two-view): mice1 0.450 / 0.503, mice2 0.170 / 0.199.
* Blending the ens3 LL into the GPU LL does not help on either mouse -> GPU alone.
* Shift-aware ridge of exp_t2b in the encoder blend (b5 view), weight 0 / 0.1 / 0.2, two-view Sinkhorn@1.5: mice1 0.516 / 0.519 / 0.519,
  mice2 0.211 / 0.210 / 0.210 (NLL within 0.01) -> no effect; kept at 0.2 (the recipe default).
* Temperature: NLL-best T = 1.5 on both mice (mice1 2.328 / 2.046 / 2.062 / 2.194 at T 1 / 1.5 / 2 / 2.5; mice2 4.284 / 3.975 / 4.055 / 4.240); mean maxP - accuracy at T 1.5: mice1 +0.010, mice2 -0.006 (well calibrated).
* Decision rule: Sinkhorn-argmax, MBR and Hungarian are within 0.4 OCF of each other on mice1 (61.6 / 61.6 / 62.0) and argmax ~ MBR > Hungarian
  on mice2 (37.2 / 37.1 / 35.6); mbr_hung is never best. Sinkhorn-argmax at T 1.5 chosen for both (highest accuracy, no rule beats it beyond noise).

## Positions
* Proxy mice1 session 4: label-free fit (dx, dy, log-scale) = (+2.5, -0.25, +0.04). The fit recomputes predictions from the models at any
  transform (integer search +-4 px, then 0.5 / 0.25 px refinement), so the +-3 px limit of the exp_gpu grids does not apply; the optimum is interior.
* Proxy mice2 session 4: (-1.0, +1.25, -0.04) (ens3 had found dx -0.25). Forced dx -1.75 / -1.0 (fit) / -0.25, two-view Sinkhorn@1.5:
  0.203 / 0.210 / 0.211; mean of the three positions' LLs 0.213. A 0.75 px dx error costs <= 0.8 pp, and averaging positions is not worth it.
* Real session 5 (GPU, both views): mice1 (+0.5, +1.5, 0.0) [ens3: (0.0 / -0.25, +1.75, +0.04); exp_gpu: (+0.25, +1.625, +0.02)];
  mice2 (-1.0, +2.0, +0.04) [ens3: (-1.0, +1.75, +0.04); exp_gpu: (-1.25, +1.75, +0.06)].
  mice2 marginal-likelihood profile around the fit (total nats over 2748 rows, first 4 models): dx -0.5: -13, -0.25: -4, +0.25: -6, +0.5: -28,
  -1.0: -63, +1.0: -123; dy -0.25: -1.5, +0.25: -9, +-0.5: -18 / -31; log-scale +-0.02: -0.3 / -27. The peak is at dx about -1.0..-1.25.

## Real session 5 (t2gpu files)
| mouse | delta | mean maxP (T 1.5) | unique glyphs (argmax) | argmax == mbr | argmax == Hungarian | agreement with ens3 t2 | agreement with exp_t2b t2 |
|---|---|---|---|---|---|---|---|
| mice1 | (+0.5, +1.5, 0.0) | 0.564 | 2387 | 0.949 | 0.818 | 0.767 | 0.606 |
| mice2 | (-1.0, +2.0, +0.04) | 0.235 | 2032 | 0.818 | 0.657 | 0.627 | 0.404 |
Yardstick (measurement only, one per file, public release crisp Task-2 rows): t2gpu mice1 0.598 (2748 rows), mice2 0.454 (1422 rows);
ens3 t2 mice1 0.557, mice2 0.411.

## Expected session-5 OCF
* mice1: proxy 61.6 +-1.4 at accuracy 0.519. The real run has higher confidence (mean maxP 0.564 vs 0.529 on the proxy, 4 source sessions and
  12 models instead of 3 and 8); if the calibration transfers, accuracy ~0.55 and OCF ~64 (wrong rows score ~20). Expected 62, range 58-66.
* mice2: proxy 37.2 +-1.2 at accuracy 0.210; real mean maxP 0.235 vs 0.204 -> accuracy ~0.24, OCF ~39.5. Expected 38, range 34-41.
These are estimates, not measurements: the upper ends rest on the label-free confidence being as well calibrated on session 5 as on session 4.

## What is and is not clean
* Clean: the proxy numbers (encoders, ridge products, transform fit and self-training never saw session-4 labels; rows shuffled; truth used only for scoring).
* Chosen on the proxy (session 4 of the same mice, so mildly optimistic): temperature 1.5, decision rule, views, self-training settings (from T2C).
* In-sample by design: the real-run encoders are trained on all 2748 chars of sessions 1-4 (legitimate, Task-2 chars are seen chars).
* The public release was used only for the four agreement numbers above.

## Not done
* Per-trial gain and session-4 residual-covariance transfer (item 5) were not attempted. T2C's e4 had already found position / time-specific
  residual transfer to be neutral for ens3.
* The official scorer was run on the GPU and ens3 two-view proxies only (800 rows each); blends were compared by accuracy / NLL.

## Earlier T2C experiments
See log.md (e1-e4: templates, residual weight, self-training variants, cross-fitted vs in-sample, residual transfer, transform check).
