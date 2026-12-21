# exp_gpu: Kaggle-GPU production of the exp_enc2 position-aware CNN encoder (STREAM GPU)  -- numbers: results.md

Model = exp_enc2/cnn2.Enc, recipe p1 unchanged (per-session shift+log-scale transformer of the 16x16 feature map, DW 0.3, the 340 Task-1
chars x 4 sessions as extra rows with exp_t1/t1_final block labels (weight 2) and their own block transforms, whitened MSE, AdamW 3e-3
one-cycle, batch 64, +-1 px shift aug, 9-shift TTA). Only changes: more epochs / seeds and two cores:
  a48 = ARCH a, 48 ch, 120 epochs      b64 = ARCH b, 64 ch, 60 epochs   (epochs picked on held-out folds 0,1 on GPU, see results.md)
Ensembles ("all" group = plain mean over all models of both cores):
  cross-fitted  : 5 folds (exp_enc folds) x 4 seeds x 2 cores = 40 models (8 per held-out char)
  in-sample     : 10 seeds x 2 cores = 20 all-char models
  session-4-blind (nos4): 4 seeds x 2 cores = 8 models      repeat-3-blind (rep3): 4 seeds x 2 cores = 8 models
Conventions identical to exp_enc / exp_enc2: arrays [4 sessions, n, D], D = units*nbins, index unit*nb+bin (mice1 134 units, mice2 78;
b5: 5 bins, w4: 4 bins), z-space of that session's train trials. Features computed in the kernel from the raw competition files are
bit-identical to the local cache (32/32 checksums; Z slices max diff 0.0).

## Deliverables (this directory)
* `pred_{mouse}.npz`  CROSS-FITTED, same keys as exp_enc2/pred (`folds`, `{fs}_mu`, `{fs}_sd`, `{fs}_edges`, `{fs}_offset`, `models`, `th_sessions`):
  - `{fs}_cnn2_cf` [4,2748,D] f32: held-out-char prediction (mean of the 8 models that did not see the char), each session readout at
    its own learned transform.  `{fs}_cnn2_cf_a48`, `{fs}_cnn2_cf_b64` (f16): per-core means (4 models each).
  - `{fs}_cnn2_cand` [4,340,D]: T1 candidates under the TRAIN-session transform (mean of 40 models);
    `{fs}_cnn2_candT1` [4,340,D]: under each T1 block's own transform + block bias.  WARNING as exp_enc2: all models were trained on the
    T1 rows with exp_t1 labels -> cand/candT1 are in-sample (transductive) for T1.
  - `{fs}_stack2_cf` = 0.9 cnn2 + 0.1 exp_enc krr_cf, `{fs}_stack2_cand` = 0.9 cnn2 + 0.1 krr0_cand (`blend_krr` = 0.1; the krr blend
    no longer helps on the proxy, see results.md -- prefer plain `cnn2_cf`).
* `s5_{mouse}.npz`  session-5 (Task 2) grid, CROSS-FITTED over chars, keys as exp_enc2/s5:
  - `s5_{fs}_shift` f16 [dy+3, dx+3, 5, 2748, D]: integer glyph displacement dy (DOWN), dx (RIGHT) in -3..3 relative to the mean
    session transform; log-scale offset = `delta_fit[2]` (`grid_scale`); axis 2 = readouts of sessions 1..4 and (index 4) the shared
    session-average readout, all under the same transform.  Same sign convention as exp_enc2 (verified: cell-by-cell correlation
    with exp_enc2/s5 peaks at the same cell, 0.95-0.96).
  - `s5_{fs}_fit` [5,2748,D] at the label-free session-5 fit `delta_fit` = (dx, dy, logscale): mice1 (+0.50,+1.50,0.00),
    mice2 (-1.50,+2.00,+0.02)   [exp_enc2: (+0.25,+1.50,+0.02) / (-0.50,+1.75,+0.02)];  `s5_{fs}_zero` [5,2748,D] at the mean transform.
  - `slope_b5`, `herr_b5` (per-dim calibration slope / model-error variance used by the fit), `th_sessions` [4,3].
* `in_{mouse}.npz`  IN-SAMPLE all-char ensemble (20 models): `{fs}_in` [4,2748,D] f32 (session readout s at its own transform; Task-3
  templates), `{fs}_in_a48`, `{fs}_in_b64` (f16 per-core means of 10 seeds), `{fs}_cand`, `{fs}_candT1` [4,340,D], `models`, `nmodels`.
  In-sample: partly memorises the 4-trial means (fit FEV > 1).
* `s5in_{mouse}.npz`  session-5 grid of the in-sample ensemble, layout of exp_enc2/s5in and exp_enc3/s5in:
  `{fs}_shift` f16 [7,7,5,2748,D] ([dy+3, dx+3, readout], dy down, dx right, rel. to the mean session transform, LOG-SCALE 0 as in
  exp_enc3), `{fs}_fit` [5,2748,D] at `delta_fit` (mice1 (+0.25,+1.625,+0.02), mice2 (-1.25,+1.75,+0.06); label-free full-covariance
  marginal-likelihood fit with the shared readout, start = exp_enc2 fit), `{fs}_zero` [5,2748,D], `{fs}_own` [4,2748,D] (= in_ `{fs}_in`),
  `th_sessions`, `th_mean_active`, `active_sessions`, `delta_doc`, `grid_scale`.  No s5slot keys (those are exp_enc3/slot.py products).
* `s4blind_{mouse}.npz`  same keys as s5in minus fit, from the 8 models that NEVER saw session-4 responses (train rows and T1 block of
  session 4 excluded). Honest held-out-session proxy for T2 pipelines (target = train session 4). `active_sessions` = [0,1,2];
  readout index 3 is untrained and stored as zeros; shared (index 4) = mean of sessions 1-3; grid relative to the mean transform of
  sessions 1-3, log-scale 0. Compressed npz.
* `rep3blind_{mouse}.npz`  `{fs}_in` [4,2748,D] (+ `_a48`, `_b64`): as in_ but from 8 models trained without repeat index 3
  (Z[:, :, 3] of exp_enc/zc = 4th trial in cache order, exp_t3b/lib.py definition) of every char in every session.
  `horep_fev_b5` [4]. z-score statistics and the loss-whitening covariance still include repeat 3 (second-order only), as exp_enc3.
* `in_seeds_{mouse}.npz`  per-seed in-sample predictions: `models` [20], `{fs}_in_seeds` f16 [20,4,2748,D] (axis 0 in `models` order: 10 a48
  seeds then 10 b64 seeds; mean over axis 0 == `{fs}_in` to 2e-3). Written by seeds.py (17 min CPU).
* Models: `dl/siclink-enc-{cf,all,blind}/models/{kind}_{core}_f{fold}_s{seed}.pt` (kind cf|all|nos4|rep3; fold -1 = all chars), loadable
  with `klib.load_net(tag, dev)` after `os.environ['SIC_WORK'] = dl/KERNEL/`; `dl/*/results.json` per-model curves, `dl/*/kernel.log`.

## Kaggle kernels (all PRIVATE script kernels of heyyousum, GPU T4 x2, no internet, no submissions)
siclink-enc-smoke (2 versions; v1 failed on an assert in the export, v2 ok), -val, -val2 (epoch selection), -cf, -all, -blind.
Total GPU session time about 3.2 h (wall: 55 s + 1013 s + 841 s + 4072 s + 2825 s + 1940 s, plus start-up and the failed smoke v1).

## Code
* `klib.py`  the whole pipeline in one file (prep from raw files -> 5-ms cache -> z-scored b5/w4 features, noise covariances, T1 rows;
  Enc; train; ensemble export; label-free session-5 fit). Runs unchanged on CPU: `python gen.py NAME local` + `python klib.py main config.json`.
* `gen.py NAME [push|local]`  builds `build/NAME.py` (klib + embedded label arrays `emb.npz` + job config, base64) and the push JSON.
* `fetch.py NAME`  downloads outputs + log to `dl/NAME/`.  NOTE: the group export files `dl/*/{kind}_{all,a48,b64}_{mouse}.npz` of the cf and
  all kernels were deleted locally after assembling (disk); `python fetch.py siclink-enc-cf` etc. restores them (needed to rerun assemble.py).
* `assemble.py [check]`  pred_/in_/rep3blind_ files from the kernel exports + validation of every deliverable.
* `lgrid.py KERNEL KIND GROUP PREFIX [0|fit]`  7x7 shift grids built locally on CPU from the downloaded GPU models (the grids are too
  large for kernel output); verified against kernel-side exports of the centre and of cell [dy=+2, dx=-1] (max |diff| <= 0.002 = f16).
  Commands used: `lgrid.py siclink-enc-cf cf all s5 fit`, `DISK=mice1:b5 lgrid.py siclink-enc-all all all s5in 0`,
  `SEQ=1 lgrid.py siclink-enc-blind nos4 all s4blind 0` (they read the kernel group export of that kernel -> fetch.py first if deleted).
* `seeds.py`  per-seed in-sample predictions.  `evalcf.py`  5-fold held-out-char proxy table (exp_enc2/assemble.py code).
  `hv.py` / `hv4.py`  repeat-3-blind / session-4-blind honest validation (logs/hv_rep3.md, logs/hv_s4blind.md).
* `prep/`  local copy of the kernel prep (Z_*, C_* are symlinks to the identical exp_enc/zc files).
