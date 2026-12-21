# eb_pipeline/v2 — our own pipeline behind `out/submission_v2.zip`

CPU-only, closed-set identification for all three tasks (every answer is the crisp 64x64 binary glyph of an
identified character). Everything is regenerated from the raw competition files; no external predictions are used.
The only external material is the font (Source Han Sans SC Regular 2.005) and the Level-1 character list
(`eb_pipeline/level-1.txt`), both needed to render the 340 Task-1 candidate glyphs.

## How to run

```sh
DATA=/path/to/official CACHE=/path/to/cache WORK=/path/to/work FONT=/path/to/SourceHanSansSC-Regular.otf \
OUT=eb_pipeline/out/submission_v2.zip LIKE=eb_pipeline/out/kaggle_submission.zip THREADS=1 PAR=1 \
sh eb_pipeline/v2/run_all.sh
```

Every script takes the same path flags (`--data --cache --work --font --level1 --scorer --threads`) or the
environment variables `SICLINK_DATA / _CACHE / _WORK / _FONT / _LEVEL1 / _SCORER / _THREADS` (see `cfg.py`).
There are no absolute paths in the code. `--scorer` (the official baseline repo with `src/ocf`) is needed only for the
`--ocf` options of the proxies and for `ocf_utility.calibrate()`.

| Step | Script | Output (in WORK unless noted) | Time, 1 idle core |
|---|---|---|---|
| 0 | `prep.py` | CACHE: `train_/t1_/t2_/t3_{mouse}_{s}.npz` (5-ms counts), `dict340.npz` | ~3 min (dictionary render 1.5 min) |
| 1a | `enc_krr.py` | `enc/krr0_*`, `enc/krr_*`, `enc/Z_*`, `enc/C_*` | ~10 min |
| 1b | `enc_cnn.py --fold F --seed S --epochs E` (10 runs) | `enc/cnn_f{F}_s{S}.npz` | 10-20 min each (11-25 s/epoch) |
| 1c | `enc_assemble.py` | `pred_{mouse}.npz` | 1 min |
| 2 | `run_t1.py` | `t1_final.npz` (+ `t1/solve_*.pkl`) | ~20 min idle (8 models x 1.5-3 min); 12-19 min per model on a loaded machine |
| 3 | `run_t2.py real` | `t2_{mouse}.npz` | ~5 min idle; 7-9 min per mouse on a loaded machine (encoder build included) |
| 4 | `run_t3.py real` | `t3_{mouse}_{s}.npz` | ~5 min (25-30 s per block) |
| 5 | `write_submission.py --out X.zip [--like old.zip]` | zip + `X_validation.json` | 1 min |

Tasks 1 and 2 use only the Gabor kernel-ridge encoder; only Task 3 needs the CNN stack (`pred_{mouse}.npz`).
`np.linalg` is slow on some machines; the heavy factorizations go through torch where it was already the case in
the experiments (results are kept bit-compatible with the verified round-1 outputs, see "What was re-run").

Honest proxies (labels of the held-out part never enter any fitted quantity):

```sh
python run_t1.py --split-half v2:5          # Task 1 has no labels: 10-vs-10 trial split-half agreement
python run_t2.py proxy --sessions 4,1 --ocf 250   # leave-one-session-out, official scorer on 250 rows
python run_t3.py proxy --ocf 250            # hold out one repeat; read the WITHIN-FOLD numbers (see the caveat it prints)
python -I yardstick.py --sub X.zip --release DIR --cache CACHE --data DATA   # measurement only, external reference
```

## Files

| File | Content |
|---|---|
| `cfg.py` | paths / threads (env vars + common CLI flags) |
| `common.py` | features from the 5-ms cache, loaders, glyph banks, Gabor features, Sinkhorn, small numerics; reuses `eb_pipeline/run_pipeline.py` (`image_features`, `KRidge`, `enc_two_stage`, `render`, `RARE40`) |
| `prep.py` | raw files -> cache; exact font-rendered 340-candidate dictionary (asserts the renderer reproduces all 2748 train glyphs) |
| `enc_krr.py`, `enc_cnn.py`, `enc_assemble.py` | encoder: Gabor KRR (baseline + retuned), small CNN, 0.5/0.5 stack |
| `t1_lib.py`, `run_t1.py` | Task 1: calibration, joint residual model, softassign, ensemble |
| `t2_lib.py`, `run_t2.py` | Task 2: multitask-prior ridge encoder, EB templates, leave-one-trial-out self-training |
| `t3_lib.py`, `run_t3.py` | Task 3: per-unit block empirical-Bayes likelihood around the stack prior |
| `ocf_utility.py`, `decide.py` | OCF utility matrix (calibrated directional-energy IoU) and the decision rules (`hung`, `argmax`, `mbr`, `mbr_hung`) |
| `write_submission.py` | zip writer + validation against a known-good submission |
| `yardstick.py` | agreement with an external reference release (measurement only; run with `python -I`) |
| `run_all.sh` | the whole chain |

## Method

Features everywhere: spike counts from the 5-ms cache, `sqrt(count + 3/8)` (Anscombe) in bins over 40-250 ms,
z-scored per unit-bin per session. `b5` = 5 bins of ~42 ms (edges snapped to the 5-ms grid), `w4` = the v1 features
(`sqrt(count)` in 45-95/95-145/145-195/195-250 ms), `b10` = 10 bins of ~21 ms.

### Encoder (glyph -> response)
* `krr0`: v1 encoder (Gabor-energy bank, kernel ridge, two-stage per-session fit, penalties 5000/50000).
  `krr`: same with penalties 15000/150000 (`b10`: 40000/150000).
* `cnn`: one shared core for both mice (conv9x9 s2 - conv5x5 - avgpool - conv5x5 - conv3x3 - 1 residual block,
  48 channels at 16x16, BN+ELU); per-unit readout = 16x16 mask (L1) x rank-4 channel weights (+ per-session deltas
  tied by L2) x mixing to all 19 outputs (w4+b5+b10 heads jointly) with per-session gain/bias; MSE whitened by
  `(0.4 S + 0.6 diag S)^-1/2`; AdamW one-cycle, +-1 px shifts, 9-shift test-time average; 5 folds x seeds
  {0: 50 epochs, 1: 30 epochs}.
* `stack` = 0.5 cnn + 0.5 krr for the 2748 train chars (5-fold cross-fitted over characters) and
  0.5 cnn + 0.5 krr0 for the 340 candidates.

Held-out-character proxy (5 folds; FEV / 16-trial pooled Hungarian / top-1, `b5`): krr0 .577/.979/.870 and
.647/.804/.676 (mice1 / mice2) -> stack .701/.996/.945 and .789/.934/.798.

### Task 1 (`t1_lib.py`)
1. Templates for the 340 candidates from the Gabor KRR; cross-fitted residuals of the train char means.
2. **Calibration**: per unit an nb x nb temporal remix (ridge to identity) regressing actual train char means on
   cross-fitted predictions, fitted on train chars only (the raw KRR predictions are over-dispersed).
3. **Joint residual model** over the 4 blocks of a mouse: shared per-char residual (rank-20 + diagonal covariance),
   session-specific diagonal part, noise = shrunk within-group covariance of the block's own 20 trials.
4. **Softassign**: the 4 unknown permutations form a pairwise MRF; deterministic annealing with Sinkhorn
   (T 30 -> 0.5), cold and warm start, keep the higher joint objective, then hard coordinate ascent.
5. Ensemble: mean T=1 marginals of 8 models (calibrated nb = 5,7,4,3,10 with one affine recal round; uncalibrated
   nb = 5,3,4 with two), Hungarian per block.

### Task 2 (`t2_lib.py`)
Multitask-prior ridge encoder on 800 Gabor PCs -> scalar empirical-Bayes templates from sessions 1-4 -> 10 (mice1) /
5 (mice2) rounds of leave-one-trial-out self-training on the unlabeled session-5 trials (per-unit gain,
per-source-session deviation encoders, ridge delta) -> Gaussian likelihood -> argmax of the Sinkhorn posterior
(temperature 2 / 1).

### Task 3 (`t3_lib.py`, `decide.py`)
Mean log-likelihood of `w4` and `b5`: per-unit block empirical Bayes around the cross-fitted per-session stack prior
(shared and session-specific residual covariances, same-session vs other-session evidence), shrunk full noise
covariance. Decision `mbr_hung`: Sinkhorn posterior (T = 1.5), expected utility `P U^T` with `U` = calibrated OCF
surrogate, Hungarian on the expected utility.

## Verified numbers (round-1 streams, each checked by an independent verifier)

| Item | Number | What the proxy excludes |
|---|---|---|
| T1, 340 held-out train chars, 4 trials/block, Hungarian top-1 | baseline .29 / .21 -> calibrated .62 / .36 (mice1 / mice2) | encoder, calibration, covariances fitted without the held-out chars |
| T1 real, split-half agreement 10 vs 10 trials (calibrated nb=5, pooled) | .92 .98 .79 .97 / .58 .63 .59 .65 (v1 pipeline: .57-.79 / .21-.31) | label-free |
| T2 leave-session-out, Sinkhorn-argmax top-1, mice1 s1..s4 | .208 .330 .178 .321 (v1: .087 .167 .080 .190) | all fits use the 3 other sessions + unlabeled target trials; s2, s3 were never used for tuning |
| T2 same, mice2 s1..s4 | .108 .091 .186 .135 (v1: .065 .059 .129 .100) | same |
| T2 official OCF, 250 rows | mice1 s4 43.7, s1 37.7; mice2 s4 30.9, s1 26.7 (v1: 36.3, 26.2, 27.3, 24.6) | same |
| T3 hold-out-repeat, 2748-way, own cross-fitted prior, official OCF | +1.1 to +1.5 over v1 (v1: 18.8 / 20.0 / 17.3 / 17.3) | encoder refitted without the held-out repeat |
| T3 within-fold 550-way Hungarian accuracy | v1 8.8 / 6.5 % -> stack 12.5 / 8.5 % (mice1 s1 / mice2 s4) | each fold decoded alone, so no candidate's prior saw the held-out char |

Pitfall kept in the code comments: `pred_{mouse}.npz` is trained on all 4 repeats, so a 2748-way hold-out-repeat proxy
with it is contaminated (top-1 biased down, OCF biased up). Use the within-fold numbers.

## submission_v2.zip: validation and expected score

`out/submission_v2.zip` (written by `write_submission.py` from the verified round-1 outputs): 30,200 rows, ids and
row order identical to the accepted `kaggle_submission.zip`, every PNG 64x64 mode L with values {0,255} (ink = 255),
counts 2720 / 5496 / 21984. Rows changed vs the old file: Task 1 17.7 %, Task 2 72.3 %, Task 3 82.3 %.

Expected leaderboard score: **about 49 (plausible 47.5-51.5)**, against 42.19 for the previous submission.

| Cell | Proxy-based estimate | Range | Basis |
|---|---|---|---|
| T1 mice1 | 99.2 | 98.5-99.9 | 4 of 1360 rows differ from the external reference (itself ~98.8) |
| T1 mice2 | 98.2 | 96.8-99.0 | 24 of 1360 rows differ (old file: 457) |
| T2 mice1 | 40 | 34-46 | leave-session-out OCF 43.7 / 37.7, accuracy .18-.33 over the 4 folds |
| T2 mice2 | 28.5 | 26-31 | leave-session-out OCF 30.9 / 26.7 |
| T3 mice1 | 21.5 | 19.5-23.5 | v1 proxy 18.8 / 20.0 plus the verified +1.5 to +3 |
| T3 mice2 | 19.5 | 18-21 | v1 proxy 17.3 plus the verified +1.5 to +3 |
| Mean | 51.2 | | |

The proxy mean is optimistic. For the old file the same kind of proxies predicted 91 cell points for the four
T2/T3 cells, while its leaderboard score (42.19 x 6 = 253) minus its Task-1 cells (about 173, measured against the
external reference with the official scorer) leaves about 80. Carrying that 11-point shortfall over gives
(306.9 - 11) / 6 = 49.3; adding the expected per-cell gains to 42.19 gives the same (T1 +24.5, T2 +9 and +3,
T3 +2 and +2 cell points -> +6.8).

Agreement with the public 59.31 release on its crisp rows (yardstick only): T1 .997 / .982, T2 .427 / .294,
T3 .319 / .389 (old file: .988 / .664, .300 / .203, .187 / .227).

## What was re-run from this directory (smoke tests)

See `SMOKE_TESTS.md`.
