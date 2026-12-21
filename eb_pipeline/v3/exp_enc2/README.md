# exp_enc2: shift-aware CNN encoder (STREAM ENC2)

Read SHIFTS.md first (per-session glyph position findings). All numbers: results.md.

## Model (cnn2.py, config "p1")
Round-1 CPU-shrunk core (conv9x9 s2 16 - conv5x5 32 - avgpool - conv5x5 48 - conv3x3 48 - 1 res block, BN+ELU, 48 ch @16x16),
one core for both mice, heads w4 + b5 (9 outputs/unit), per-unit readout = 16x16 mask (L1 1e-3) x rank-4 channel weights
(+ per-session deltas, L2 weight 0.3) x per-unit temporal mixing, per-session gain/bias, whitened MSE (0.4 S + 0.6 diag S).
NEW: (1) per-(mouse,session) spatial transformer of the 16x16 feature map: shift (dx,dy px) + log-scale, learned (lr x10);
(2) the 340 Task-1 characters x 4 sessions as extra training items (labels exp_t1/t1_final.npz block_assign, weight 2), each
T1 block with its OWN transform offset th1 and bias b1; (3) delta-tie weight 3 -> 0.3.
AdamW 3e-3 one-cycle, 30 epochs, batch 64, +-1 px shift aug, 9-shift TTA. 2 seeds x 5 folds (+1 all-char model, +1 session-4-blind).
Run: `NT=1 ARCH=a CH=48 STN=1 TLR=10 DW=0.3 T1X=2 python cnn2.py FOLD SEED 30 p1` (FOLD -1 = all chars; SKIP=3 = never use session 4).

## Deliverables
* `pred_{mice1,mice2}.npz` (same conventions as exp_enc/pred: [4 sessions, n, D], D = units*nbins, index unit*nb+bin, z-space of that
  session's train trials; `folds`, `{fs}_mu`, `{fs}_sd`, `{fs}_edges`, `{fs}_offset`), fs in {b5, w4}:
  - `{fs}_cnn2_cf`   [4,2748,D] cross-fitted over chars (mean of 2 seeds), each session readout with its own transform
  - `{fs}_stack2_cf` = 0.8 cnn2 + 0.2 exp_enc krr (RECOMMENDED for seen-char priors), `{fs}_stack2_cand` = 0.8 cnn2 + 0.2 krr0
  - `{fs}_cnn2_cand` [4,340,D] T1 candidates under the TRAIN-session transform (mean of 11 models)
  - `{fs}_cnn2_candT1` [4,340,D] candidates under each T1 block's own transform + block bias.
    WARNING: all p1 models were trained on the T1 rows with exp_t1 labels -> cand/candT1 are IN-SAMPLE for T1 (transductive);
    do not use them to validate T1 and do not treat agreement with exp_t1 as independent evidence.
  - `{fs}_cnn2cal_cf/_cand`, `{fs}_stack2cal_cf`: per-unit nb x nb temporal remix (exp_t1 calib); NOT recommended (see results.md).
* `s5_{mouse}.npz` session-5 (Task 2) predictions for the 2748 train glyphs, CROSS-FITTED over chars (2 seeds):
  - `s5_{fs}_shift` float16 [dy+3, dx+3, 5, 2748, D]: integer glyph displacement dy (down), dx (right) in -3..3 relative to the mean
    session transform (scale = fitted, +0.02); axis 2 = readouts of sessions 1..4 and (index 4) the shared session-average readout,
    all evaluated under the same transform.
  - `s5_{fs}_fit` [5,2748,D] at the label-free fitted transform `delta_fit` (dx,dy,logscale): mice1 (+0.25,+1.50,+0.02), mice2 (-0.50,+1.75,+0.02)
  - `s5_{fs}_zero` [5,2748,D] at the mean transform (no shift).
* `s5in_{mouse}.npz`: same grid from the all-char model p1_f-1_s0 (chars IN-SAMPLE, sessions 1-4): `{fs}_shift` [7,7,5,2748,D],
  `{fs}_own` [4,2748,D] (each session readout with its own transform). In-sample predictions partly memorise char-specific responses.
* `s4blind_{mouse}.npz`: same from model nos4 that never saw session 4 (honest held-out-session proxy for T2 pipelines; target = train
  session 4). Readout index 3 is untrained -> ignore; shared = mean of sessions 1-3. `active_sessions`.
* `predict.py`: `load_models(*files)`, `predict_images(nets, imgs, dy, dx)` (input roll, own transforms, [5,n,D]),
  `predict_grid`, `predict_common(nets, imgs, delta=[dx,dy,logscale])` (session-5 mode for arbitrary images).
  Models: `models/p1_f{0..4}_s{0,1}.pt`, `models/p1_f-1_s0.pt`, `models/nos4_f-1_s0.pt` (+ ablation models of fold 0).
* Scripts: shiftscan.py (labeled shift scan), s5shift.py / mks5.py (label-free shift / transform fit + s5 files), assemble.py (pred files +
  proxy table), s4blind.py (session-blind proxy + in-sample grids), t2check.py (T2-style proxy / yardstick), chunkshift.py, evalcf.py.
* raw/{tag}_f{fold}_s{seed}.npz raw per-model predictions; logs/.
