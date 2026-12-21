# STREAM ENC2 report (dir /home/user/work/exp_enc2; no processes left running)

## Headline
1. **Per-session glyph position is real and large.** Train sessions sit 2-4 px apart (mice1) / up to 2.5 px (mice2), mice1 s1 is also
   ~15% smaller in scale; Task-1 blocks sit at yet another position than the train block of the same session; within a session
   the position does not drift. Session 5 (T2), label-free: about 1.5-1.75 px BELOW the mean train position for both mice
   (integer grid: (dy,dx) = (+2,0) for both; public write-up: (2,-1) and (2,0)). Details and tables: SHIFTS.md.
2. **Building a learned per-session shift+scale into the encoder is the biggest encoder gain so far**: held-out-char FEV
   mice1 .665 -> .765 (CNN alone; public claims .76), 340-way 4-trial identification .540 -> .690; mice2 .750 -> .787, .361 -> .421.
3. **T2-style decoding with shift-aware templates, no self-training**: honest held-out-session proxy mice1 s4 top-1 .323
   (exp_t2: .190 baseline, .303-.321 after self-training); real session 5 agreement with the yardstick .433 mice1 / .340 mice2
   (exp_t2 final .399-.427 / .292-.294).

## 5-fold held-out-char proxy (same folds as exp_enc; b5; 2 seeds x 30 epochs per fold for cnn2)
FEV / id4 = per-session 4-trial 340-way Hungarian / pooled-16 Hungarian / pooled-16 top-1
| encoder | mice1 | mice2 |
|---|---|---|
| exp_enc krr0 (baseline) | .577 / .511 / .979 / .870 | .647 / .289 / .804 / .676 |
| exp_enc cnn (2 seeds) | .665 / .540 / .994 / .938 | .750 / .361 / .917 / .804 |
| exp_enc stack | .701 / .592 / .996 / .945 | .789 / .371 / .934 / .798 |
| **cnn2** (this work, CNN alone) | **.765 / .690 / .999 / .965** | **.787 / .421 / .954 / .826** |
| cnn2 + calibration W (nested) | .717 / .694 / .995 / .965 | .783 / .407 / .941 / .815 |
| **stack2 = 0.8 cnn2 + 0.2 krr** | **.780 / .710 / 1.000 / .971** | **.812 / .436 / .971 / .844** |
| stack2 + calibration W | .773 / .703 / .998 / .968 | .805 / .425 / .961 / .839 |
w4: cnn2 .774/.679/.998/.968 (mice1), .790/.406/.933/.816 (mice2); stack2 .789/.696/.999/.968, .815/.419/.945/.842
(exp_enc stack w4: .714/.576/.995/.942, .793/.357/.912/.788). Full table incl. per-session columns: logs/assemble_p1.md.
Per-session id4 (b5, cnn2): mice1 .678 .774 .604 .705 (exp_enc cnn .493 .649 .394 .625) -> the "bad session" s3 is fixed.
One seed only (5 folds): cnn2 .748/.662 (mice1), .769/.401 (mice2) -> the second seed adds ~+.017 FEV.
Per-fold single-model FEV b5 (seed 0), mice1: .753 .753 .755 .699 .779; mice2: .776 .785 .748 .762 .772.
What the proxy excludes: the held-out fold's chars never enter the encoder; noise covariance from training-fold chars; z-score
statistics use all trials (label-free). Config choices (STN, DW, T1X) were made on fold 0 only (folds 1-4 untouched; they agree).
The 0.2 blend weight was fixed a priori (only value tried). Encoder training also used the T1 rows with exp_t1 labels (no train-char leak).

## Ablations (fold 0, single model, 30 epochs, b5: FEV / id4)
| variant | mice1 | mice2 |
|---|---|---|
| round-1-like, no transform (DW 3) | .644 / .517 | .738 / .347 |
| + shift+scale STN, transform lr = base lr (not converged) | .683 / .587 | .745 / .355 |
| + STN, transform lr x10 | .735 / .666 | .756 / .374 |
| full affine STN (6 params) | .725 / .649 | .753 / .365 |
| STN + delta-tie weight 3 -> 0.3 | .740 / .677 | .766 / .403 |
| + T1 rows as extra chars (train-session transform) | .745 / .696 | .767 / .411 |
| + T1 rows with their own block transform (= p1) | .753 / .699 | .776 / .416 |
| arch closer to recipe (64 ch, 7x7, 2 res blocks), STN, DW .3, no T1 rows | .733 / .654 | .783 / .394 |
* Lower delta-tie weight: small gain. Transductive T1 rows: +.013 / +.010 FEV, +.02 / +.013 id4 (single seed, fold 0 -> modest evidence).
* 64-ch/7x7 core: better for mice2 (+.017), slightly worse for mice1, 2x slower -> not used in production (CPU); worth it as extra seeds.
* Calibration W (exp_t1 per-unit nb x nb remix, nested cross-fit): the CNN is already calibrated (median slope of data on prediction
  1.03-1.04) so W only adds estimation noise: FEV -.048 (mice1), -.004 (mice2); id4 +.004 / -.014. Not recommended for cnn2.

## Task-2-style check of the shift (2748-way top-1, 4-trial rows, target z-scored on itself, plain argmax, no self-training)
Templates: A = shared readout at the label-free shift; B = A + G*mean_s(Y_s - Enc_s) (residual transfer); 0 = without shift.
| target | raw means | A0 | A | B0 | B | exp_t2 baseline -> final |
|---|---|---|---|---|---|---|
| mice1 s4, session-BLIND model (honest) | .047 | .235 | .280 | .273 | **.323** | .190 -> .303/.321 |
| mice2 s4, session-BLIND model (honest) | .017 | .095 | .097 | .121 | .119 | .100 -> .128/.134 |
| mice1 s1 / s2 / s3 / s4 (cross-fit chars, NOT session-blind: optimistic) | | .130/.226/.117/.253 | .206/.326/.225/.289 | .142/.272/.138/.297 | .224/.381/.249/.331 | s1 .087->.199, s2 .167->.314, s3 .080->.172 |
| mice2 s1 / s2 / s3 / s4 (same caveat) | | .093/.079/.154/.108 | .131/.100/.154/.108 | .110/.094/.188/.141 | .153/.125/.188/.141 | s1 .065->.108, s2 .059->.086, s3 .129->.177 |
| REAL session 5 mice1 (yardstick agreement, one run) | .084 | .278 | .377 | .360 | **.433** | .304 -> .399/.427 |
| REAL session 5 mice2 (yardstick, 1422 crisp rows) | .070 | .207 | .249 | .299 | **.340** | .234 -> .292/.294 |
Session-blind: model nos4 never used any session-4 response; the model-error variance h was taken from p1 cross-fitted predictions
of sessions 1-3 (a variance scale only). The yardstick was used for this single run (5 template variants x 2 mice reported as is).

## Failed / not done
* Diagonal-noise marginal likelihood for the label-free shift is wrong by 2-3 px on mice2 (s2, s4); the full-covariance version works.
* Full affine STN: no better than shift+scale. Calibration W: harmful for the CNN.
* NOT done (CPU): per-session mask deltas (code path MD exists, untested), >30 epochs, 64-ch production models, whitening ablation,
  b10 head, more than 2 seeds, input-level (exact) shifts instead of feature-map warps, session-blind models for sessions 1-3.
* T1 was not re-decoded with the new candidates (they are transductive w.r.t. exp_t1 labels, so agreement would be circular).

## Files: see README.md (pred_{mouse}.npz, s5_{mouse}.npz, s5in_{mouse}.npz, s4blind_{mouse}.npz, predict.py, SHIFTS.md, models/).

## Next steps
1. T2 stream: replace templates by  Enc_shared(c | session-5 transform) + G*mean_s(Y_s - Enc_s)  (keys s5_{fs}_fit / s5_{fs}_shift[5,3]
   and {fs}_cnn2_cf), then run the existing self-training / Sinkhorn on top; validate on s4blind_{mouse}.npz (honest).
   Add a self-trained session-5 readout slot inside the CNN (fine-tune th5, gain/bias, dW5 on Sinkhorn soft targets).
2. T3 stream: swap priors to {fs}_stack2_cf (FEV +.08 mice1, +.02 mice2 over exp_enc stack); per-session transforms are already inside.
3. T1: block transforms differ from the train session's (all 8 blocks ~1.7 px up); an honest re-decode needs models trained with T1X=0
   plus a label-free per-block shift (s5shift-style) -- exp_t1 is already at 98-99, so low priority.
4. Encoder: more seeds incl. the 64-ch core (mice2), 60+ epochs, input-level shifts, fit the transform per T3/T2 block jointly.
