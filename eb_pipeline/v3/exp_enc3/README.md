# exp_enc3: production in-sample encoders (STREAM ENC3)  -- see results.md for numbers
Model = exp_enc2/cnn2.Enc (position-aware CNN, per-session shift+scale, DW 0.3, T1 rows as extra chars with own block transforms),
trained on ALL 2748 chars (no held-out fold), 45 epochs one-cycle, by cnn3.py. Two cores: a48 (ARCH=a CH=48) and b64 (ARCH=b CH=64).
Conventions as exp_enc/exp_enc2: D = units*nbins (index unit*nb+bin), z-space of that session's train trials, fs in {b5, w4}.

## Files (each records `models` / `nmodels` = which seeds it holds; files are rewritten as seeds accumulate)
* `in_{mouse}.npz`      `{fs}_in` [4,2748,D] f32: seed-averaged IN-SAMPLE prediction of the 2748 train glyphs, session readout s at its own
                         learned transform (Task-3 templates). In-sample: partly memorises the 4-trial means it was trained on.
* `s5in_{mouse}.npz`    (Task-2 templates, same layout as exp_enc2/s5in)
    `{fs}_shift` [7,7,5,2748,D] f16, index [dy+3, dx+3, readout]: integer glyph displacement dy (down), dx (right) relative to the mean
                 session transform, log-scale 0; readout 0..3 = sessions 1..4, 4 = shared (session-average) readout, all under ONE transform
    `{fs}_fit`   [5,2748,D] at the label-free session-5 transform `delta_fit` (dx, dy, logscale rel. to the mean session transform),
                 refitted with this ensemble's shared readout (full-covariance marginal likelihood, start = exp_enc2 fit)
    `{fs}_own`   [4,2748,D] (= in_{mouse} `{fs}_in`), `th_sessions` [4,3] mean learned transforms, `active_sessions`
    `s5slot_{fs}` [2748,D] self-trained session-5 readout slot (slot.py; all 4 trials), `s5slot_{fs}_init` (gap-weighted init, round 0),
                 `s5slot_{fs}_loto` [4,2748,D]: slot trained WITHOUT trial j of every session-5 row (score trial j with index j to avoid
                 self-confirmation). Space: session-5 rows z-scored on the block itself (as all T2 pipelines do).
* `rep3blind_{mouse}.npz` `{fs}_in` [4,2748,D]: same as in_ but from models that never saw repeat index 3 (4th trial in cache order =
                 Z[:, :, 3] of exp_enc/zc, same definition as exp_t3b) of any char in any session. Honest hold-out-repeat-3 proxy input.
                 (z-score mean/sd and the loss-whitening noise covariance still include repeat 3: second-order statistics only.)
* `s4blind_{mouse}.npz`  session-4-blind model of THIS recipe (nos4_a48_s0, 45 epochs; never saw a session-4 response). Same keys as s5in minus slot;
                 `{fs}_fit`/`delta_fit` = label-free fit on session-4 rows rel. to the mean transform of sessions 1-3. Readout index 3 is untrained.
* `s5slot_{mouse}.npz`   the s5slot_* keys of s5in alone (small file).
* models/{kind}_{core}_s{seed}.pt (kind all|rep3|nos4; all_a48_s100 = copy of exp_enc2 p1_f-1_s0, 30 epochs), raw/*.npz per-model in-sample
  predictions `{mouse}_{fs}_in` + `curve` [epochs, 2] (total loss, train-char loss), logs/.
## Code
cnn3.py (trainer; env REPX=r repeat-blind, SKIP=s session-blind), lib3.py (load, corefeat, readout_common, fit_delta, grid_files),
mk3.py all|nos4|rep3 (assemble deliverables), slot.py fake|real MOUSE (session-5 slot self-training + honest LOTO validation),
genraw.py (import an external model as a seed), qlane.sh (job queue).

## State (final)
in_/s5in_/s5slot_: 5 models (all_a48_s0, all_a48_s2, all_a48_s100, all_b64_s0, all_b64_s1). rep3blind_: 2 (a48, b64). s4blind_: 1 (a48).
Slot setting: LAM=1 PTEMP=1 ROUNDS=1. Honest slot gain is marginal; prefer `{fs}_fit[4]` or `s5slot_{fs}_init` (see results.md).
mk3.py env: ONLY=mouse, FIXD=dx,dy,ls (skip fit), START=dx,dy,ls, NOHALF=1. addfit.py adds the fit keys to s4blind. ys.py = one-off yardstick (python -I).
