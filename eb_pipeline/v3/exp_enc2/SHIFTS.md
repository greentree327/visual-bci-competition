# Per-session glyph shift findings (STREAM ENC2) -- PRELIMINARY v2, will be refined (session 5 pending)

Convention: (dy, dx) = the canonical 64x64 glyph must be displaced dy px DOWN and dx px RIGHT (np.roll(img,(dy,dx),(1,2)))
for the session-average ("shared") CNN readout to best explain that block's responses. Gauge: relative to the mean position of
train sessions 1-4. Honest: fold-0 held-out chars (550), encoder never saw them; T1: 340 unseen candidates, labels = exp_t1.
Model: a48base (round-1-like CNN, no session transform), b5 features, centred FEV, parabola sub-pixel refinement. Scan range +-3.

YES, SHIFTS ARE REAL AND LARGE (2-3 px), they differ per session AND the Task-1 block of a session sits at a different
position from the train block of the same session index.

| block | mice1 (dy,dx) | FEV best / at 0 | mice2 (dy,dx) | FEV best / at 0 |
|---|---|---|---|---|
| train s1 | (+0.1,-2.4) | .552/.526 | (-1.8,+0.2) | .781/.761 |
| train s2 | (+1.2,-1.1) | .684/.664 | (+2.1,-0.2) | .720/.695 |
| train s3 | (-2.1,+2.1) | .660/.605 | (-0.3,+0.1) | .791/.791 |
| train s4 | (-0.3,+0.7) | .762/.759 | (+0.4,+0.2) | .710/.710 |
| T1 s1 | (-1.2,-0.7) | .562/.537 | (<=-3,+1.5) | .542/.495 |
| T1 s2 | (+0.3,-1.1) | .548/.540 | (+0.9,+0.5) | .684/.679 |
| T1 s3 | (<=-3,+1.1) | .533/.406 | (-2.4,+0.9) | .649/.615 |
| T1 s4 | (-2.1,+1.9) | .584/.534 | (+0.1,+1.3) | .565/.557 |

The preferred shift depends on the DATA block, not on which session readout is used (all 4 readouts + shared agree within 0.3 px).
A learnable per-(mouse,session) shift+scale of the readout (STN) lifts held-out FEV mice1 .644 -> .683 and 4-trial 340-way id
.517 -> .587 (fold 0, 30 epochs) even though it had only converged to ~1/3 of these shifts.
Session 5 (T2), per-repeat drift within a session, and a wider scan range: in progress.
Full log: logs/scan_a48base_f0.log

## v2 update: learnable per-(mouse,session) shift+scale in the encoder (STN on the 16x16 feature map, cnn2.py STN=1 TLR=10)
Learned transform, fold 0, 30 epochs (dx right, dy down in px; log-scale; gauge arbitrary -> compare sessions within a mouse):
| | mice1 dx,dy,logscale | mice2 dx,dy,logscale |
|---|---|---|
| s1 | -2.70, +0.15, -0.25 | +0.72, -1.97, -0.17 |
| s2 | -0.91, +1.66, -0.15 | -0.96, +2.44, -0.10 |
| s3 | +2.51, -2.05, -0.07 | +0.34, -0.41, -0.13 |
| s4 | +1.28, +0.33, -0.09 | -0.34, +0.32, -0.13 |
(agrees with the scan table above; additionally mice1 s1 glyph looks ~15% smaller than s3/s4.)
Held-out-char (fold 0) gain of building it into the encoder, single model 30 epochs, b5:
| model | mice1 FEV [s1..s4] | mice1 id4 (340-way, 4 trials) | mice2 FEV | mice2 id4 |
|---|---|---|---|---|
| no transform | .644 [.552 .662 .610 .753] | .517 [.462 .662 .347 .597] | .738 | .347 |
| shift+scale  | .735 [.691 .731 .734 .784] | .666 [.653 .779 .591 .641] | .756 | .374 |
| full affine  | .725 | .649 | .753 | .365 |
Within a train session the shift does not drift with row index (6 chunks agree within ~0.5 px; chunkshift.py).

## v3: SESSION 5 (Task 2), label-free  (s5shift.py, logs/s5shift_stnL_full.log)
Method: marginal likelihood mean_i logsumexp_c log N(x_i; b*T_c(shift), C/4 + diag(h)) over all 2748 candidates, x_i = 4-trial row means
z-scored on the block itself, T = SHARED readout (session-average transform) of the STN model at integer input shifts -4..4,
C = 0.5-shrunk within-row noise cov of the block itself, slope b and model error h calibrated on train sessions (held-out chars).
The DIAGONAL-noise version is NOT reliable for mice2 (wrong by 2-3 px on train s2/s4); the full-covariance version recovers the
labeled answer on all 8 train sessions treated as unlabeled:

| block (gauge: shared readout of model a48stnL) | mice1 label-free | mice1 labeled | mice2 label-free | mice2 labeled |
|---|---|---|---|---|
| train s1 | (+0.9,-4.0) | (+0.9,-4.0) | (-2.7,+0.5) | (-2.6,+0.4) |
| train s2 | (+1.9,-1.1) | (+2.1,-1.5) | (+2.1,-0.5) | (+2.6,-0.5) |
| train s3 | (-2.5,+3.1) | (-2.4,+3.1) | (-0.7,+0.3) | (-0.7,+0.2) |
| train s4 | (-0.2,+1.7) | (-0.2,+1.5) | (+0.4,-0.0) | (+0.3,+0.0) |
| **SESSION 5** | **(+1.55,-0.15)** halves (1.55,-0.13)/(1.55,-0.16) | n/a | **(+1.4,-0.2)** halves (1.3,0.0)/(1.5,-0.4) | n/a |

(dy down, dx right; these numbers are in the gauge of the STN model's shared readout = mean session transform, so they are larger
than the v1 table, where the no-STN model's readout was a blurred compromise. |s1| = 4 px is at the edge of the scan range.)
=> Session 5 sits ~1.5 px BELOW the mean train position for both mice, horizontally centred. This agrees with the public team's
"(2,-1) mice1, (2,0) mice2". Nearest train session in position: mice1 s2 (delta (-0.4,+1.2)), mice2 s2 (delta (-0.7,+0.3)) / s4.
Consequence for T2/T3: a train-trial mean of session s is a template for a glyph displaced by up to 4-5 px relative to another
session. Use  template_5(c) = Enc(c, shift_5) + sum_s w_s * (mean_s(c) - Enc_s(c))  (residual transfer), not raw means.
T3: the held-out trial belongs to the same session as the train trials and the shift does not drift within a session -> no change.
Marginal-likelihood gain of the best shift over (0,0): mice1 0.29 nats/row, mice2 0.04 nats/row (small for mice2).

## v4: Task-1 blocks (learned inside the encoder, model p1 fold 0: T1 rows as extra training chars with their own transform)
(dx right, dy down, log-scale); "T1 minus train" = transform of the T1 block relative to the TRAIN block of the same session.
| block | mice1 train (rel. mean) | mice1 T1 minus train | mice2 train (rel. mean) | mice2 T1 minus train |
|---|---|---|---|---|
| s1 | (-2.96,+0.21,-0.11) | (+2.15,-1.20,+0.08) | (+0.76,-2.13,-0.02) | (+0.36,-2.44,+0.11) |
| s2 | (-1.07,+1.70, 0.00) | (+0.32,-1.26,-0.04) | (-0.97,+2.37,+0.02) | (+0.33,-1.71,+0.05) |
| s3 | (+2.74,-2.19,+0.06) | (-0.50,-1.50,-0.02) | (+0.22,-0.38,-0.01) | (+0.42,-2.58,+0.03) |
| s4 | (+1.30,+0.27,+0.06) | (+1.02,-2.15,-0.01) | ( 0.00,+0.14,+0.01) | (+1.36,-0.94,+0.04) |
All 8 T1 blocks sit 1-2.6 px ABOVE (dy<0) the train block of the same session (mean -1.7 px) and ~0.7 px to the right.
A consistent offset like this may be a rendering offset of our dict340 candidate glyphs (bbox-centring of simple glyphs) rather
than a retinal shift -- either way candidate templates fit better when displaced by it. pred_{mouse}.npz key {fs}_cnn2_candT1
holds candidate predictions under each T1 block's own transform (+ block bias); these used exp_t1 labels (transductive).

## How to get predictions at a given shift
* exp_enc2/s5_{mouse}.npz (cross-fitted for the 2748 train glyphs): s5_{fs}_shift[dy+3, dx+3, readout(0..3 = sessions 1-4, 4 = shared), char, D],
  s5_{fs}_fit (at the label-free fitted session-5 transform, key delta_fit), s5_{fs}_zero (mean transform).
* arbitrary images: predict.py  predict_common(load_models(...), imgs, delta=[dx,dy,logscale]).

## v5 FINAL (2 seeds x 5 folds, model p1) -- use these numbers
Session transforms learned by the encoder (dx right, dy down px, log-scale), relative to the mean of sessions 1-4, and the
label-free fit for the same blocks treated as unlabeled (mks5.py; continuous search of dx,dy,scale with the full-covariance
marginal likelihood). Session 5 has no labeled answer.
| block | mice1 learned | mice1 label-free | mice2 learned | mice2 label-free |
|---|---|---|---|---|
| s1 | (-3.18,+0.25,-0.10) | (-3.75,+0.50,-0.08) | (+0.72,-2.19,-0.02) | (+0.50,-3.50,+0.02) |
| s2 | (-1.06,+1.70, 0.00) | (-1.25,+1.75, 0.00) | (-1.00,+2.46,+0.02) | (-0.75,+2.75, 0.00) |
| s3 | (+2.81,-2.19,+0.05) | (+3.50,-2.50,+0.02) | (+0.27,-0.46,-0.01) | ( 0.00,-0.25, 0.00) |
| s4 | (+1.43,+0.24,+0.05) | (+1.75, 0.00,+0.04) | ( 0.00,+0.20,+0.01) | ( 0.00,+0.75,-0.02) |
| **SESSION 5 (T2)** | n/a | **(+0.25,+1.50,+0.02)** both halves identical | n/a | **(-0.50,+1.75,+0.02)** halves (-0.50,+1.50)/(-0.75,+2.00) |
On the integer grid (s5_{fs}_shift) the marginal likelihood picks (dy,dx) = (+2,0) for BOTH mice.
Label-free error on the 8 train blocks: <= 0.7 px (mice1), <= 1.3 px (mice2 s1; others <= 0.6).

Value for Task-2-style decoding (2748-way top-1, 4-trial rows, target block z-scored on itself, no self-training):
* HONEST held-out session (model nos4: no session-4 response ever used; s4blind.py), target = train session 4:
  mice1: encoder-only .235 -> .280 with the label-free shift; encoder + residual transfer .273 -> .323 with shift
         (exp_t2 on the same proxy: baseline .190, self-trained .303 argmax / .321 Sinkhorn-argmax)
  mice2: .095/.097 encoder-only, .121/.119 with residual transfer (session 4 of mice2 sits at the mean position: no shift to gain;
         exp_t2: baseline .100, self-trained .128/.134)
* Real session 5, agreement with the public release's crisp rows (yardstick, ONE run, nothing tuned on it; t2check.py 1):
  mice1: encoder-only .278 -> .377 with shift (+2,0); residual transfer .360 -> **.433** (exp_t2 final: .399 argmax / .427 Sinkhorn)
  mice2: encoder-only .207 -> .249; residual transfer .299 -> **.340** on 1422 rows (exp_t2 final: .292 / .294)
  (plain argmax, no Sinkhorn, no self-training, no session-5 readout slot: those should stack on top.)
Residual transfer = Enc_shared(c | session-5 transform) + G * mean_s(Y_s(c) - Enc_s(c)),  G = tau2/(tau2 + sigma2/16) per feature.
