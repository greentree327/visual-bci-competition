# exp_b10: do 21-ms response bins (b10) give better templates than the current 42-ms bins (b5)?

Status: the kernel is BUILT and smoke-tested locally; it has NOT been run on Kaggle and nothing was pushed. No b5-vs-b10 result exists yet.

Finding under test (exp_ceil/results.md, step 3): b10 features carry about +20% cross-validated linear discriminability between
neighbouring glyphs (b5+b10: 1.20). FINDINGS.md lists "10x21 ms bins" under "did not help", but that was with the short CPU encoders.

## Deliverable

`build/siclink-enc-b10-val.py` : one self-contained Kaggle script kernel (library + label arrays + job list embedded as base64).
Settings for the push: script kernel, GPU T4 x2, internet off, competition data source `siclink-mouse-visual-reconstruction-bci-challenge`.
The data folder is located automatically under `/kaggle/input`. It writes only `/kaggle/working/results.json` (models stay in `/tmp`),
prints `SUMMARY ...` lines at the end of the log, and makes no competition submission.

Rebuild: `python gen.py siclink-enc-b10-val` (never pushes). Local CPU smoke: `python gen.py smoke local`, then in `build/local_smoke/`
`SIC_MICE=mice2 SIC_DATA=/home/user/data/official/ SIC_WORK=<dir>/ SIC_TMP=<dir>/ NT=1 python klib.py main config.json`.

## Arms

Same model, recipe and epochs as the validated GPU ensemble (exp_gpu: Enc of exp_enc2/cnn2, a48 x 120 epochs and b64 x 60 epochs,
seeds 0 and 1 of each core = the 4-model set of exp_gpu2). Only the response heads of the encoder differ. Every arm keeps the w4 head
so that the reference arm is exactly the validated model.

| arm | heads (targets) | K (temporal rank per unit) | models |
|---|---|---|---|
| `ref` | w4 + b5 | 4 | 4 session-4-blind, 4 repeat-3-blind, 2 fold-0 validation |
| `b10` | w4 + b10 | 4 | 4 + 4 + 2 |
| `b5b10` | w4 + b5 + b10 (b5 and b10 as two views of one model) | 4 | 4 + 4 + 2 |
| `b10k8` | w4 + b10 | 8 (control: K=4 may be too few temporal components for 10 bins) | 4 session-4-blind, 2 validation |

36 models. b10 = 10 bins over 40-250 ms nested in the b5 bins (edges 40,60,80,100,125,145,165,185,210,230,250 ms), sqrt(count + 3/8),
z-scored per session; identical to the local cache exp_enc/zc (checksums are verified inside the kernel: `prep` in results.json).

## What the kernel computes (all inside the kernel)

* `arms[arm].t2` : session-4-blind Task-2 proxy = exp_gpu2/st.py round 0 (no self-training). Models never saw session-4 responses;
  unlabeled session = train session 4, rows shuffled, 2,748-way, 4-trial mean. Label-free transform fit, gap-weighted readout slot,
  Gaussian likelihood with noise covariance (a*C + (1-a)*diag C)/4 + model-error variance.
  Two model-error estimates: `lso` (leave-session-out among the trained sessions; available for every head; uses no session-4 data)
  and `emb` (the b5/w4 values of the existing pipeline; reference check only, not available for b10).
  Per mouse: `delta` (fitted dx, dy, log-scale), `fev_s4[head]`, and `var[variant][view]` with
  `top1` (row argmax), `sk` / `sk15` (one-to-one: Sinkhorn T=1 / T=1.5 argmax; `sk15` is the pipeline's score), `nll1`, `nll15`
  (NLL of the Sinkhorn posterior), `nll_softmax`, `uniq`. Views: single heads and means of log-likelihoods `b5+w4`, `b10+w4`, `b5+b10`,
  `b5+b10+w4`.
  Variants: `a0.5_h1` = the pipeline's fixed choice; grid `a{0.25,0.5,0.75,0.9}_h{0.5,1,2}` (h = model-error scale; a0.25 = stronger
  shrinkage), `diag_h1` (diagonal), `lr32_h1`, `lr96_h1`, `lr192_h1` (diagonal + low-rank noise correlation).
  `mll[variant][head]` = label-free marginal log-likelihood; `sel_mll[view]` = variant chosen by it (no proxy labels used).
  `cond[variant][head]` = condition number of the covariance.
* `arms[arm].t3` : repeat-3-blind Task-3 proxy = exp_gpu/hv.py. One held-out trial, 2,748-way, per session then averaged.
  `horep_fev[head]`, `var['enc_a0.5' | 'enc_a0.25' | 'enc_lr96' | 'blend_...'][view]` with `top1`, `sk` (Sinkhorn T=1), `nll1`,
  `nll_softmax`, `top1_s` (per session). `enc` = encoder template only (the validated hv.py proxy). `blend` = encoder shrunk towards
  the 3 training repeats with a crude per-feature weight; on the existing GPU models it is WORSE than `enc` (0.088 against 0.094,
  mice1 b5), so it is not the exp_t3c blend and should be read only as a side column.
* `arms[arm].val` : fold-0 held-out characters (2 models): `fev[head]` per session, 550-way identification `id4` (4-trial mean),
  `id1` (single trial).
* `cross[mouse][name]` : T2 proxy with views from different arms (8 models). Read each only against its `CONTROL` entry, which has
  the same number of models with b5 in place of b10.
* `train` : per-model training curves and quick FEV; `summary` : the printed SUMMARY lines; `wall_sec`.

## How to read it

1. `SUMMARY REFCHECK` : the `ref` arm must reproduce the known numbers (b5 view, herr=emb): mice1 top1/sk 0.419/0.468, nll15 2.35;
   mice2 0.138/0.167, nll15 4.40. Binomial SE about 0.010 / 0.007, plus seed noise of a retrained set. If it does not, ignore the run.
2. `SUMMARY HEADLINE T2` : one-to-one top-1 (`sk15`, a0.5_h1, herr=lso) per arm and view. The test is `b10:b10` and `b10k8:b10`
   against `ref:b5`, `b10:b10+w4` against `ref:b5+w4`, and `b5b10:b5+b10` against `ref:b5+w4`. Arms are matched (4 models) and scored on
   the same rows, so differences are paired; a difference under about 0.015 (mice1) / 0.010 (mice2) is noise.
3. If b10 looks worse at a0.5_h1 but better under `a0.25_h1`, `lr96_h1` or the `LABEL-FREE` line, the covariance (1,340 dims for
   mice1) is the limit, not the templates. The "best variant BY PROXY LABELS" line is optimistic and only shows the spread.
4. `SUMMARY VAL` : held-out-character FEV per head. b5 and b10 FEV are not comparable in absolute value (different targets).
5. `SUMMARY HEADLINE T3` : single-trial top-1 with encoder templates. Expected for `ref:b5` about 0.094 (mice1) / 0.041 (mice2).
6. If the log says "time budget: covariance-variant grid skipped", training ran long (over 95 min) and the later arms hold only the
   pipeline variant `a0.5_h1`.

## Checks done locally

* Evaluation code against known numbers, using the existing exp_gpu GPU models a48 s0,s1 + b64 s0,s1 on CPU (`verify/ref_check.py`,
  `verify/ref_check.log`):

  | | this code | known |
  |---|---|---|
  | T2 proxy mice1, b5, herr=emb: top1 / sk / nll15 | 0.4196 / 0.4683 / 2.347 | 0.419 / 0.468 / 2.35 (exp_gpu2 round 0, 4 models) |
  | T2 proxy mice2, b5, herr=emb | 0.1383 / 0.1667 / 4.395 | 0.138 / 0.167 (exp_gpu2, 4-model transform fit) |
  | T2 proxy, b5, herr=lso (new estimator) | mice1 0.4138 / 0.4647 / 2.355; mice2 0.1394 / 0.1699 / 4.387 | same as emb within noise |
  | T2 proxy, mean(b5,w4), sk15, herr=lso | mice1 0.469, mice2 0.166 | 8 models: 0.485 / 0.168 |
  | T3 proxy enc b5 top1 | mice1 0.0942, mice2 0.0407 | 4-model subsets 0.093-0.094 / 0.040-0.042 (hv_rep3.md) |
  | held-out-repeat FEV b5 | 0.726 / 0.809 | 0.724-0.727 / 0.807-0.810 |
* Smoke run on CPU (`build/local_smoke/run.log`): mice2 only, 8 models of 2 epochs, all four arms, all three proxies, cross-arm
  views, the time-budget path and the summary. Finished without error in 927 s. Its numbers mean nothing (2-epoch models).
* Learning check on CPU (`build/local_learn/run.log`): mice2 only, ONE a48 fold-0 model per arm, 8 epochs. Held-out-character FEV:
  ref b5 0.592; b10 arm b10 0.524; b5b10 arm b5 0.564 / b10 0.511; b10k8 b10 0.489. 550-way 4-trial top-1: ref b5 0.175,
  b10 0.153, b5b10 b5+b10 0.160, b10k8 0.123 (SE about 0.016). So the b10 head trains; at 8 epochs it is not ahead of b5.
  This is not a result: 8 epochs instead of 120, one model, 550 rows, and mice2 is the mouse with the smaller expected gain (+11%).
* Feature prep: b10/b5/w4 features and covariances computed from the raw files match the local cache (19/19 checksums, mice2).

## Expected run time (2x T4, 4 worker processes)

From the measured exp_gpu times (a48 x 120 epochs 580 s, b64 x 60 epochs 315 s per model with 4 processes on 2 GPUs): 18 + 18 models
= about 16,100 process-seconds = 67 min of training; with the larger heads about 70-75 min, plus 3 min feature prep and an estimated
5-15 min evaluation (not measured on GPU). Expected total 80-95 min of session time. If the session is past 95 min when an
evaluation step starts, that step drops the covariance grid, which bounds the total at about 105 min.

## Limits

* The proxy has no self-training round (the submitted pipeline gains about +3 / +4 points from it on both arms alike, by assumption).
* 4-model ensembles (the submitted one has 8); absolute numbers are about 1.5 points lower than the 8-model figures in FINDINGS.md.
* z-score statistics and the loss-whitening covariance of the repeat-3-blind models include repeat 3 (second order only), as in exp_gpu.
* `lso` model error for b10 is a new estimator; on b5 it gives the same proxy numbers as `emb` (see the ref check).
