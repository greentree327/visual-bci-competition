# exp_arch: decoder architecture bake-off (spikes -> glyph, Task-3 protocol)

Files: `arch.py` (single-file kernel source: data prep, augmentation, glyph CNN and metrics copied from `exp_dec/dec.py`; `dec_ref.py` is the copy it
was derived from), `gen.py NAME` (builds `build/NAME.py` = arch.py + config embedded; arm definitions are the `ARMS` list; it never pushes), `research.md`,
`smoke/` (config, log and results.json of the local smoke run).

**Deliverable: `build/siclink-enc-arch-1.py`** - runs as-is as a Kaggle script kernel: GPU T4 x2 on, internet off, competition data
`siclink-mouse-visual-reconstruction-bci-challenge` attached. It finds the dataset by itself under /kaggle/input (fixed path first, then a search for
`train/pictures.npz`). It is NOT pushed; a teammate pushes it from another account (the script contains no account name).

## Kernel
- Name: **siclink-enc-arch-1** (private script, GPU, internet off, competition data only, no submission).
- PUSH STATUS: not pushed (see "Log").
- 52 jobs = 13 arms x 2 mice x 2 seeds, 4 worker processes on 2 GPUs (each worker = one mouse/seed, arms in priority order; each GPU gets one mice1 and
  one mice2 worker). Every job is in try/except: a failing arm is recorded with its traceback and the others continue. If a worker process dies outright,
  its remaining jobs are run in a second pass (the job it died in is reported, not retried).
- Time: expected 2 h - 2 h 15 min (estimate from fin1's measured 18.5 s per epoch and job; NOT measured on a GPU, the transformer and pair arms are
  the uncertain part). Hard guards inside the kernel keep it under 2.5 h whatever happens: jobs not started 125 min after start are skipped, running
  jobs are cut at the next epoch end 138 min after start (both recorded in `errors`). The arms at the end of the priority list (E2_siam, C_tfs, Rfin25)
  are the ones that would be lost. results.json is rewritten every 2 minutes, so a late failure still leaves a file.
- Output: ONLY `results.json` (a few hundred kB at most). No score matrices.

## Protocol (same as fin1)
Train on repeats 0,1,2 of all four sessions, test on single trials of repeat 3; top-1 / top-5 / NLL out of 2,748 glyphs per session; 2 seeds.
InfoNCE over the batch glyphs + 1,024 random candidates, AdamW one-cycle lr 1e-3, batch 256, 24 epochs with evaluation every 6 epochs, augmentation
= fin1 augA2 (jitter 5 ms, roll 5 ms, thinning .3, crop .5, unit dropout .2, trial mix .5, noise .3, glyph jitter 1 px), dropout .5.
Exceptions are listed per arm. NOTE: reading the best epoch from the table is selection on the test repeat; compare arms at the LAST epoch
(or at the same epoch) to stay honest.

## Arms (priority order = execution order; parameters = spike encoder + 628k glyph CNN, mice1 / mice2)
| arm | what | params (M) |
|---|---|---|
| R42 | reference: dec.py MLP 1024 x 2 blocks, one view 5 x 42 ms from 40 ms, aug A2 | 3.95 / 3.66 |
| E_tmpl | R42 + learned-likelihood logit added to the cosine logit: -s * abs(L x - a L t_c)^2, with t_c = mean TRAIN-trial response of candidate c in the same session, L a learned linear map (features -> 256), a a learned shrinkage, s a learned scale; trained jointly. Query trial never in its own template (train: mean of the 2 other train repeats for every candidate; test: mean of repeats 0-2). No trial mixing | 4.12 / 3.76 |
| G_tmplxs | E_tmpl + a second prototype logit from the same glyph's train trials in the OTHER three sessions (own linear map; train: one random other session, test: mean of the three) | 4.29 / 3.86 |
| F_proto | LDA-like classical baseline: one linear map (670 or 390 -> 256), squared distance to shrunken leave-one-trial-out prototypes, cross-entropy; NO glyph image used | 0.17 / 0.10 |
| Rfin42 | exact fin1 `v42` config (aug A, 16 epochs, dropout .3, eval every 4) - must reproduce fin1 (mice1 ~6.4%, mice2 ~2.1-2.5%) | 3.95 / 3.66 |
| D_pair | R42 + supervised-contrastive trial-pair loss (weight .5, tau .1, projection head): second trial of the same glyph from the third repeat of the same session or any train repeat of another session; the second trial also gets the glyph loss (so 2x trials per step) | 4.05 / 3.76 |
| A_fac | factorised encoder on 25 x 10 ms bins: shared temporal basis (8) -> 4 temporal kernels per unit -> rank-128 map -> MLP 512 x 2 | 1.56 / 1.53 |
| C_tfu | unit-token transformer d 128, 3 layers, 4 heads, pre-norm, CLS + mean pooling, per-unit tokenizer (each unit its own 10-bin -> d map) + unit and session embeddings, 25 ms bins, lr 5e-4, 10% warm-up, 36 epochs (eval every 6), fp32 | 1.81 / 1.73 |
| B_tcn | TCN on 25 x 10 ms bins, units as channels: conv5 -> 3 dilated residual convs (192 ch) -> learned temporal attention pooling (4 heads) + max pooling, fp32 | 1.85 / 1.80 |
| R25 | reference MLP, one view 10 x 25 ms from 0 ms, aug A2 | 4.64 / 4.06 |
| E2_siam | siamese variant of E: candidate embedding = glyph CNN embedding + head(MLP encoder(same-session template)), cosine score, zero-initialised head | 4.21 / 3.93 |
| C_tfs | transformer with shared tokenizer + additive unit embedding (the design that failed in 12 epochs), trained as C_tfu | 1.64 / 1.63 |
| Rfin25 | exact fin1 `v25` config (aug A, 16 epochs, dropout .3) - must reproduce fin1 (mice1 ~6.0%, mice2 ~2.4%); last, runs only if time remains | 4.64 / 4.06 |

Mapping to the requested arms: reference = R42, R25 (strong aug A2) and Rfin42, Rfin25 (exact fin1 single-view settings, the reproduction check);
A = A_fac; B = B_tcn; C = C_tfu (+ C_tfs); D = D_pair; E = E_tmpl (learned bilinear/metric score against the candidate's training-repeat-mean
response, added to the CNN-predicted cosine score) (+ E2_siam, G_tmplxs); F = F_proto. A per-pair cross-attention scorer was not built: 2,748 x 2,748
trial-candidate pairs per session make it expensive, and research.md item 6 argues the bilinear form captures the same signal at this noise level.

Template features (E, E2, F, G): the candidates' training trials are taken from a cache of clean z-scored features and get only the z-space
augmentation (time-window crop, unit dropout); the query trial gets the full spike-level augmentation. (Config `taug='full'` restores full augmentation
of the templates, about 10 x more augmentation work per step - that version did not fit the time budget with certainty.)
Extra arms from the survey: G_tmplxs (cross-session support trials), E2_siam, C_tfs. Mean-teacher / distillation is deferred: it needs a
second training round and should be applied to the winning arm.

Leak safety of E / E2 / F / G: only train repeats 0-2 ever enter a template; during training the query's own trial is excluded from its template
and duplicates of a glyph within a batch are masked out of the loss; trial mixing is off in these arms (asserted in code).
Caveat for the comparison: E / E2 / F / G train without trial mixing, R with it (fin1 setting), so "E vs R42" mixes two changes.

## How to read results.json
- `status`: "complete", "running" (file written mid-run) or "complete with worker crashes ..."; `n_done` / `n_jobs` (52); `secs` (whole kernel);
  `data_root` (where the dataset was found); `protocol`.
- `arms[ARM]`: `desc`, `cfg`, and per mouse (`mice1`, `mice2`): `params` (trainable parameters that received gradients), `secs` per job,
  (list, one per seed; -1 = never finished), `n_ok` (seeds with results; 2 = clean), `errors` (traceback tail, "skipped: time budget",
  "truncated: time budget" = results exist up to the epoch reached, or "not finished ..." = process died), and `by_epoch` = list of
  `{ep, n_seeds, top1_per_session[4], nll_per_session[4], top5_per_session[4], top1_mean, nll_mean, top5_mean, top1_per_seed}` (means over seeds).
- `jobs[TAG]`: raw per-job history (per evaluation epoch: train CE, top1/nll/top5 per session, logit scale, seconds).
- The kernel log has the same numbers as `SUMMARY arm mouse ep ...` lines.
- Evaluation epochs: 6, 12, 18, 24 (R42, R25, E, E2, F, G, D, A, B); 6 ... 36 (C_tfu, C_tfs); 4, 8, 12, 16 (Rfin42, Rfin25).
- First check: Rfin42 last epoch `top1_mean` should be about 0.064 (mice1) / 0.025 (mice2) and Rfin25 about 0.060 / 0.024 (fin1, 2 seeds; seed spread
  about +-0.005). If they are far off, the kernel does not reproduce fin1 and no arm should be trusted.
- Decision rule: an arm is interesting if its last-epoch `top1_mean` beats R42 by more than the seed spread (`top1_per_seed`) on BOTH mice, or
  if its NLL is clearly lower. Chance = 0.036%; chance NLL = 7.92. Closed-set pipeline for scale: ~8% / ~4%.

## What the owner / teammate needs to do
1. Create a new private Kaggle notebook of type Script on the teammate account, paste / upload `build/siclink-enc-arch-1.py` unchanged, settings:
   accelerator GPU T4 x2, internet off, add the competition `siclink-mouse-visual-reconstruction-bci-challenge` as input. Save & Run All (Commit).
2. When it shows "complete" (about 2 h 15 min), download **results.json** from Output (the only output file) and hand it back.
   The log contains the same numbers as `SUMMARY arm mouse ep ...` lines (and `SUMMARY-ERROR` lines for failed arms).

## Local smoke tests (CPU, mice2, 1 thread)
- Final build, run through `build/siclink-enc-arch-1.py` itself (env SIC_CFG = smoke/config.json; 300 glyphs, 50 time bins, tiny models, 2 epochs of
  2 steps): all 13 arms ran, results.json is the only output file, 26 SUMMARY lines (`smoke/log.txt`, `smoke/results.json`).
- Full-size models (the real kernel config: widths, 1 ms base bins, 25 / 10 / 5 feature bins) on mice2 with 400 glyphs, 1 step + evaluation: all 12
  arms of that build passed (Rfin25 = R25 with other hyper-parameters, added afterwards and covered by the tiny smoke run).
- Error capture: a deliberately broken arm is recorded as SUMMARY-ERROR with its traceback and the other arm still exports.
- Toy learning check after the template cache change (300 glyphs, 12 epochs, 256-wide models, 1 seed; chance 0.33% / NLL 5.70; far too small to rank
  arms, only shows that they learn), top-1 mean over 4 sessions / NLL: R42 1.5% / 5.53; F_proto 1.9% / 5.31; E_tmpl 2.4% / 5.28;
  G_tmplxs 3.1% / 5.07; E2_siam 1.25% / 5.48.
- Not tested locally: anything on a GPU (mixed precision, memory with 2 processes per T4, real run time).

## Log
- 11:05 UTC first push refused by Kaggle (GPU session limit); a background retry loop was left by the previous agent. It never pushed anything.
- 11:44 UTC (takeover): retry loop was no longer running; `pushwait.sh` and the push JSON deleted, push code removed from `gen.py`. Nothing was pushed
  and nothing was cancelled. Changes to the kernel: cached template features (run time), dataset auto-discovery, second pass after a dead worker,
  Rfin25 arm, `data_root` in results.json. `push.log` kept as the record of the refused attempts.
