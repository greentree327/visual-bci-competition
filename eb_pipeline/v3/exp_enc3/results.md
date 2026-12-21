# STREAM ENC3 report — production in-sample encoders (dir `/home/user/work/exp_enc3`; no processes left running)

## Headline
- **Delivered:** 5-model all-character ensemble (3 x 48-ch + 2 x 64-ch core), Task-3 templates `in_{mouse}.npz`, Task-2 grids `s5in_{mouse}.npz` (incl. label-free session-5 fit and `s5slot_*` keys), and honest validation inputs `rep3blind_{mouse}.npz` and `s4blind_{mouse}.npz`.
- **In-sample encoders are clearly better templates for seen chars.** Held-out-repeat FEV (models never saw repeat 3): .684 mice1 / .767 mice2 for the 2-model repeat-blind ensemble, against .608 / .697 for the exp_enc2 cross-fitted cnn2.
- **Longer training helps the new-session case.** Session-4-blind model, 45 epochs: honest 2748-way top-1 on session 4 = .333 mice1 / .105 mice2 (Sinkhorn-argmax .364 / .124); the exp_enc2 30-epoch session-blind model gives .293 / .093 with the same scoring.
- **Session-5 slot self-training does not earn its place.** Honest leave-one-trial-out gain on the fake session 5 is +.01 (mice1) and +.02 (mice2) top-1 after one round and it fades with more rounds; on real session 5 the yardstick shows no gain (mice1) or a loss (mice2). The gap-weighted slot *init* is a slightly better template than the shared readout for mice2.
- **Yardstick (one run, agreement with public-release crisp rows, plain argmax, no self-training, no residual transfer):** .492 mice1 / .369-.391 mice2 from the encoder templates alone; exp_enc2's best template scored .433 / .340 and exp_t2 final .427 / .294.

## Models trained
Recipe = `exp_enc2/cnn2.Enc` (STN shift+scale, transform lr x10, delta weight 0.3, T1 rows with own block transforms), 45 epochs one-cycle, batch 64, all 2748 chars. Columns: train-char whitened loss at epochs 0 / 5 / 10 / 20 / 30 / 44.

| Model | Core | Excludes | Curve | In-sample fit FEV b5 (s1-s4) mice1; mice2 |
|---|---|---|---|---|
| all_a48_s0 | a, 48 ch | nothing | .2643 .2479 .2411 .2378 .2363 .2349 | .848 .860 .887 .929; .933 .879 .951 .851 |
| all_a48_s2 | a, 48 ch | nothing | .2672 .2478 .2414 .2379 .2364 .2350 | .841 .856 .884 .928; .932 .880 .947 .846 |
| all_a48_s100 | a, 48 ch | nothing (copy of exp_enc2 `p1_f-1_s0`, 30 epochs) | not logged here | not computed |
| all_b64_s0 | b, 64 ch | nothing | .2721 .2486 .2415 .2376 .2357 .2340 | .891 .901 .920 .970; .976 .940 .990 .898 |
| all_b64_s1 | b, 64 ch | nothing | .2701 .2485 .2415 .2376 .2357 .2341 | .887 .901 .919 .973; .978 .939 .988 .897 |
| nos4_a48_s0 | a, 48 ch | every session-4 response (train s4 and T1 s4 rows) | .2661 .2492 .2425 .2391 .2374 .2359 | .879 .872 .887 (.672 untrained readout); .949 .883 .965 (.339) |
| rep3_a48_s0 | a, 48 ch | repeat 3 of every char in every session | .3399 .3235 .3166 .3133 .3117 .3102 | see next table |
| rep3_b64_s0 | b, 64 ch | repeat 3 of every char in every session | .3477 .3242 .3172 .3131 .3111 .3091 | see next table |

- The in-sample fit FEV is against the 4-trial means the model was trained on, so it measures memorisation plus signal and is not a quality estimate.
- Curves are still falling slowly at epoch 44; no model is converged.
- Cost: about 25 min (a48) and 75 min (b64) per model on one thread with the machine at load 7-14.

## Held-out-repeat FEV (b5), honest
Target = repeat 3 (4th trial in cache order = `Z[:, :, 3]`, same definition as exp_t3b), noise-corrected with the single-trial noise variance. The repeat-blind models never saw that trial. Not excluded: z-score mean/sd and the loss-whitening noise covariance (second-order statistics over all trials).

| Predictor | mice1 mean (s1 s2 s3 s4) | mice2 mean (s1 s2 s3 s4) |
|---|---|---|
| exp_enc2 cross-fitted cnn2 (10 models; chars held out, repeat 3 seen) | .608 (.791 .859 .170 .610) | .697 (.820 .803 .777 .387) |
| rep3_a48_s0 | .655 (.856 .904 .208 .653) | .736 (.847 .846 .819 .433) |
| rep3_b64_s0 | .667 (.873 .924 .214 .658) | .757 (.860 .879 .835 .456) |
| mean of both = `rep3blind_{mouse}.npz` | **.684** (.889 .934 .236 .679) | **.767** (.873 .886 .846 .464) |

- The 64-ch core is better than the 48-ch core for both mice here, and the two together are better than either. That is why production mixes both.
- mice1 session 3 repeat 3 is poorly predicted by every encoder (.17-.24); I did not investigate why.

## Session-5 transform (label-free, 5-model ensemble, shared readout, full-covariance marginal likelihood)
| Mouse | delta_fit (dx, dy, log-scale) | Earlier fits |
|---|---|---|
| mice1 | (0.000, +1.625, +0.03) | exp_enc2 (+0.25, +1.50, +0.02); 1-model (-0.125, +1.625, +0.03); 3-model (0, +1.625, +0.03), row halves (0, +1.5) and (0, +1.625) |
| mice2 | (-1.000, +1.875, +0.04) | exp_enc2 (-0.50, +1.75, +0.02); 1-model (-0.625, +1.75, +0.01); 3-model (-1.0, +1.75, +0.04), row halves (-1.0, +1.625) and (-1.0, +1.75) |

For the final 5-model files the mice1 value was fitted in an interrupted run (27 evaluations, converged) and passed in fixed; mice2 was refitted from the 3-model value. Row-half checks were run only for the 1- and 3-model ensembles.

## Session-5 readout slot (`slot.py`)
- **Slot:** per model and unit, a linear map from the pooled core features (frozen core and mask, transform at the label-free fit) to the 9 response features. Init = trained session readouts weighted by 1/gap^2. Update = responsibility-weighted ridge regression tied to the init (closed-form M-step), responsibilities from Sinkhorn on the 4-trial b5 log-likelihood.
- **Honest scoring (LOTO):** four chains, each trained without trial j of every row; trial j is scored under the chain that never saw it; the four single-trial LLs are summed.

Fake session 5 = train session 4, session-4-blind model `nos4_a48_s0`, 2748-way, rows shuffled. Cells are top-1 / Sinkhorn-argmax.

| Setting | mice1 | mice2 |
|---|---|---|
| Shared readout, mean transform | .266 / n.a. | .108 / n.a. |
| Shared readout at label-free fit | .333 / .364 | .105 / .124 |
| LOTO, slot init (round 0) | .331 / .359 | .101 / .120 |
| LOTO, T=1, lam=1, round 1 | **.341 / .379** | **.125 / .127** |
| LOTO, round 2 | .337 / .372 | .120 / .125 |
| LOTO, round 3 | .334 / .370 | .119 / .125 |
| LOTO, T=4, lam=1, round 1 / round 2 | .306 / .355, then .295 / .343 | .104 / .125, then .094 / .117 |
| Self-confirming 4-trial number, T=1, round 3 (do not use) | .366 / .384 | .128 / .127 |

- Same experiment on the exp_enc2 30-epoch session-blind model: mice1 LOTO .291 → .303 → .295, mice2 .088 → .108 → .110.
- T=4 (the suggested temperature) hurts; T=1 with one round is the only setting with a gain, about one standard error on mice1 (SE about .009) and about two on mice2.
- Earlier self-confirming sweep on mice1: lam 10 or 100 and the gain-only slot variant change nothing.
- Rounds and temperature were chosen on this fake target, so the round-1 gain is slightly optimistic.

Real session 5 (slot T=1, lam=1, 1 round, 5-model ensemble), external yardstick only: agreement with the public release's crisp rows (2748 rows mice1, 1422 rows mice2), b5, 4-trial rows, one run, nothing tuned on it. Cells are argmax / Sinkhorn-argmax.

| Template (key in `s5in_{mouse}.npz`) | mice1 | mice2 |
|---|---|---|
| Shared readout, mean transform (`b5_shift[3,3,4]`) | .397 / .451 | .331 / .375 |
| Shared readout at fit (`b5_fit[4]`) | .492 / .560 | .369 / .427 |
| Session-4 readout at fit (`b5_fit[3]`) | .491 / .555 | .379 / .416 |
| Slot init (`s5slot_b5_init`) | .497 / .556 | .391 / .439 |
| Slot trained on all 4 trials (`s5slot_b5`), self-confirming | .525 / .560 | .388 / .423 |
| LOTO-scored: init → trained without the scored trial (`s5slot_b5_loto`) | .497 / .553 → .497 / .559 | .392 / .437 → .385 / .411 |

- Agreement is with another team's predictions (about 58 % correct on mice1 by their score), not accuracy.
- The shift matters on real session 5: +.10 mice1, +.04 mice2.
- Recommendation: use `b5_fit[4]` or `s5slot_b5_init` as the encoder part of the T2 template and let the T2 stream's own residual transfer and self-training run on top. Do not use `s5slot_b5` for mice2.

## Deliverables (all in `/home/user/work/exp_enc3`; D = units x bins, index unit*nb+bin; z-space of that session's train trials; fs in {b5, w4})
| File | Keys | Models |
|---|---|---|
| `in_{mouse}.npz` | `{fs}_in` [4,2748,D], `models`, `nmodels` | 5 (all_a48_s0, s2, s100; all_b64_s0, s1) |
| `s5in_{mouse}.npz` | `{fs}_shift` [7,7,5,2748,D] f16 ([dy+3, dx+3, readout]; readouts = sessions 1-4, then shared), `{fs}_fit` [5,2748,D], `delta_fit`, `{fs}_own` [4,2748,D], `th_sessions`, `th_mean_active`, `active_sessions`, `s5slot_{fs}` [2748,D], `s5slot_{fs}_init`, `s5slot_{fs}_loto` [4,2748,D], `s5slot_doc`, `s5slot_models`, `models`, `nmodels` | 5 |
| `s5slot_{mouse}.npz` | the `s5slot_*` keys alone (small file) | 5 |
| `rep3blind_{mouse}.npz` | `{fs}_in` [4,2748,D], `heldout_repeat` = 3, `models` | 2 (rep3_a48_s0, rep3_b64_s0) |
| `s4blind_{mouse}.npz` | same as s5in minus slot keys; `{fs}_fit`, `delta_fit` = label-free fit on session-4 rows: mice1 (+2.5, -0.25, +0.03), mice2 (0, +1.25, -0.05), relative to the mean of sessions 1-3. Readout index 3 is untrained; ignore it | 1 (nos4_a48_s0) |
| `models/*.pt`, `raw/*.npz` | per-model weights; per-model `{mouse}_{fs}_in` and `curve` [45,2] | |
| Code | `cnn3.py`, `lib3.py`, `mk3.py`, `slot.py`, `addfit.py`, `genraw.py`, `ys.py` (yardstick, run with `python -I`), `qlane.sh` | |

## What failed, was not done, or needs care
- **Seeds:** 5 all-char models instead of the 6+ planned; a 64-ch job takes 75 min on this loaded machine. Queued a48 seeds 1 and 3 and b64 seed 2 were dropped.
- **`s4blind` is 48-ch only, one seed.** Production is a 5-model mixed ensemble, so `s4blind` understates production quality; no session-blind 64-ch model was trained.
- **`rep3blind` is 2 models, production 5.** Same direction of bias (proxy pessimistic).
- **all_a48_s100 has 30 epochs,** the others 45.
- **No 60+ epoch or fine-tune run,** although curves are not converged.
- **Slot:** only the linear readout was adapted; core fine-tuning with low lr was not tried.
- **T3 use of `in_`:** these predictions partly memorise the 4-trial means; any hold-out-repeat proxy must use `rep3blind_` instead, and any held-out-session proxy `s4blind_`.
- **Kaggle GPU kernels** named in the resume note belong to the GPU stream; I did not touch them and used no GPU time.
- **Resume:** the interrupted run had finished all_a48 s0/s2, both repeat-blind models and nos4_a48; this run retrained the two lost 64-ch seeds, rebuilt all deliverables and ran the slot on the new models.

## Next steps
1. T2 stream: rebuild templates from `s5in` (`b5_fit[4]` or `s5slot_b5_init`, both feature sets) plus residual transfer, validate the pipeline on `s4blind`, and expect the real gain to exceed the proxy gain because production has 5 models.
2. T3 stream: swap priors to `in_{mouse}`, estimate re-stack weights and shrinkage on `rep3blind_{mouse}` with repeat 3 held out.
3. Encoder: more 64-ch seeds and 60-120 epochs on GPU if available; a session-blind 64-ch model for a cleaner T2 proxy.
