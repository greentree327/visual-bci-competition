# exp_t2c: Task 2 (session 5, seen chars, 4 trials, 2748-way) — STREAM T2C

Numbers and the full report are in `results.md`; the raw chronological log of every experiment is `log.md`.

## Deliverables
- `t2_{mice1,mice2}.npz`: `LL` (2748 x 2748 float32, rows = cache order of `cache/t2_{mouse}_5.npz`, columns = train char index),
  `LL_init` (before self-training), `ids`, `sample_ids` (`test_task2_pic{id}`), `assign` (recommended = `assign_sinkhorn_argmax`),
  `assign_sinkhorn_argmax`, `assign_mbr`, `maxP` (Sinkhorn posterior max at `temperature` = 1.5), `delta` / `delta_w4`
  (label-free session-5 transform dx, dy, log-scale per view), `models`, `views`.
- `realLL_{mouse}_ens3[_w4].npz`: per-view LLs (b5, w4) that are averaged into the deliverable.
- `proxy_{mouse}_s4_ens3[_w4|_2v].npz`: clean-proxy LLs (`LL`, `truth`; rows permuted, truth = permutation).

## Regenerate
```
python mkg.py MOUSE 4                 # only if cache/g2_{MOUSE}_4.npz is missing (exports exp_t2b's shift-aware ridge products)
NT=1 python final.py all MOUSE ens3   # both views + combine -> t2_{MOUSE}.npz  (about 15-25 min per mouse on a loaded core)
python final.py redecide MOUSE        # decisions only, from the saved LL
```
Model sets are in `final.SETS` (tag -> (session-4-blind models for the proxy, all-session models for the real run)). To add encoders
(e.g. new exp_enc3 seeds or b64 cores) add a tag; `prep` caches per tag in `cache/`.

## Code
- `lib2c.py` EncSet (ENC2 models at an arbitrary transform), loaders, label-free transform fit, LL, Sinkhorn, metrics. Env `HEAD=b5|w4`.
- `st2c.py` leave-one-trial-out self-training (`self_train2` is the one used).
- `final.py` recipe (docstring), `comb.py` two-view proxy, `evalp.py` decision rules + official OCF, `yard.py` yardstick (run with `python -I`).
- Experiments: `e1.py` (templates), `e2.py` (residual weight, self-training variants, blends, t2b recipe with clean ingredients),
  `e3.py` (cross-fitted vs in-sample, per-unit-bin re-stack), `e4.py` (position/time-specific residual transfer, transform check).
- `cnn2.py`, `train_q.sh`: session-4-blind models trained here (`models/nos4cf_f{0..4}_s0.pt` cross-fitted over chars,
  `models/nos4in_f-1_s1.pt` in-sample seed 1), `mkg.py` exports exp_t2b ridge products into `cache/g2_*.npz`.
