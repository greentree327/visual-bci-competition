# VERIFIER REPORT, stream t2b round 2 (/home/user/work/exp_t2b), incl. submission_v3.zip

Both T2 deliverables and `submission_v3.zip` are safe to submit; I found no label leakage and no index leak. The proxy gain over round 1 is real and survives fully with session-blind encoders. Two claims do not hold: the "MBR is +1.4 / +1.7 OCF on mice1" decision gain (it is zero on 1200 fresh rows), and exact reproducibility (ENC2 rewrote its session-5 file after the delivery, so a rerun today matches the delivered picks on only 85-89 % of rows, with equal quality).

All scripts and logs are in `/home/user/work/exp_t2b/verify/`. No deliverable was modified. Nothing is left running.

## Verdicts

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Deliverables valid (`t2_mice1.npz`, `t2_mice2.npz`) | CONFIRMED | LL and LL_init finite, 2748 x 2748; `ids` equal the cache; every `assign*` key and `maxP` reproduce exactly from `LL` (`chk_dec.py`) |
| 2 | No held-out labels in the proxies | CONFIRMED | Code audit, plus all target rows permuted before the pipeline sees them: mice2 s4 gives .150 / .145 / .154 against the reported .150 / .139 / .155 |
| 3 | Real session-5 path has no index leak | CONFIRMED | Rows permuted (seed 11) against not permuted, base and position scan recomputed from scratch: identical picks on 100 % of rows for both mice (max LL difference 1.5e-5 on mice2; mice1 compared before self-training only, difference 0) |
| 4 | Proxy top-1 gain over round 1 | CONFIRMED | Reproduced, and it survives with encoders that never saw session 4 (table below) |
| 5 | Proxy OCF values | CONFIRMED within noise | 1200 fresh rows: mice1 s4 52.6, s2 56.6; mice2 s4 32.0, s3 39.3 (reported 54.1, 53.8, 31.5, 37.7 on 300 rows) |
| 6 | MBR beats Sinkhorn-argmax on mice1 by +1.4 / +1.7 OCF | REFUTED | 1200 fresh rows: -0.1 (s4), +0.2 (s2), -0.6 (session-blind s4), each with SE about 1.1. MBR is neutral, so the delivered mice1 `assign` is harmless |
| 7 | Yardstick agreement .500 (mice1) and .377 (mice2) | CONFIRMED | Delivered Sinkhorn-argmax: .5004 and .3783 |
| 8 | Delivered files reproduce from `final.py real` | REFUTED today | `exp_enc2/s5_*.npz` was rebuilt at 16:03 (2 seeds, new fitted transform), after the LLs were computed at 15:22 / 15:37. A rerun agrees with the delivered Sinkhorn-argmax picks on .888 (mice1) and .850 (mice2) of rows |
| 9 | Expected real OCF about 60 (mice1) and 35 (mice2) | UNVERIFIED, somewhat optimistic for mice1 | See expected score |

## (a) How much of the gain survives with session-blind encoders

Held-out session 4, 2748-way, rows permuted. Top-1 is argmax / Hungarian / Sinkhorn-argmax after self-training. "Blind" is `exp_enc2/s4blind_*.npz` (model `nos4`, trained with `SKIP=3`, chars in-sample on sessions 1-3), placed at its own label-free position.

| Variant | Encoders that saw session 4 | mice1 s4 | mice2 s4 |
|---|---|---|---|
| Round 1 (reported) | round-1 CNN core | .303 / .297 / .321 | .128 / .125 / .134 |
| T2B as delivered (reported) | both CNN cores | .379 / .373 / .392 | .150 / .139 / .155 |
| T2B as delivered (my rerun) | both CNN cores | not rerun | .150 / .145 / .154 |
| Blind ENC2 + round-1 CNN + ridge | round-1 CNN core only | .389 / .398 / .424 | .147 / .148 / .153 |
| Blind ENC2 + ridge (fully clean) | none | .380 / .380 / .408 | .144 / .141 / .153 |

- **The gain survives in full.** The fully clean blend is at or above the delivered recipe on mice1 and equal on mice2. The stream's caveat that the CNN cores saw the held-out session costs nothing measurable.
- **Not like for like:** the blind encoder is in-sample over chars, while the delivered recipe uses cross-fitted predictions. In-sample is legitimate for Task 2 (seen chars), so the delivered real run is the conservative one.
- **OCF on 1200 fresh rows** (disjoint from the stream's 300), blind ENC2 + round-1 CNN + ridge: mice1 s4 54.2 +-1.1, mice2 s4 32.3 +-0.9.
- **Before self-training** (Sinkhorn-argmax, session 4): cross-fitted 3-way .380 / .158, blind 3-way .387 / .159, blind 2-way .372 / .149, ridge alone .270 / .118, in-sample ENC2 whose core saw session 4 .442 / .185. That last one is not clean and is not a forecast.

## (b) Row-permutation control of `final.py` real path

| Mouse | Run | Agreement with unpermuted run | Agreement with delivered file |
|---|---|---|---|
| mice2 | full, permuted | 1.0000 (init, final, Sinkhorn-argmax) | .814 init, .859 final, .850 Sinkhorn-argmax |
| mice1 | init only, permuted | 1.0000 | .877 init |
| mice1 | full, permuted | no unpermuted full run | .877 init, .896 final, .888 Sinkhorn-argmax |

- The label-free position is identical in every run and equals the saved `shift_dxdy`: (+0.53, +0.83) and (-0.30, +1.95).
- The gap to the delivered file is fully explained by claim 8. Unpermuted reruns differ from the delivered file by exactly the same amount, so it is not a permutation effect.
- Yardstick, one run (`yard2.py`, `python -I`), Sinkhorn-argmax agreement with the public crisp rows: delivered .5004 / .3783, rerun .5058 / .3861. The rerun is not measurably better, so there is no reason to replace the delivered files.

## (c) `eb_pipeline/out/submission_v3.zip`

| Check | Result |
|---|---|
| Rows / unique ids | 30,200 / 30,200 |
| Ids, order, header, CRLF count vs `submission_v2.zip` | identical |
| Images | all 64 x 64 mode L, values {0, 255} |
| Task 1 (2720 rows) | byte-identical to v2; equal to `exp_t1/t1_final.npz` candidates on 100 % |
| Task 2 mice1 (2748 rows) | equal train glyph of `t2_mice1.npz` `assign` on 100 % (= `assign_mbr`) |
| Task 2 mice2 (2748 rows) | equal train glyph of `t2_mice2.npz` `assign` on 100 % (= `assign_sinkhorn_argmax`) |
| Task 3 (8 files, 21,984 rows) | equal train glyph of `exp_t3b/t3_{mouse}_{s}.npz` `assign` on 100 %; each `assign` is a permutation; LL finite; ids equal the cache |
| Coverage | all 27,480 Task 2 + Task 3 rows accounted for |
| Rows changed vs v2 | Task 2 48.5 %, Task 3 67.8 % |

## Leak audit

- `selftrain.py`: `truth` only fills the per-round accuracy history. It does not enter any fit or stopping rule.
- `final.py real`: the public release is read only in the optional `yardstick` printout after the file is saved.
- `base()` and `senc.fit()`: covariance, pooled means, encoders and source positions use source sessions only. The target contributes unlabeled trials (its own z-score, the position scan, self-training).
- Not clean, all disclosed by the stream:
  - Source-session start positions (`INIT`, `ENC2_POS`) come from labelled scans that included the held-out session's data.
  - The temperature and blend weights were chosen on the proxies; temperature is one scalar and agrees on both proxies per mouse.
  - mice1 s4 was the tuning fold.
- Table (a) shows none of these inflates the result.

## Expected score for `submission_v3.zip`

| Cell | Expected | Range | Basis |
|---|---|---|---|
| T1 mice1 | 99.2 | 98.5-99.9 | unchanged from v2 (round-2 integ verifier) |
| T1 mice2 | 98.2 | 96.8-99.0 | unchanged from v2 |
| T2 mice1 | 56 | 50-62 | proxy OCF 52.6 / 56.6 with 3 source sessions; real has 4; yardstick .50 |
| T2 mice2 | 34 | 29-38 | proxy OCF 32.0 / 39.3; yardstick .378 on 1422 rows |
| T3 mice1 | 23 | 21-25 | exp_t3b verifier |
| T3 mice2 | 19.5 | 18-21 | exp_t3b verifier |
| Mean of six | 55.0 | 52-57 | |

- **Against v2:** Task 2 is about +6 cell points on mice1 (s4 proxy 47.1 to 52.6-54) and +2 on mice2, so about +1.3 leaderboard points; with Task 3's +0.4 that is about +1.7.
- **Why I am below the stream's 60 for mice1:** no proxy exceeds 56.6. The 60 leans on the yardstick, and agreement overstates accuracy when errors are shared: on the session-4 proxies, round 1 and T2B agree on the same wrong glyph for 20 % (mice1) and 31 % (mice2) of rows.
- **Proxies have overpredicted before.** The integ report found the old file's four T2/T3 cells about 11 cell points below their proxies. If that repeats, the mean is nearer 52-53.
- **Still short of the public solution** (67 / 37 on Task 2).

## Bugs and caveats (none blocking)

1. **Stale input.** The delivered LLs come from the earlier one-seed `s5_*.npz` at ENC2's old fitted transform. Rerun LLs with the current file are in `verify/real_mice1_perm.npz` and `verify/real_mice2_perm.npz` (keys `LL`, `LL0`, rows in cache order). They are equivalent, not better.
2. **MBR on mice1 is unconstrained:** 2184 unique glyphs, one glyph used 9 times. It is neutral on OCF; Sinkhorn-argmax would be equally good and simpler.
3. **Module shadowing.** `import final` from a path that also holds `exp_t2` resolves to `exp_t2/final.py`. The earlier, interrupted verifier attempt hit this once; it ran the round-1 real path for mice1 and logged an unintended yardstick line in `verify/vlog_st.md` (.427, the known round-1 value). Nothing was fitted on it.
4. **Yardstick looks by the verifier:** `yard2.py` once (two numbers per mouse), plus the accidental one above. `yard.py` exists from the earlier attempt; whether it was run is not recorded.
5. **mice1 s4 orig was not rerun through self-training** under permutation (only its init: argmax .334 against the stream's .332). The mice2 rerun and the blind variants cover the path.

## Safe to submit

- `exp_t2b/t2_mice1.npz`, `exp_t2b/t2_mice2.npz` (key `assign`): safe.
- `eb_pipeline/out/submission_v3.zip`: safe, and matches the deliverables row for row.
- `t2_mice1_2way.npz`: superseded, do not use.

## Next steps

1. Use in-sample all-char encoders for the real Task 2 template. On session 4 the session-blind in-sample ENC2 already matches or beats the cross-fitted one, and stronger GPU encoders should add more; validate only with session-blind models.
2. Drop MBR for mice1 or keep it; it does not matter. Do not spend more effort on decision rules.
3. Score proxies on at least 1200 rows; 300-row differences of 1-2 OCF are noise (SE about 2.2).

## Files (verify/)

- `v.py` (permuted proxies and real-path rerun), `ocf.py` (official OCF on fresh rows), `chk_dec.py`, `chk_sub.py`, `cmp.py`, `samewrong.py`, `yard2.py`
- Logs: `vlog.md`, `init_m{1,2}.log`, `st_m{1,2}.log`, `st_m{1,2}_blind2.log`, `real_m*.log`, `ocf_m{1,2}.log`, `ocf1200_m{1,2}.log`, `yard2.log`
- LLs: `p_{mouse}_3_{blind3,orig}.npz` (session-4 proxies, rows sorted to truth = arange), `real_{mouse}_perm.npz`, `real_mice2_noperm.npz`, `real_mice1_initonly*.npz`

Memory: no stored notes were used or relevant.
