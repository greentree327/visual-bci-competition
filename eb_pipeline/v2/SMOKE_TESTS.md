# What was re-run from eb_pipeline/v2 (2026-12-20, 1 thread on a shared, heavily loaded 4-core machine)

"Identical" = compared against the verified round-1 output that went into `out/submission_v2.zip`.

| Step | Command | Result |
|---|---|---|
| import | every module imported; `--help` of every script | ok |
| prep | `prep.py --only` for train/mice2/session3, task1/mice2/session2, task2/mice1/session5, task3/mice1/session1, dict | all 5 files array-identical to the cache the experiments used (dictionary: 340 glyphs, exact match of all 2748 train glyphs asserted) |
| encoder KRR | `enc_krr.py --mice mice2 --fs b5` | `krr0`, `krr` cf/cand and the fold covariances identical (max abs diff 0.0) |
| encoder CNN | `enc_cnn.py --fold 0 --seed 0 --epochs 1 --limit 256` and `--epochs 3` (full fold) | runs end to end, output keys/shapes equal to the round-1 model files; 3 epochs on the full fold: loss 0.2625 -> 0.2506, held-out FEV already positive (b5: .05 mice1, .17 mice2), same loss trajectory as the round-1 log. The 10 full models (50/30 epochs, FEV .665/.750) were NOT retrained, so `pred_{mouse}.npz` itself was not regenerated |
| `enc_assemble.py` | not run (needs the 10 CNN models); Task 3 below used the round-1 `pred_{mouse}.npz` | — |
| Task 1 | `run_t1.py --models v2:5` (calibrated, 1 recal round) | joint objective per round equal to the round-1 log; all 8 block assignments identical; marginals differ by < 1e-12 |
| Task 1 | `run_t1.py --models v1:3` (uncalibrated, 2 recal rounds) | same: assignments identical, marginals < 1e-12 |
| Task 1 | `t1_lib.ensemble()` on the 8 saved round-1 models | reproduces `t1_final.npz` exactly (assignment, ids; posterior to 3e-8) |
| Task 1 | the other 6 ensemble members (v2:7, v2:4, v2:3, v2:10, v1:5, v1:4) | NOT re-run (10-20 min each under the current load) |
| Task 2 | `run_t2.py real` (both mice, encoder build included) | LL within 3e-5 of round 1; `assign_sinkhorn_argmax` and `assign_hungarian` identical for all 5496 rows |
| Task 3 | `run_t3.py real` (all 8 blocks, utility matrix rebuilt from scratch) | LL identical (max abs diff <= 2.3e-10), `hung` and `mbr_hung` identical for all 21984 rows; utility matrix identical |
| writer | `write_submission.py` on the regenerated T2/T3 files + saved `t1_final.npz` | `submission.csv` byte-identical to the one inside `out/submission_v2.zip` |
| yardstick | `python -I yardstick.py ...` | T1 .9971 / .9824, T2 .4269 / .2940, T3 .3193 / .3892 |
| Task 2 proxy | `run_t2.py proxy --mice mice2 --sessions 4 --ocf 100` | top-1 per round .1092 .1237 .1266 .1299 .1285 .1281, Hungarian .1252, Sinkhorn-argmax .1343: equal to the round-1 report to 4 decimals. Official OCF on 100 rows 27.1 (round 1: 30.9 on a different 250-row subset; +-3 sampling noise) |
| Task 3 proxy | `run_t3.py proxy --blocks mice2:4` | honest within-fold Hungarian 8.55 % (verifier: 8.5 %), top-1 9.0 %, top-20 44.4 %; contaminated 2748-way Hungarian 1.89 % / mbr_hung 2.77 % (round 1: 1.86 / 2.66) |
| not run | `run_t1.py --split-half`, `ocf_utility.calibrate()`, `run_all.sh` as a whole, the mice1 Task-2 proxies | syntax / import checked only |

Timing under load (other jobs held the 4 cores at load 10-17): T1 12-19 min per model, T2 7-9 min per mouse,
T3 25-35 s per block, CNN ~19 s/epoch. The README table gives idle-core times from the round-1 logs.
