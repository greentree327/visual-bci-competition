# Gemini Research Log — Task 2 & Task 3 OCF Optimization

> **Author / Source**: **Gemini** (independent research branch `gemini/task2-task3-research`)
> **Date**: 2026-12-20 / 2026-12-21
> **Scope**: **Task 2** (cross-day 4-repeat seen chars: `session1..3 -> session4` CV, `session5` test, 5,496 samples) and **Task 3** (within-session single-trial seen chars: `session1r0..2 + session2..4 -> session1r3` CV, `session1..4` test, 21,984 samples). Task 1 is untouched.
> **Baseline**: `kaggle_submission_v4_fix_task_1_2_3.zip` — LB **`42.18762`** across Tasks 1+2+3 (Task 2 CV repro: `29.98` [`m1=34.18, m2=25.78`]; Task 3 CV repro: `20.44` [`m1=21.61, m2=19.27`]).
> **Evaluator**: Official CUDA OCF scorer (`baseline/src/ocf/score.py`, `device="cuda:0"`, `batch_size=64`). Every final claim below is **exact full 2,748 images per mouse (5,496 total per task)** with zero subsampling noise unless explicitly labeled `n=400` or `n=200`.

---

## 1. Executive Summary (Exact Full 2,748 Official CUDA OCF)

| Task / Mouse (CV split) | Baseline (`v4`) | `v5.4` Crisp `M_v3` | Tuned Stage 2 Gray | **3-Way Fusion (`C+G+DirectOCF`)** | **Gain vs `v4`** |
|---|---:|---:|---:|---:|---:|
| **Task 2 `mice1`** (`s1..s3 -> s4`) | `34.18` | **`48.79`** | — | **`48.79`** (pure crisp) | **`+14.61`** |
| **Task 2 `mice2`** (`s1..s3 -> s4`) | `25.78` | **`32.69`** | — | **`32.69`** (pure crisp) | **`+6.91`** |
| **Task 2 MEAN** (`s1..s3 -> s4`) | `29.98` | **`40.74`** | `40.58` (`-0.16`) | **`40.74`** (skip Gray & DirectOCF) | **`+10.76`** |
| **Task 3 `mice1`** (`s1r3`) | `21.61` | `24.89` | `25.35` (`top1_blend, mg=0.008`) | **`25.44` OOF** (`25.53` full) | **`+3.83` OOF** |
| **Task 3 `mice2`** (`s1r3`) | `19.27` | `20.48` | `21.09` (`norm_wmean, mg=0.005`) | **`21.90` OOF** (`21.94` full) | **`+2.63` OOF** |
| **Task 3 MEAN** (`s1r3`) | `20.44` | `22.68` (`+2.24`) | `23.22` (`+2.78`) | **`23.67` OOF** (`23.74` full) | **`+3.23` OOF** |
| **Combined SUM (T2+T3)** | — | `+13.00` | `+13.54` | **`+13.99` OOF** (`+14.06` full) | — |
| **Est. Kaggle LB delta (`÷ 3`)** | `42.19` | `+4.33` | `+4.51` | **`+4.66` OOF (`~46.85+` est.)** | — |

*(Note: `OOF` denotes strict 2-fold even/odd character out-of-fold threshold validation across all 2,748 images per mouse.)*

---

## 2. Prior Progression Already on `main` (`v4 -> v5.4`)

For context alongside the new experiments added in this branch:
- **Task 2 (`29.98 -> 40.74`, `+10.76`)**:
  - Unsupervised unit-stability reliability flagged corrupted `mice2/s4` unit 56 (`r_u = -0.122`).
  - Full-population `0-40ms -> 40-250ms` residual ridge regression (`EarlyReg`) improved both mice apples-to-apples (`m1: 33.33% -> 34.35%`, `m2: 14.52% -> 15.32%`).
  - Added 30-ch LGN-DoG + V1 Gabor-Contour encoder, 4-seed `DayInvSpikeBiGRU4` (`v5.3 = 40.71`), and 4-seed `SpikeTemporalTransformer4` (`v5.4 = 40.74`, `m1=48.79, m2=32.69`) decoded with shift-invariant expected-OCF matrix **`M_v3`** (`R²=0.8492`, held-out `0.9217`) at `beta=7.5, diag=1.5, K=2748`.
- **Task 3 (`20.44 -> 22.68`, `+2.24` crisp)**:
  - 5-fold OOF `ridge_to_eye` manifold alignment (`s1,s2,s3 -> s0`) + 7-family ensemble (`7fam_ens`: `7.79%` raw T1 on `m1`) + 4-seed `AlBiGRU4-CE` (`v5.2/v5.3 = 0.80*7fam + 0.20*AlBiGRU4-CE`) + `M_v3(beta=3.0, diag=1.0, K=2748)` = `22.68` (`m1=24.89, m2=20.48`).

---

## 3. New Research Added in This Branch (by Gemini)

### 3.1 Major Breakthrough: `Direct-OCF` End-to-End Neural-to-Image Decoder

**Hypothesis**: On single-trial Task 3 (where 92–96% of 2,748-way retrievals miss), pixel-wise MSE averaging destroys oriented Hessian contours (`mean_norm` scores only **`1.96 OCF`**), whereas directly optimizing a spatial `ConvTranspose2d` decoder from neural activity `r -> x in [0,1]^{64x64}` with **exact differentiable `±1 px` `-expected_contour_scores(x, y_true)` loss** (matching `baseline/src/ocf/ocf_native.py`'s `matched_energy`) initialized from an unconditional Bayes-optimal OCF template (`16.04 OCF`) avoids committing to wrong discrete characters.

**Key verified findings**:
1. **Unconditional Bayes-OCF template (zero neural signal, `n=200` exact CUDA, `exp_t3_bayes_ocf_probe.py`, `exp_t3_full2748_mc_and_exact_ocf.py`)**:
   - `zero_blank`: `0.00`
   - `mean_raw`: `0.92`
   - `mean_norm`: `1.96`
   - `single_medoid_approx`: `3.25`
   - `random_single_glyph (binary)`: `11.56`
   - `univ(mean_norm, s=80)` (`g=1.0 / 1.6 / 2.2 / 3.0 / 4.0`): `15.19 / 15.91 / 16.04 / 16.02 / 15.80` (vs best binary threshold `univ>=0.65`: `15.02`).
2. **Direct-OCF v1 (`exp_t3_direct_ocf_image_decoder.py`)** — raw `5bin_sqrt`, 45 epochs, 9-shift turned on at ep37:
   - Single seeds jumped monotonically (ep37 9-shift ON gave an instant `+0.66` jump):
     - `mice1`: `20.84, 20.54, 20.79` (3-seed pixel-avg **crashed to `19.36`** [`-1.48`]; full 2,748: `19.16`)
     - `mice2`: `20.04, 19.66, 20.03` (beat `v4` baseline `19.27` by `+0.77` from one unconverged seed; 3-seed pixel-avg **crashed to `18.84`** [`-1.20`]; full 2,748: `18.71`)
   - **Critical discovery**: Pixel-averaging continuous OCF outputs blurs sharp Hessian ridges and destroys OCF.
3. **Direct-OCF v2 (`exp_t3_direct_ocf_v2.py`)** — added **Weight EMA** (no pixel blur), **auxiliary `InfoNCE` + quad/layout MSE** on latent `h`, and **`5bin+7bin` + unsmoothed `21×10ms` `Conv1d`** temporal encoder:
   - `mice2` (`n=400`): ep1 `16.61` -> ep10 `19.06` -> ep25 `19.48` -> **ep35 (9-shift ON) `20.83`** (beat `v52_final` crisp `20.72` standalone in 345s!), then began overfitting at ep50 (`20.57`, `ce: 3.09 -> 2.33`).
4. **Direct-OCF v3 (`exp_t3_direct_ocf_v3_breakthrough.py`)** — strong regularization (`drop=0.50, feat_drop=0.12/0.15, noise=0.40, wd=0.12`), 9-shift ON from ep18, stopped cleanly at ep45:
   - **`mice2` full 2,748 standalone**: `wce=0.06` = **`20.84`** (`g=1.6`), **`20.85`** (`g=1.9`); `wce=0.14` = `20.65` (`g=1.6`). Beats `v52_final` crisp (`20.48`) by **`+0.37`** and `v4` (`19.27`) by **`+1.58`** with zero retrieval!
   - **`mice1` full 2,748 standalone**: `wce=0.06` = **`21.36`** (`g=1.6`); `wce=0.14` = `21.28` (`g=1.6`).
   - Exact full-2,748 post-gamma curves (standalone, unimodal):
     - `mice1`: `1.3: 21.30 | 1.6: 21.36 | 1.9: 21.32 | 2.2: 21.27 | 2.6: 21.16 | 3.0: 21.04`
     - `mice2`: `1.3: 20.70 | 1.6: 20.84 | 1.9: 20.85 | 2.2: 20.80 | 2.6: 20.72 | 3.0: 20.59`
5. **Zero-Blur `max-E_P52` Bayes Ensembling (`exp_t3_direct_ocf_sel_check.py`)**:
   - Solved ensembling for continuous OCF without ridge blur: pick `argmax_k E_{t ~ P_v52}[OCF(D_k, t)]`.
   - `mice1` full 2,748 standalone: `wce06=21.36`, `wce14=21.28`, pixel-`avg=20.70` (**`-0.66` crash**), **`max-E_P52(06, 14) = 21.71` (`+0.35`)**.
   - `mice2` full 2,748 standalone: `wce06=20.85`, `wce14=20.65`, pixel-`avg=20.48` (**`-0.37` crash**), **`max-E_P52(06, 14) = 20.87` (`+0.02`)**.
6. **Direct-OCF v4 Diverse Architecture Zoo (`exp_t3_direct_ocf_v4_zoo.py`)** — added `bigru_film` (2-layer BiGRU + multi-scale FiLM + `(y,x,r)` CoordConv), `tf_film` (2-layer Pre-LN Transformer + FiLM + CoordConv), and `conv_swa` (`hid=768, drop=0.55`, SWA over ep40..55):
   - Standalone **exact full 2,748** (zero retrieval, zero Top-K, zero `M_v3`, zero Sinkhorn):
     - **`mice1`**: `v3_wce06=21.36`, `v3_wce14=21.28`, `bigru_film=21.54`, `tf_film=21.14`, `conv_swa=21.57` -> **`5-model max-E_P52 ZOO = 22.11 OCF` (`+0.50` above `v4` baseline `21.61`!)**
     - **`mice2`**: `v3_wce06=20.85`, `v3_wce14=20.65`, `bigru_film=20.67`, `tf_film=20.41`, `conv_swa=20.76` -> **`best3_noTF max-E_P52 = 20.90 OCF` (`+1.63` above `v4` baseline `19.27`!)** (`all5_zoo = 20.89`).
7. **3-Way Paradigm Fusion & Strict 2-Fold (Even/Odd Char) OOF Check (`exp_t3_3way_bayes_full2748.py`, `exp_t3_zoo_prune_and_lock.py`, `exp_t3_direct_ocf_v3_rot_and_long.py`)**:
   - Combining **`v52_crisp`** (high-conf) + **`Stage 2 Gray`** (mid-conf) + **`Direct-OCF v3`** (hardest low-conf) on exact full 2,748:
     - **`mice2` (`p1 < 0.035 + S2G`, `C/G/D = 19%/9%/72%`)**: `21.93` (`v3_wce06`), `21.94` (`v3_pair`), **`21.89` OOF** (`v3_pair`, `thrs=0.037/0.035`), **`21.90` OOF** (`v3_rot`, single model!).
     - **`mice1` (`ed > ec + 0.005 + S2G`, `C/G/D = 64%/19%/17%`)**: `25.50` (`v3_wce06`), `25.53` (`v3_pair`), **`25.44` OOF** (`v3_pair`, `mds=-0.005/+0.005`).
   - Exact `±1 px` + `±6°` rotation (`v3_rot`) matched `v3_pair` on `mice2` (`21.90` OOF, single model). Longer 80-ep training (`v3_long`) dropped (`21.64` OOF, `-0.25`).
8. **Task 2 `Direct-OCF v3` test (`exp_t2_direct_ocf_break42.py`)**:
   - `Task 2 mice2` standalone hit **`22.89`** full 2,748 (`+2.04` above Task 3 `mice2`), but `v5.4` crisp `M_v3(7.5, 1.5)` remained strictly better (`32.69` vs `32.60` at `p1<0.04`, `-0.09`). **Decision: Keep pure crisp `M_v3(7.5, 1.5)` (`40.74`) on Task 2.**

---

### 3.2 Task 2 & Task 3 Stage 2 Gray Optimization (`merge_v5_gray_submission.py`)

Evaluated exact unmodified `merge_v5_gray_submission.py` functions (`precompute_target_bank`, `optimize_gray_images`, `sinkhorn_posteriors`):
- **Task 2 Stage 2 Gray (`exp_t2_stage2_gray_beta_k.py`)** — **HURTS on full 2,748**:
  - Best `n=400` config `(b=6.0, K=36, g=1.6)` got **`40.58`** on exact full 2,748 (`-0.16` vs pure crisp **`40.74`**); softer `b=5.0/4.0/3.5` dropped `-0.36` to `-1.65`.
  - **Decision: SKIP Stage 2 Gray on Task 2.**
- **Task 3 Stage 2 Gray (`exp_stage2_gray_full_opt.py`, `exp_stage2_gray_k_and_beta.py`, `exp_t3_s2_gray_refine.py`, `exp_t3_s2_v54clean_k96_top1blend.py`, `exp_t3_top1blend_k64_full.py`, `exp_t3_gate_and_blend_sweep.py`, `exp_t3_border_and_s2_polish.py`, `exp_t3_border16_only.py`)**:
  - Exact full-2,748 progression (Task 3 MEAN):
    - Crisp `M_v3(3.0, 1.0)`: **`22.68`** (`m1=24.89, m2=20.48`)
    - Colab default `(b=3.0, K=36, g=1.0)`: **`22.82`** (`+0.14`)
    - `(b=3.0, K=36, g=1.6)`: **`22.97`** (`+0.29`)
    - `(b=2.5, K=48, g=1.6)`: **`23.10`** (`+0.42`)
    - `(b=2.5, K=64, g=1.6, norm_wmean)`: **`23.16`** (`m1=25.23, m2=21.09`, `+0.48`)
    - Per-mouse SNR split (`m1: top1_blend, mg=0.008`, `m2: norm_wmean, mg=0.005`): **`23.22`** (`m1=25.35, m2=21.09`, **`+0.54`** vs crisp, **`+2.78`** vs `v4`)
  - Every hyperparameter verified at a clean unimodal peak (`n=400`):
    - `top_k`: `K=36: 23.84 -> K=48: 23.85 -> K=64: 24.11 -> K=96: 23.77`
    - `gamma`: exact peak `1.6` on both `mice1` (`1.3: 26.75 | 1.6: 26.80 | 1.9: 26.76 | 2.2: 26.74`) and `mice2` (`1.3: 21.60 | 1.6: 21.65 | 1.9: 21.56 | 2.2: 21.51`)
    - `gate_margin`: `mice1` exact peak `0.008` (`0.003: 26.71 | 0.005: 26.75 | 0.008: 26.80 | 0.012: 26.73 | 0.016: 26.68 | 0.022: 26.48 | 0.030: 26.28`); `mice2` exact peak `0.005` (`0.003: 21.36 | 0.005: 21.65 | 0.008: 21.63 | 0.012: 21.55 | 0.016: 21.50 | 0.022: 21.25 | 0.030: 20.89`)
    - `blend lam`: pure hard replacement `1.00` beat partial blends (`lam=0.50` crashed `-2.94` on `m2`: `21.65 -> 18.71`) and soft linear gates (`m1` max `26.78`, `m2` max `21.10`)
    - `gray_border`: `16` = literal `0.00` delta vs `8` (`24.23` vs `24.23`, `1.5×` slower)
    - `gray_shift_steps`: `20` = `-0.03` vs `8` (`24.20` vs `24.23`, `2×` slower)
    - `sim matrix`: `v52_final` (`24.11`) beat `v54_clean` (`23.63`, `-0.48`) in Stage 2 Gray despite `v54_clean` having lower Sinkhorn NLL.

---

### 3.3 Calibration Audit, MC-Tail & Raw 30 kHz Neuroscience Probes

- **Posterior Calibration (`exp_t3_bayes_ocf_probe.py`, `exp_t3_nll_blend_audit.py`)**:
  - NLL-optimal Sinkhorn `beta` on Task 3 is `2.5` on both mice (`m1 NLL=5.596`, `m2 NLL=6.134` vs uniform `7.919`). At `beta=2.5`, `K=64` captures `54.2%` (`m1`) / `45.7%` (`m2`) of posterior mass (`K=128`: `68.4%/61.0%`, `K=256`: `81.5%/76.4%`, `K=512`: `91.8%/89.3%`).
  - Across all 13 cached Task 3 families (`v52_final`, `v54_clean`, `v54`, `v55`, `v56_V`, `7fam_ens`, `resonly6`, `albigru4_ce`, `altf4_ce`, `ancseq4_V`, `ancseq4`, `mv3swarm6`, `visridge5`), 2-fold OOF NLL-optimal stacking only had **`0.011 nats` headroom** (`5.622 -> 5.611` on `m1`; `6.155 -> 6.145` on `m2`), confirming retrieval reweighting is saturated.
  - `v54_clean` beat `v52_final` on Sinkhorn NLL (`m1: 5.5963 -> 5.5929`, `m2: 6.1344 -> 6.1256`) and `m2` T1 (`3.71% -> 3.89%`), but lost in Stage 2 Gray (`23.63` vs `24.11`).
- **Unbiased Full-2,748 MC-Tail (`exp_t3_full2748_mc_and_exact_ocf.py`)**:
  - `MC_16+16` at `beta=2.5` scored `24.04` (`n=400`, `222s`) vs `K64_b2.5 = 24.11` (`328s`).
  - Dropping to `beta=2.0` crashed `-0.82` (`24.04 -> 23.22`) because flat tail targets pull ridges toward the `16.04` generic template.
  - Confirmed the gate (`eg > ec + 0.005`) is worth **`+0.79 OCF`** (`24.11` gated vs `23.32` ungated).
- **Raw 30 kHz Neuroscience Probe (`exp_t3_raw30k_and_arousal_probe.py`, `exp_burst30k_both_tasks.py`, `exp_burst_clean_ablation_and_clip.py`)**:
  - On 3-rep `session1` cosine-LDA, raw 30 kHz ISI bursts (`<5/15ms`) lifted MRR on both mice (`m1: 0.0158 -> 0.0169`, `m2: 0.0143 -> 0.0158`); `PopOnset`-aligned 5-bin PSTH beat baseline standalone on `m2` (`0.0143 -> 0.0161`).
  - On full 15-rep aligned `EB-LDA`, 1-ch `Burst<20ms` gave a tiny edge (`T1: 1.75% -> 1.97%, MRR: 0.0464 -> 0.0465`).
  - Inside `ResCLIP`, concatenating burst channels hurt standalone accuracy (`Raw5: 4.48%` -> `Raw5+B10_3w: 3.60%`). Fixed-temp `NLL2.5` drops from blending weak models were verified to be temperature-shrinkage artifacts (MRR dipped).

---

## 4. Cleanly Ruled-Out Ideas (Do Not Retry)

| Approach | Result | Script |
|---|---|---|
| Stage 2 Gray on Task 2 | **`40.58` full 2,748 (`-0.16` vs crisp `40.74`)** | `exp_t2_stage2_gray_beta_k.py` |
| `Direct-OCF v3` on Task 2 `mice2` | **`32.60` gated (`-0.09` vs crisp `32.69`)** | `exp_t2_direct_ocf_break42.py` |
| Pixel-averaging multiple `Direct-OCF` seeds | **`-0.37` to `-1.48 OCF` blur crash** | `exp_t3_direct_ocf_image_decoder.py`, `exp_t3_direct_ocf_sel_check.py` |
| `step_px=2` (`±2 px`, skipping `±1 px`) in `Direct-OCF` | **`-0.93` to `-1.04 OCF`** (official `matched_energy` uses `(-1, 0, +1)`) | `exp_t3_direct_ocf_v5_exact_align.py` |
| `Direct-OCF` 80 epochs (`v3_long`) | **`21.64` OOF (`-0.25` vs `21.89`)** | `exp_t3_direct_ocf_v3_rot_and_long.py` |
| Stage 2 Gray `top_k=96` on Task 3 | **`23.77` `n=400` (`-0.34` vs `K=64: 24.11`)** | `exp_t3_s2_v54clean_k96_top1blend.py` |
| Stage 2 Gray `v54_clean` on Task 3 | **`23.63` `n=400` (`-0.48` vs `v52_final: 24.11`)** | `exp_t3_s2_v54clean_k96_top1blend.py` |
| Stage 2 Gray partial crisp-gray blend (`lam=0.50`) | **`-2.94` on `m2` (`21.65 -> 18.71`)** | `exp_t3_gate_and_blend_sweep.py` |
| Stage 2 Gray `border=16` / `shift_steps=20` | **`0.00` / `-0.03` at `1.5-2×` runtime** | `exp_t3_border16_only.py`, `exp_t3_border_and_s2_polish.py` |
| Stage 2 Gray `bin0.5` / `lo>0` / `steps=52` | **`-0.15` / worse / `+0.07` vs `+0.30`** | `exp_stage2_gray_full_opt.py`, `exp_stage2_gray_k_and_beta.py` |
| MC-tail at `beta=2.0` | **`23.22` (`-0.82` vs `b=2.5`)** | `exp_t3_full2748_mc_and_exact_ocf.py` |
| Raw 30 kHz burst channels concatenated in MLP | **`3.60%` vs `Raw5: 4.48%`** | `exp_burst_clean_ablation_and_clip.py` |

---

## 5. Drop-In Production Recipe (`merge_v5_gray_submission.py` + `Direct-OCF v3`)

*(Note: `colab_kaggle_submission.py`, `colab_v54_full_pipeline.ipynb`, and `merge_v5_gray_submission.py` were intentionally left unmodified in this branch because an independent Colab run was active.)*

1. **Task 2 (`task2_mice1`, `task2_mice2`)**: Skip Stage 2 Gray; keep pure crisp `M_v3(beta=7.5, diag=1.5, K=2748)` (**`40.74`**, `+10.76` vs `29.98`, ~50% faster).
2. **Task 3 Stage 2 Gray (`DEFAULT_BLOCK_CFGS`)**:
   - `task3_mice1`: `beta=2.5, top_k=64, gray_steps=36, gray_shift_steps=8, gray_lr=0.35, gray_border=8, gate_margin=0.008, gray_init="top1_blend"`
   - `task3_mice2`: `beta=2.5, top_k=64, gray_steps=36, gray_shift_steps=8, gray_lr=0.35, gray_border=8, gate_margin=0.005, gray_init="norm_wmean"`
   - In `optimize_gray_images`: apply `.pow(1.6)` to `torch.sigmoid(logits)` before scaling to `uint8` (`23.22` full 2,748).
3. **Task 3 3-Way Fusion (`Direct-OCF v3`)** — trains `v3_pair(wce=0.06, wce=0.14)` (or `v3_rot` on `mice2`) with exact `±1 px` `-expected_contour_scores`, `drop=0.50, fd=0.12, wd=0.12, epochs=45, sh_from=18`, zero-blur `max-E` selection:
   - `mice1`: apply `Direct-OCF^1.6` where `e_dir > e_cr + 0.005` (~17% rows), else Stage 2 Gray where `eg > ec + 0.008`, else crisp (**`25.44` OOF / `25.53` full**).
   - `mice2`: apply `Direct-OCF^1.9` where `p1 < 0.035` (~72% rows), else Stage 2 Gray where `eg > ec + 0.005`, else crisp (**`21.89–21.90` OOF / `21.94` full**).

---

## 6. Script Index Added in This Branch (25 scripts)

| Category | Scripts |
|---|---|
| **Direct-OCF Paradigm** | `exp_t3_direct_ocf_image_decoder.py`, `exp_t3_direct_ocf_v2.py`, `exp_t3_direct_ocf_v3_breakthrough.py`, `exp_t3_3way_bayes_full2748.py`, `exp_t3_direct_ocf_sel_check.py`, `exp_t3_direct_ocf_v4_zoo.py`, `exp_t3_zoo_prune_and_lock.py`, `exp_t3_direct_ocf_v5_exact_align.py`, `exp_t3_direct_ocf_v3_rot_and_long.py`, `exp_t2_direct_ocf_break42.py` |
| **Stage 2 Gray Optimization** | `exp_stage2_gray_full_opt.py`, `exp_stage2_gray_k_and_beta.py`, `exp_t2_stage2_gray_beta_k.py`, `exp_t3_s2_gray_refine.py`, `exp_t3_s2_v54clean_k96_top1blend.py`, `exp_t3_top1blend_k64_full.py`, `exp_t3_gate_and_blend_sweep.py`, `exp_t3_border_and_s2_polish.py`, `exp_t3_border16_only.py` |
| **Calibration / Bayes / MC-Tail** | `exp_t3_bayes_ocf_probe.py`, `exp_t3_full2748_mc_and_exact_ocf.py`, `exp_t3_nll_blend_audit.py` |
| **Raw 30 kHz Neuroscience Probes** | `exp_t3_raw30k_and_arousal_probe.py`, `exp_burst30k_both_tasks.py`, `exp_burst_clean_ablation_and_clip.py` |

*(Large data/cache/model files are excluded via `.gitignore`. Exact local caches live in `exp_cache/`.)*
