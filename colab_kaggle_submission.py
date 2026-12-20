# %% [markdown]
# # Visual BCI Chinese Character Decoding — v3 Full Kaggle Submission Pipeline (Option B+ Hybrid)
#
# Self-contained, **Google Colab-ready** notebook covering **both mice** (`mice1`: 134 units, `mice2`: 78 units) and **all 3 Kaggle tasks** (30,200 test samples total), combining our **InfoNCE+Aux CLIP** brain decoder ensemble with a pure **Whitened-MSE OCF->Spikes** encoding ensemble:
#
# 1. **InfoNCE + Aux Spatial CLIP Ensemble (6 diverse models: 2× BiGRU + 2× Transformer + 2× FastDilated-TCN):** symmetric InfoNCE contrastive loss + auxiliary spatial MSE heads (`quad`, `patch4`, `layout`), concatenated raw+whitened flat input, cross-day drift aug, `weight_decay=0.10`, Gaussian noise, EMA, and convex 1-parameter scalar temperature calibration `tau_clip` on held-out folds.
# 2. **Pure Whitened-MSE OCF->Spikes Encoder (`ENC_SEEDS=3`):** residual MLP mapping 3328-D OCF descriptors to `U×5` neural rates with noise-covariance shrinkage (`0.4*S + 0.6*diag(S)` training, `0.7*S + 0.3*diag(S)` scoring eigenbasis `Q_07`), calibrated diagonal Gaussian likelihood `N(a + b*mu_c, V/n + kappa*H)`, and zero-leakage calibrated fusion `(w_clip, w_enc)`.
# 3. **40–250 ms Anscombe Neural Features + `±1 px` Shift Aug & 9-Shift TTA:** exact 30 kHz binning into `5×42 ms` flat + `21×10 ms` temporal sequences, per-trial `sqrt(c + 3/8)` Anscombe transform, per-session z-scoring.
# 4. **Task 1 (2,720 samples, 20 reps, unseen chars):** exact `SourceHanSansSC-Regular.otf` **v2.005** renderer (`2000 → 500 → 64`, `font_size=1600`, floor bbox-centering, `≥128 → {0, 255}`), exact 340-candidate set (`300` unseen TGH-2013 L1 `≤13`-stroke + `40` rare chars ending in `杕`), exact `340×340` GPU OCF matrix, **Sinkhorn (`T=1.5`) → MBR**, **1 round of cuDNN-safe self-training** (`L2=30`), **4-session CLIP EB**, and **mice2 spike-space cross-session EB**.
# 5. **Task 2 (5,496 samples, cross-day `session5`, 4 reps) & Task 3 (21,984 samples, single-trial):** generic session-ID-free adapter slot + unsupervised `session5` z-score for Task 2; Sinkhorn posteriors → expected-OCF crisp pick, with **confidence-gated optimized GRAY expected-OCF images** for uncertain samples (host scorer reads `PNG/255`, no binarization).
#
# ### Expected Runtime (Colab L4-Optimized: BF16 autocast, `checkpoints_v3` auto-resume)
# | Colab GPU | Precision | Estimated Full Runtime (both mice, all 3 tasks) |
# |---|---|---|
# | **L4 (24 GB)** *(recommended)* | BF16 autocast + FP32 loss/OCF | **~20–24 min** *(shares `checkpoints_v3` with Task 1 probe!)* |
# | **A100 (40/80 GB)** | BF16 autocast + FP32 loss/OCF | **~10–14 min** |
# | **T4 (16 GB)** | FP32 (auto-safe) | **~45–60 min** |
# | **Smoke Test (`SMOKE_TEST = True`)** | Any GPU / CPU | **~1–2 min** (full 30,200-row ZIP check) |
#
# > **Clean `v3` Checkpoint Namespace:** Checkpoints are saved to `OUT_DIR/checkpoints_v3` with `v3_` prefixes so Drive never reloads incompatible v2 checkpoints. Re-running after a Colab disconnect resumes automatically.
#
# ### External Data Compliance (Kaggle Discussion #767030)
# Downloads and caches two public, permissive external resources:
# 1. **`SourceHanSansSC-Regular.otf` v2.005** — Adobe Source Han Sans SC (**SIL Open Font License 1.1**)
# 2. **`Unihan.zip` (Unicode 17.0.0)** — Official `kTGH` 2013 Level-1 3,500-char table (**Unicode License v3**)


# %% [markdown]
# ## 0. Environment & GPU Check


# %%
# Verify GPU availability and precision support (Colab already includes torch, numpy, scipy, Pillow).
# If running in a bare environment, uncomment the line below:
# !pip install -q pillow scipy numpy fonttools

import subprocess
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("BF16 supported:", torch.cuda.is_bf16_supported(), "(BF16 autocast on L4/A100, clean FP32 on T4)")
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    if res.stdout.strip():
        print("nvidia-smi:", res.stdout.strip())
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
else:
    print("WARNING: no GPU detected -- only SMOKE_TEST=True is practical on CPU.")


# %% [markdown]
# ## 1. Mount Google Drive & Edit Configuration


# %%
# Mount Google Drive automatically when running in Google Colab (safe no-op locally)
try:
    from google.colab import drive
    drive.mount("/content/drive")
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
    print("Not running in Google Colab; skipping drive.mount().")

# === EDIT THESE PATHS & HYPERPARAMETERS ===
DATA_DIR = (
    "/content/drive/MyDrive/Visual BCI dataset/siclink_chinese_character_decoding_dataset"
    if IN_COLAB
    else "./Kaggle data/siclink_chinese_character_decoding_dataset"
)
OUT_DIR = (
    "/content/drive/MyDrive/Visual BCI dataset/submission_out_v3"
    if IN_COLAB
    else "./submission_out_v3"
)
CACHE_DIR = (
    "/content/drive/MyDrive/Visual BCI dataset/external_cache_v2"
    if IN_COLAB
    else "./external_cache_v2"
)
FONT_PATH = None   # Optional local path to SourceHanSansSC-Regular.otf v2.005 (None = auto-download)

# --- Training & Hybrid Ensemble Knobs (shared Drive checkpoints_v3 with Task 1 probe!) ---
SMOKE_TEST = False                  # True -> fast tiny smoke run + full 30,200-row ZIP verification
EPOCHS = 60                         # CLIP epochs (full L4 run: ~20-24 min for both mice & all 3 tasks)
ARCHS = ("gru", "transformer", "tcn", "gru", "transformer", "tcn")  # 6 diverse CLIP decoders
ENC_SEEDS = 3                       # Pure Whitened-MSE OCF->Spikes encoder seeds (35 epochs each)
USE_CHECKPOINTS = True              # Auto-save/resume under OUT_DIR/checkpoints_v3 (v3_ prefix)

# --- Task 1 Decoding Knobs ---
T1_SINKHORN_T = 1.5                 # Sinkhorn temperature on (340, 340) calibrated fused log-likelihoods
T1_SELF_TRAIN = True                # 1 round of cuDNN-safe self-training (new slot, L2=30 pull)
T1_SELF_TRAIN_STEPS = 200
T1_SELF_TRAIN_L2 = 30.0
T1_USE_EB_MICE2 = True              # mice2 spike-space cross-session Empirical-Bayes template
T1_USE_4SESS_CLIP_EB = True         # 4-session CLIP embedding-space soft Empirical-Bayes pooling
T1_SOFT_FUSE_WEIGHT = 0.0           # Optional pre-EB soft fusion weight (0.0 = pure EB-updated posteriors)
T1_FUSION_WEIGHTS = None            # None = auto-fit ~60/40 weights from ens["fusion_session"] (LB 26.201)
T1_DECISION_MODE = "hungarian"      # "hungarian" (1-to-1 linear_sum_assignment(-P_final)) or "mbr"

# --- Task 2 & Task 3 Decoding Knobs ---
T23_CALIBRATE_OCF = True            # Calibrate (2748, 2748) OCF matrix on 2500 shifted-OCF pairs (~2s on L4)
T23_AUTO_TEMP = True                # Tune Sinkhorn temperature per task on held-out proxy fold
T23_EXPOCF_TOP_M = 32               # Top-M posterior support for crisp expected-OCF selection
T23_GRAY_ENABLE = True              # Optimize GRAY expected-OCF images for uncertain Task 2/3 samples
T23_GRAY_CONF_THRESH = 0.60         # p_top1 >= thresh -> crisp {0,255} glyph; below -> gray expected-OCF
T23_GRAY_TOP_K = 12                 # Top-K posterior candidates in the gray objective
T23_GRAY_STEPS = 32                 # Adam steps per batch (last 8 steps use official 9-way shifts)
T23_GRAY_BATCH = 96                 # Samples optimized in parallel on GPU (L4/T4 safe; auto-reduced on CPU)
RUN_PROXY_EVAL = False              # Optional proxy diagnostic on held-out fold (adds ~20s on L4)

print(f"DATA_DIR   = {DATA_DIR}")
print(f"OUT_DIR    = {OUT_DIR} (checkpoints_v3)")
print(f"CACHE_DIR  = {CACHE_DIR}")
print(f"SMOKE_TEST = {SMOKE_TEST} | EPOCHS = {EPOCHS} | ARCHS = {ARCHS} | ENC_SEEDS = {ENC_SEEDS}")
print(f"Task1: T={T1_SINKHORN_T} ST={T1_SELF_TRAIN} EB_m2={T1_USE_EB_MICE2} EB_clip4={T1_USE_4SESS_CLIP_EB} W={T1_FUSION_WEIGHTS} mode={T1_DECISION_MODE}")
print(f"Task2/3: gray={T23_GRAY_ENABLE} (thresh={T23_GRAY_CONF_THRESH}, K={T23_GRAY_TOP_K}, steps={T23_GRAY_STEPS})")


# %% [markdown]
# ## 2. Imports & Competition Constants


# %%
import base64
import copy
import csv
import io
import json
import math
import time
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from scipy.fft import fft, next_fast_len, rfft
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment

GLYPH_SIZE = (64, 64)
N_IMAGES = 2748
N_UNITS_BY_MOUSE = {"mice1": 134, "mice2": 78}
SESSIONS_TRAIN = ("session1", "session2", "session3", "session4")
SESSION_TO_IDX = {s: i for i, s in enumerate(SESSIONS_TRAIN)}
EXPECTED_COUNTS = {"task1": 2720, "task2": 5496, "task3": 21984}
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")


# %% [markdown]
# ## 3. Brain Decoder Library (InfoNCE+Aux CLIP + Whitened-MSE OCF->Spikes)
#
# _Inlined from `v2_models.py`._
#
# > v2_models.py -- Option B+ Hybrid Brain Decoders (InfoNCE+Aux CLIP + Whitened-MSE OCF->Spikes).
# >
# > Plain, inline-able Python using only standard library + numpy / scipy / torch (no local imports).
# >
# > Architecture & Mathematical Design (Fixed Option B+):
# >   1. Features (40-250 ms, exact 30 kHz binning, per-trial Anscombe):
# >      - Spikes strictly in [40 ms, 250 ms) = [1200, 7500) samples at 30 kHz (drops 0-40 ms carryover).
# >      - Coarse rate vector: 5 x 42 ms bins (1260 samples/bin) -> flat (..., U*5).
# >      - Fine temporal sequence: 21 x 10 ms bins (300 samples/bin) + sigma=1.0 smoothing -> seq (..., U, 21).
# >      - Variance-stabilizing Anscombe transform sqrt(c + 3/8) is applied PER TRIAL BEFORE averaging
# >        across repeats, so E[y | class c] is strictly identical for n=1, 4, 20 repeats and
# >        Cov(y_bar | c) = V / n holds exactly without Jensen bias.
# >      - Per-session z-scoring fit on 4-rep averages is reused for n=1/4/20; Task 2 (session5) uses
# >        stats='self' automatically when slot == ens['generic_slot'].
# >   2. Visual Target Bank (+-1 px train shift augmentation & 9-shift TTA):
# >      - Multi-scale 4-direction Gaussian second-derivative contour fields (sigma=1, 2, 4) pooled to
# >        3328-D OCF descriptors, plus auxiliary spatial targets (quad 52-D, patch4 144-D, layout 10-D)
# >        for all 9 shifts, standardized on shift (0, 0).
# >   3. Diverse Brain->Image CLIP Ensemble (BiGRU, Temporal Transformer, FastDilated TCN):
# >      - Symmetric InfoNCE contrastive loss + auxiliary spatial MSE heads (quad, patch4, layout) +
# >        learnable log_temp (clamped <=50) + weight_decay=0.10 + Gaussian input noise (0.20 avg /
# >        0.30 single) + EMA (decay=0.96, second half of epochs).
# >      - Concatenated raw + whitened flat input [z_flat, z_flat @ W_in] (flat_dim = U*10), cross-day
# >        drift aug applied BEFORE whitening for generic slot 4, expandable slots 5+ for Task 1 self-train.
# >      - 1-parameter convex scalar temperature tau_clip calibrated on held-out val_idx -> true nats.
# >   4. Fast Image(OCF-desc)->Spikes Whitened-MSE Encoding Ensemble (OCFSpikeEncoder):
# >      - Regularized residual MLP (3328 -> 512 -> U*5) with per-slot gain/bias + low-rank session
# >        deltas (expandable for Task 1 self-training).
# >      - Pure neural Whitened MSE ||(y_hat - y5) @ W_04||^2 using Sigma_04 = 0.4*S + 0.6*diag(S)
# >        estimated from ~32,976 single-trial neural residuals.
# >      - Exact calibrated Gaussian likelihood in fixed neural noise eigenbasis Q_07 of
# >        Sigma_07 = 0.7*S + 0.3*diag(S): per-eigenmode (a_k, b_k in [0, 2], H_k) + tuned kappa.
# >   5. Zero-Leakage Calibrated Fusion:
# >      - Learns (w_clip, w_enc) on held-out val_idx maximizing held-out log-likelihood.
# >      - Uses v3_ checkpoint prefix to avoid loading incompatible v2 checkpoints from Drive.


# %%
"""v2_models.py -- Option B+ Hybrid Brain Decoders (InfoNCE+Aux CLIP + Whitened-MSE OCF->Spikes).

Plain, inline-able Python using only standard library + numpy / scipy / torch (no local imports).

Architecture & Mathematical Design (Fixed Option B+):
  1. Features (40-250 ms, exact 30 kHz binning, per-trial Anscombe):
     - Spikes strictly in [40 ms, 250 ms) = [1200, 7500) samples at 30 kHz (drops 0-40 ms carryover).
     - Coarse rate vector: 5 x 42 ms bins (1260 samples/bin) -> flat (..., U*5).
     - Fine temporal sequence: 21 x 10 ms bins (300 samples/bin) + sigma=1.0 smoothing -> seq (..., U, 21).
     - Variance-stabilizing Anscombe transform sqrt(c + 3/8) is applied PER TRIAL BEFORE averaging
       across repeats, so E[y | class c] is strictly identical for n=1, 4, 20 repeats and
       Cov(y_bar | c) = V / n holds exactly without Jensen bias.
     - Per-session z-scoring fit on 4-rep averages is reused for n=1/4/20; Task 2 (session5) uses
       stats='self' automatically when slot == ens['generic_slot'].
  2. Visual Target Bank (+-1 px train shift augmentation & 9-shift TTA):
     - Multi-scale 4-direction Gaussian second-derivative contour fields (sigma=1, 2, 4) pooled to
       3328-D OCF descriptors, plus auxiliary spatial targets (quad 52-D, patch4 144-D, layout 10-D)
       for all 9 shifts, standardized on shift (0, 0).
  3. Diverse Brain->Image CLIP Ensemble (BiGRU, Temporal Transformer, FastDilated TCN):
     - Symmetric InfoNCE contrastive loss + auxiliary spatial MSE heads (quad, patch4, layout) +
       learnable log_temp (clamped <=50) + weight_decay=0.10 + Gaussian input noise (0.20 avg /
       0.30 single) + EMA (decay=0.96, second half of epochs).
     - Concatenated raw + whitened flat input [z_flat, z_flat @ W_in] (flat_dim = U*10), cross-day
       drift aug applied BEFORE whitening for generic slot 4, expandable slots 5+ for Task 1 self-train.
     - 1-parameter convex scalar temperature tau_clip calibrated on held-out val_idx -> true nats.
  4. Fast Image(OCF-desc)->Spikes Whitened-MSE Encoding Ensemble (OCFSpikeEncoder):
     - Regularized residual MLP (3328 -> 512 -> U*5) with per-slot gain/bias + low-rank session
       deltas (expandable for Task 1 self-training).
     - Pure neural Whitened MSE ||(y_hat - y5) @ W_04||^2 using Sigma_04 = 0.4*S + 0.6*diag(S)
       estimated from ~32,976 single-trial neural residuals.
     - Exact calibrated Gaussian likelihood in fixed neural noise eigenbasis Q_07 of
       Sigma_07 = 0.7*S + 0.3*diag(S): per-eigenmode (a_k, b_k in [0, 2], H_k) + tuned kappa.
  5. Zero-Leakage Calibrated Fusion:
     - Learns (w_clip, w_enc) on held-out val_idx maximizing held-out log-likelihood.
     - Uses v3_ checkpoint prefix to avoid loading incompatible v2 checkpoints from Drive.
"""
import copy
import math
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.fft import fft, next_fast_len, rfft
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize_scalar
import torch
import torch.nn as nn
import torch.nn.functional as F

N_IMAGES = 2748
N_UNITS_BY_MOUSE = {"mice1": 134, "mice2": 78}
SESSIONS_TRAIN = ("session1", "session2", "session3", "session4")
SESSION_TO_IDX = {s: i for i, s in enumerate(SESSIONS_TRAIN)}
DIRECTIONS = tuple(np.arange(4) * np.pi / 4)
SHIFTS_9 = (
    (0, 0),
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
)


def _as_device(device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _to_f32_tensor(x, device: torch.device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().to(device=device, dtype=torch.float32)
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)


# ======================================================================================
# 1. Spike Binning (40-250 ms at 30 kHz) & Anscombe Feature Builders
# ======================================================================================
def anscombe(counts: np.ndarray) -> np.ndarray:
    """Variance-stabilizing Anscombe transform sqrt(max(c, 0) + 3/8) in float32."""
    return np.sqrt(np.maximum(np.asarray(counts, dtype=np.float32), 0.0) + 0.375)


def _bin_40_250ms(spike_samples: np.ndarray, trial_idx: np.ndarray, unit_index: np.ndarray,
                  n_trials: int, n_units: int, sr: int = 30000):
    """Bin raw 30 kHz spikes strictly in [40 ms, 250 ms) into 5x42 ms and 21x10 ms counts."""
    t0 = int(round(0.040 * sr))  # 1200 at 30 kHz
    t1 = int(round(0.250 * sr))  # 7500 at 30 kHz
    span = t1 - t0               # 6300 at 30 kHz
    spb_42 = span // 5           # 1260 samples/bin
    spb_10 = span // 21          # 300 samples/bin

    c42 = np.zeros((n_trials, n_units, 5), dtype=np.float32)
    c10 = np.zeros((n_trials, n_units, 21), dtype=np.float32)

    mask = (spike_samples >= t0) & (spike_samples < t1)
    if np.any(mask):
        rel = spike_samples[mask] - t0
        tr = trial_idx[mask]
        un = unit_index[mask]
        b42 = np.clip(rel // spb_42, 0, 4)
        b10 = np.clip(rel // spb_10, 0, 20)
        np.add.at(c42, (tr, un, b42), 1.0)
        np.add.at(c10, (tr, un, b10), 1.0)
    return c42, c10


def load_train_session_counts(path, n_units: int, sr: int = 30000) -> dict:
    """Load one training session .npz and bin spikes strictly in [40 ms, 250 ms)."""
    with np.load(Path(path), allow_pickle=False) as d:
        labels = d["target"]
        trial_ptr = d["trial_ptr"]
        spike_samples = d["spike_samples"]
        unit_index = d["unit_index"]

    n_trials = len(labels)
    spike_trials = np.repeat(np.arange(n_trials, dtype=np.int32), np.diff(trial_ptr))
    c42, c10 = _bin_40_250ms(spike_samples, spike_trials, unit_index, n_trials, n_units, sr=sr)

    order = np.argsort(labels, kind="stable")
    n_classes = int(len(np.unique(labels)))
    n_reps = n_trials // n_classes
    if n_classes * n_reps != n_trials:
        raise ValueError(f"Irregular train repeats in {path}: {n_trials} trials, {n_classes} classes")

    c42 = c42[order].reshape(n_classes, n_reps, n_units, 5).astype(np.float16)
    c10 = c10[order].reshape(n_classes, n_reps, n_units, 21).astype(np.float16)
    return {"c42": c42, "c10": c10}


def load_test_block_counts(path, n_units: int, sr: int = 30000) -> dict:
    """Load any test block (Task 1 20-rep, Task 2 4-rep, or Task 3 1-rep) in [40 ms, 250 ms).
    Computes both raw rep-averaged counts (c42, c10) AND per-trial Anscombe averages (ans42, ans10)."""
    with np.load(Path(path), allow_pickle=False) as d:
        sample_ids = [str(s) for s in d["sample_ids"]]
        group_ptr = d["group_ptr"]
        trial_ptr = d["trial_ptr"]
        spike_samples = d["spike_samples"]
        unit_index = d["unit_index"]

    n_samples = len(sample_ids)
    n_trials = len(trial_ptr) - 1
    n_reps = np.diff(group_ptr).astype(np.int32)
    trial_to_sample = np.repeat(np.arange(n_samples, dtype=np.int32), n_reps)
    spike_trials = np.repeat(np.arange(n_trials, dtype=np.int32), np.diff(trial_ptr))

    tr_c42, tr_c10 = _bin_40_250ms(spike_samples, spike_trials, unit_index, n_trials, n_units, sr=sr)

    denom = np.maximum(n_reps.astype(np.float32), 1.0)[:, None, None]
    c42_sum = np.zeros((n_samples, n_units, 5), dtype=np.float32)
    c10_sum = np.zeros((n_samples, n_units, 21), dtype=np.float32)
    np.add.at(c42_sum, trial_to_sample, tr_c42)
    np.add.at(c10_sum, trial_to_sample, tr_c10)

    ans42_sum = np.zeros((n_samples, n_units, 5), dtype=np.float32)
    ans10_sum = np.zeros((n_samples, n_units, 21), dtype=np.float32)
    np.add.at(ans42_sum, trial_to_sample, anscombe(tr_c42))
    np.add.at(ans10_sum, trial_to_sample, anscombe(tr_c10))

    return {
        "sample_ids": sample_ids,
        "c42": (c42_sum / denom).astype(np.float32),
        "c10": (c10_sum / denom).astype(np.float32),
        "n_reps": n_reps,
        "trial_c42": tr_c42.astype(np.float16),
        "trial_c10": tr_c10.astype(np.float16),
        "trial_to_sample": trial_to_sample,
        "ans42": (ans42_sum / denom).astype(np.float32),
        "ans10": (ans10_sum / denom).astype(np.float32),
    }


def _to_anscombe_pair(c42: np.ndarray, c10: np.ndarray, is_anscombe: bool = False):
    """Apply Anscombe sqrt(c + 3/8) if raw counts, then sigma=1.0 smoothing on 21x10 ms seq."""
    if is_anscombe:
        a42 = np.asarray(c42, dtype=np.float32)
        a10 = np.asarray(c10, dtype=np.float32)
    else:
        a42 = anscombe(c42)
        a10 = anscombe(c10)
    seq = gaussian_filter1d(a10, sigma=1.0, axis=-1).astype(np.float32)
    flat = a42.reshape(*a42.shape[:-2], -1).astype(np.float32)
    return flat, seq


def fit_session_stats(c42_avg: np.ndarray, c10_avg: np.ndarray, is_anscombe: bool = False) -> dict:
    """Fit per-session z-score statistics on 4-rep averages (reused for n=1, 4, 20)."""
    c42_arr = np.asarray(c42_avg, dtype=np.float32)
    c10_arr = np.asarray(c10_avg, dtype=np.float32)
    if c42_arr.ndim == 4:
        a42 = (c42_arr if is_anscombe else anscombe(c42_arr)).mean(axis=1)
        a10 = (c10_arr if is_anscombe else anscombe(c10_arr)).mean(axis=1)
        flat, seq = _to_anscombe_pair(a42, a10, is_anscombe=True)
    else:
        flat, seq = _to_anscombe_pair(c42_arr, c10_arr, is_anscombe=is_anscombe)

    mu_f = flat.mean(axis=0).astype(np.float32)
    sd_f = np.maximum(flat.std(axis=0), 1e-4).astype(np.float32)
    mu_q = seq.mean(axis=0).astype(np.float32)
    sd_q = np.maximum(seq.std(axis=0), 1e-4).astype(np.float32)
    return {"mu_f": mu_f, "sd_f": sd_f, "mu_q": mu_q, "sd_q": sd_q}


def build_features_v2(c42: np.ndarray, c10: np.ndarray, stats=None,
                      is_anscombe: bool = False, clip: float = 6.0):
    """Build v2 features: flat (..., U*5) & seq (..., U, 21) float32."""
    flat, seq = _to_anscombe_pair(c42, c10, is_anscombe=is_anscombe)
    if stats == "self":
        lead_axes_f = tuple(range(flat.ndim - 1))
        lead_axes_q = tuple(range(seq.ndim - 2))
        mu_f = flat.mean(axis=lead_axes_f, keepdims=True)
        sd_f = np.maximum(flat.std(axis=lead_axes_f, keepdims=True), 1e-4)
        mu_q = seq.mean(axis=lead_axes_q, keepdims=True)
        sd_q = np.maximum(seq.std(axis=lead_axes_q, keepdims=True), 1e-4)
        flat = (flat - mu_f) / sd_f
        seq = (seq - mu_q) / sd_q
    elif isinstance(stats, dict):
        flat = (flat - stats["mu_f"]) / stats["sd_f"]
        seq = (seq - stats["mu_q"]) / stats["sd_q"]
    elif stats is not None:
        raise ValueError(f"Unsupported stats argument: {type(stats)}")

    if clip is not None and stats is not None:
        flat = np.clip(flat, -clip, clip)
        seq = np.clip(seq, -clip, clip)
    return flat.astype(np.float32), seq.astype(np.float32)


# ======================================================================================
# 2. Multi-Scale OCF Visual Descriptors + Spatial Aux Targets (9-Shift Aug & TTA)
# ======================================================================================
@lru_cache(maxsize=48)
def gaussian_spectrum(sigma: float, order: int, n: int, real: bool):
    radius = int(4 * sigma + 0.5)
    impulse = np.zeros(2 * radius + 1, dtype=np.float32)
    impulse[radius] = 1.0
    kernel = gaussian_filter1d(impulse, sigma, order=order, mode="constant")
    return rfft(kernel, n) if real else fft(kernel, n)


@lru_cache(maxsize=64)
def _kernel_spectrum_tensor(height: int, width: int, sigma: float, dy: int, dx: int, device_str: str):
    ky = gaussian_spectrum(sigma, dy, height, False)
    kx = gaussian_spectrum(sigma, dx, width, True)
    return torch.as_tensor(ky[:, None] * kx[None, :], device=torch.device(device_str))


def directional_fields(image: torch.Tensor, sigma: float) -> torch.Tensor:
    """Exact 4-direction multi-scale Gaussian second-derivative fields matching official OCF."""
    height, width = image.shape[-2:]
    radius = int(4 * sigma + 0.5)
    shape = (
        next_fast_len(height + 2 * radius, real=True),
        next_fast_len(width + 2 * radius, real=True),
    )
    freq = torch.fft.rfft2(image, s=shape)
    dev_str = str(image.device)
    comps = []
    for dy, dx in ((0, 2), (2, 0), (1, 1)):
        k = _kernel_spectrum_tensor(*shape, sigma, dy, dx, dev_str)
        filt = torch.fft.irfft2(freq * k, s=shape)
        comps.append(filt[..., radius:radius + height, radius:radius + width])
    gxx, gyy, gxy = comps
    return torch.stack(
        [
            float(np.cos(th) ** 2) * gxx
            + float(np.sin(th) ** 2) * gyy
            + float(2 * np.sin(th) * np.cos(th)) * gxy
            for th in DIRECTIONS
        ],
        dim=1,
    )


def _shift_images_zero(imgs: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Zero-padded pixel shift of (B, H, W) images by (dy, dx) in {-1, 0, +1}."""
    if dy == 0 and dx == 0:
        return imgs
    h, w = imgs.shape[-2:]
    pad = F.pad(imgs, (1, 1, 1, 1), mode="constant", value=0.0)
    y0 = 1 - dy
    x0 = 1 - dx
    return pad[..., y0:y0 + h, x0:x0 + w]


@torch.no_grad()
def _compute_visual_9shift_raw(imgs_bin, device: torch.device, batch_size: int = 512,
                               with_aux: bool = False):
    """Compute raw 9-shift OCF descriptors (9, N, 3328) and optionally spatial aux targets:
    quad (9, N, 52), patch4 (9, N, 144), layout (9, N, 10)."""
    arr = np.asarray(imgs_bin, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.size > 0 and float(arr.max()) > 1.5:
        arr = (arr >= 128.0).astype(np.float32)
    n_imgs = len(arr)
    n_sh = len(SHIFTS_9)
    desc_out = torch.empty((n_sh, n_imgs, 3328), dtype=torch.float32, device="cpu")
    quad_out = torch.empty((n_sh, n_imgs, 52), dtype=torch.float32, device="cpu") if with_aux else None
    p4_out = torch.empty((n_sh, n_imgs, 144), dtype=torch.float32, device="cpu") if with_aux else None
    lay_out = torch.empty((n_sh, n_imgs, 10), dtype=torch.float32, device="cpu") if with_aux else None

    coords = torch.linspace(-1.0, 1.0, 64, device=device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    eps = 1e-5

    with torch.autocast(device_type=device.type, enabled=False):
        for s in range(0, n_imgs, batch_size):
            x0 = torch.as_tensor(arr[s:s + batch_size], dtype=torch.float32, device=device)
            bsz = x0.shape[0]
            for k, (dy, dx) in enumerate(SHIFTS_9):
                x = _shift_images_zero(x0, dy, dx)
                d1 = directional_fields(x, 1)
                d2 = directional_fields(x, 2)
                d4 = directional_fields(x, 4)
                p0 = F.avg_pool2d(x[:, None], 4, 4).reshape(bsz, -1)
                f1 = F.avg_pool2d(d1, 4, 4).reshape(bsz, -1)
                f2 = F.avg_pool2d(d2, 4, 4).reshape(bsz, -1)
                f4 = F.avg_pool2d(d4, 4, 4).reshape(bsz, -1)
                desc_out[k, s:s + bsz] = torch.cat([p0, f1, f2, f4], dim=1).cpu()
                if with_aux:
                    q_ink = F.avg_pool2d(x[:, None], 32, 32)
                    quad_out[k, s:s + bsz] = torch.cat([
                        q_ink, F.avg_pool2d(d1.square(), 32, 32),
                        F.avg_pool2d(d2.square(), 32, 32), F.avg_pool2d(d4.square(), 32, 32),
                    ], dim=1).reshape(bsz, -1).cpu()
                    p4_out[k, s:s + bsz] = torch.cat([
                        F.avg_pool2d(x[:, None], 16, 16), F.avg_pool2d(d2, 16, 16),
                        F.avg_pool2d(d2.square(), 16, 16),
                    ], dim=1).reshape(bsz, -1).cpu()
                    mass = x.mean((1, 2))
                    lm, rm = x[:, :, :32].mean((1, 2)), x[:, :, 32:].mean((1, 2))
                    tm, bm = x[:, :32, :].mean((1, 2)), x[:, 32:, :].mean((1, 2))
                    cm = x[:, 16:48, 16:48].mean((1, 2))
                    w = x / (x.sum((1, 2), keepdim=True) + eps)
                    cy, cx = (w * yy[None]).sum((1, 2)), (w * xx[None]).sum((1, 2))
                    sy = ((w * (yy[None] - cy[:, None, None]).square()).sum((1, 2)) + eps).sqrt()
                    sx = ((w * (xx[None] - cx[:, None, None]).square()).sum((1, 2)) + eps).sqrt()
                    eh, ev = d2[:, 0].square().mean((1, 2)), d2[:, 2].square().mean((1, 2))
                    ed1, ed3 = d2[:, 1].square().mean((1, 2)), d2[:, 3].square().mean((1, 2))
                    lay_out[k, s:s + bsz] = torch.stack([
                        mass, (lm - rm) / (lm + rm + eps), (tm - bm) / (tm + bm + eps),
                        (cm - mass) / (mass + eps), cy, cx, sy, sx,
                        (eh - ev) / (eh + ev + eps), (ed1 - ed3) / (ed1 + ed3 + eps),
                    ], dim=1).cpu()
    if with_aux:
        return desc_out, quad_out, p4_out, lay_out
    return desc_out


@torch.no_grad()
def prepare_image_bank(train_bin, device=None, batch_size: int = 512) -> dict:
    """Precompute standardized 9-shift OCF visual descriptors + spatial aux targets (quad, patch4, layout)."""
    dev = _as_device(device)
    raw_d, raw_q, raw_p4, raw_l = _compute_visual_9shift_raw(train_bin, dev, batch_size=batch_size, with_aux=True)

    def _std9(raw):
        m = raw[0].mean(dim=0)
        sd = raw[0].std(dim=0).clamp_min(1e-4)
        return ((raw - m[None, None, :]) / sd[None, None, :]).to(torch.float16), m.float(), sd.float()

    desc9, mean_d, std_d = _std9(raw_d)
    quad9, _, _ = _std9(raw_q)
    patch4_9, _, _ = _std9(raw_p4)
    layout9, _, _ = _std9(raw_l)
    return {
        "desc9": desc9,
        "quad9": quad9,
        "patch4_9": patch4_9,
        "layout9": layout9,
        "mean": mean_d,
        "std": std_d,
        "shifts": SHIFTS_9,
        "dim": 3328,
    }


@torch.no_grad()
def candidate_descriptors(bank: dict, imgs_bin, device=None, batch_size: int = 512) -> torch.Tensor:
    """Compute standardized 9-shift visual descriptors (9, C, 3328) for any candidate glyph set."""
    dev = _as_device(device)
    raw = _compute_visual_9shift_raw(imgs_bin, dev, batch_size=batch_size, with_aux=False)
    mean = bank["mean"].to(dtype=torch.float32, device="cpu")
    std = bank["std"].to(dtype=torch.float32, device="cpu")
    return ((raw - mean[None, None, :]) / std[None, None, :]).to(torch.float16)


# ======================================================================================
# 3. Shared Neural Building Blocks & Covariance Utilities
# ======================================================================================
class FastDilatedConv1d(nn.Module):
    """Exact Conv1d(c_in, c_out, k=3, padding=d, dilation=d) via linear projection on shifted taps."""

    def __init__(self, c_in: int, c_out: int, dilation: int = 1):
        super().__init__()
        self.dilation = int(dilation)
        self.proj = nn.Linear(c_in * 3, c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d, t_len = self.dilation, x.shape[-1]
        xp = F.pad(x, (d, d))
        taps = torch.cat([xp[:, :, :t_len], xp[:, :, d:d + t_len], xp[:, :, 2 * d:2 * d + t_len]], dim=1)
        return self.proj(taps.transpose(1, 2)).transpose(1, 2)


class TemporalAttnPool(nn.Module):
    """Learned attention pooling concatenated with temporal mean pooling: (B, T, C) -> (B, 2*C)."""

    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        w = F.softmax(self.score(h), dim=1)
        return torch.cat([(h * w).sum(dim=1), h.mean(dim=1)], dim=-1)


def apply_cross_day_drift_aug(flat: torch.Tensor, seq: torch.Tensor, n_units: int, drop_p: float = 0.08):
    """Per-unit cross-day drift augmentation (gain, bias, unit dropout) applied BEFORE whitening."""
    bsz = flat.shape[0]
    dev = flat.device
    keep = (torch.rand(bsz, n_units, device=dev) >= drop_p).float() / (1.0 - drop_p)
    gain = torch.empty(bsz, n_units, device=dev).uniform_(0.85, 1.15)
    bias = torch.randn(bsz, n_units, device=dev) * 0.15

    n_bins_flat = flat.shape[1] // n_units
    gain_f = gain.repeat_interleave(n_bins_flat, dim=1)
    bias_f = bias.repeat_interleave(n_bins_flat, dim=1)
    keep_f = keep.repeat_interleave(n_bins_flat, dim=1)
    return (flat * gain_f + bias_f) * keep_f, (seq * gain[:, :, None] + bias[:, :, None]) * keep[:, :, None]


def shrink_cov(S: torch.Tensor, alpha: float = 0.4, eps: float = 1e-4) -> torch.Tensor:
    """Diagonal shrinkage Sigma_a = alpha * S + (1 - alpha) * diag(S) + eps * I."""
    S = 0.5 * (S + S.T)
    diag_s = torch.diag(torch.diag(S).clamp_min(eps))
    sig = float(alpha) * S + (1.0 - float(alpha)) * diag_s
    return sig + float(eps) * torch.eye(S.shape[0], device=S.device, dtype=S.dtype)


def inv_sqrt_spd(Sigma: torch.Tensor, min_eig_ratio: float = 0.05, min_eig: float = 1e-4,
                 trace_normalize: bool = True) -> torch.Tensor:
    """Symmetric inverse square root Sigma^{-1/2} with eigenvalue floor and optional trace scaling."""
    sig = 0.5 * (Sigma.float() + Sigma.float().T)
    eigvals, eigvecs = torch.linalg.eigh(sig)
    med = float(torch.median(eigvals.clamp_min(min_eig)).item())
    ev = eigvals.clamp_min(max(min_eig, min_eig_ratio * med))
    inv_sqrt = (eigvecs * ev.rsqrt().unsqueeze(0)) @ eigvecs.T
    if trace_normalize:
        scale = math.sqrt(float(ev.shape[0]) / float(ev.reciprocal().sum().item()))
        inv_sqrt = inv_sqrt * scale
    return inv_sqrt


@torch.no_grad()
def estimate_noise_cov(flat_trials_list: list, train_idx: np.ndarray):
    """Estimate per-session and pooled within-class single-trial neural noise covariance S_noise."""
    n_sess = len(flat_trials_list)
    flat_dim = flat_trials_list[0].shape[-1]
    per_sess = []
    s_pooled = torch.zeros((flat_dim, flat_dim), dtype=torch.float32)
    for s_idx in range(n_sess):
        ft = torch.as_tensor(flat_trials_list[s_idx][train_idx], dtype=torch.float32)  # (N_tr, R, F)
        n_tr, n_r, f_dim = ft.shape
        res = (ft - ft.mean(dim=1, keepdim=True)).reshape(-1, f_dim)
        S_in = (res.T @ res) / float(max(n_tr * max(n_r - 1, 1), 1))
        per_sess.append(S_in)
        s_pooled += S_in / float(n_sess)
    return per_sess, s_pooled


@torch.no_grad()
def estimate_input_whitening(flat_trials_list: list, train_idx: np.ndarray, alpha: float = 0.4) -> torch.Tensor:
    """Estimate per-slot input whitening W_in = (alpha*S + (1-alpha)*diag(S))^{-1/2} (n_sess+1, F, F)."""
    per_sess, s_pooled = estimate_noise_cov(flat_trials_list, train_idx)
    w_list = [
        inv_sqrt_spd(shrink_cov(S_in, alpha=alpha, eps=0.05), min_eig_ratio=0.10, min_eig=0.05, trace_normalize=True)
        for S_in in per_sess
    ]
    w_list.append(
        inv_sqrt_spd(shrink_cov(s_pooled, alpha=alpha, eps=0.05), min_eig_ratio=0.10, min_eig=0.05, trace_normalize=True)
    )
    return torch.stack(w_list, dim=0)


# ======================================================================================
# 4. Option B+ Models: Brain->Image CLIP (InfoNCE+Aux) & Image->Spikes OCFSpikeEncoder
# ======================================================================================
class BrainCLIPDecoder(nn.Module):
    """Proven Option B Brain->Image CLIP encoder (BiGRU | Temporal Transformer | FastDilated TCN).

    Features:
      - Concatenates raw z-scored flat features with neural-noise-whitened flat features:
            xf_in = [z_flat, z_flat @ W_in]   (dim = raw_flat_dim * 2 = U * 10)
      - Expandable per-slot affine adapters (0..3 train sessions, 4 generic day-invariant, 5+ Task1).
      - Symmetric InfoNCE contrastive head + auxiliary spatial heads (quad 52-D, patch4 144-D, layout 10-D).
      - Learnable log_temp clamped <= 50.0.
    """

    def __init__(
        self,
        n_units: int,
        raw_flat_dim: int,
        img_dim: int = 3328,
        arch: str = "gru",
        n_slots: int = 5,
        emb_dim: int = 256,
        seq_len: int = 21,
    ):
        super().__init__()
        if arch not in ("gru", "transformer", "tcn"):
            raise ValueError(f"Unsupported arch {arch!r}; expected 'gru', 'transformer', or 'tcn'")
        self.n_units = int(n_units)
        self.raw_flat_dim = int(raw_flat_dim)
        self.flat_dim = int(raw_flat_dim) * 2  # [z_flat, z_flat @ W_in] = U * 10
        self.img_dim = int(img_dim)
        self.arch = arch
        self.n_slots = int(n_slots)
        self.emb_dim = int(emb_dim)
        self.seq_len = int(seq_len)

        eye_in = torch.eye(self.raw_flat_dim, dtype=torch.float32).unsqueeze(0).repeat(n_slots, 1, 1)
        self.register_buffer("w_in", eye_in)

        self.s_scale_f = nn.ParameterList([nn.Parameter(torch.ones(self.flat_dim)) for _ in range(n_slots)])
        self.s_bias_f = nn.ParameterList([nn.Parameter(torch.zeros(self.flat_dim)) for _ in range(n_slots)])
        self.s_scale_q = nn.ParameterList([nn.Parameter(torch.ones(n_units, 1)) for _ in range(n_slots)])
        self.s_bias_q = nn.ParameterList([nn.Parameter(torch.zeros(n_units, 1)) for _ in range(n_slots)])
        self.s_emb = nn.ParameterList([nn.Parameter(torch.zeros(32)) for _ in range(n_slots)])

        self.flat_mlp = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(self.flat_dim + 32, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(512, 384),
            nn.LayerNorm(384),
            nn.GELU(),
        )

        if arch == "gru":
            self.seq_in = nn.Sequential(
                nn.Dropout(0.20), nn.Linear(n_units, 192), nn.LayerNorm(192), nn.GELU()
            )
            self.gru = nn.GRU(192, 160, num_layers=2, batch_first=True, bidirectional=True, dropout=0.20)
            self.t_pool = TemporalAttnPool(320)
            self.t_proj = nn.Sequential(
                nn.Dropout(0.25), nn.Linear(640, 384), nn.LayerNorm(384), nn.GELU()
            )
        elif arch == "transformer":
            self.seq_in = nn.Sequential(
                nn.Dropout(0.20), nn.Linear(n_units, 256), nn.LayerNorm(256), nn.GELU()
            )
            self.pos_emb = nn.Parameter(torch.randn(1, seq_len, 256) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=256, nhead=8, dim_feedforward=512, dropout=0.20,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
            self.t_pool = TemporalAttnPool(256)
            self.t_proj = nn.Sequential(
                nn.Dropout(0.25), nn.Linear(512, 384), nn.LayerNorm(384), nn.GELU()
            )
        else:
            self.c1 = FastDilatedConv1d(n_units, 192, dilation=1)
            self.c2 = FastDilatedConv1d(192, 192, dilation=2)
            self.c3 = FastDilatedConv1d(192, 192, dilation=4)
            self.gn1, self.gn2, self.gn3 = nn.GroupNorm(8, 192), nn.GroupNorm(8, 192), nn.GroupNorm(8, 192)
            self.t_pool = TemporalAttnPool(192)
            self.t_proj = nn.Identity()

        trunk_dim = 768
        self.clip_head = nn.Sequential(
            nn.Dropout(0.30), nn.Linear(trunk_dim, 384), nn.LayerNorm(384), nn.GELU(), nn.Linear(384, emb_dim)
        )
        self.quad_head = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(trunk_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 52)
        )
        self.patch4_head = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(trunk_dim, 384), nn.LayerNorm(384), nn.GELU(), nn.Linear(384, 144)
        )
        self.layout_head = nn.Sequential(
            nn.Dropout(0.20), nn.Linear(trunk_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 10)
        )
        self.img_enc = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(img_dim, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(0.25), nn.Linear(512, emb_dim),
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(14.0), dtype=torch.float32))

    def set_input_whitening(self, w_in_all: torch.Tensor):
        self.w_in.copy_(w_in_all.to(self.w_in.device, dtype=torch.float32))

    def add_adapter_slot(self, base_slot: int) -> int:
        base = int(base_slot)
        self.s_scale_f.append(nn.Parameter(self.s_scale_f[base].detach().clone()))
        self.s_bias_f.append(nn.Parameter(self.s_bias_f[base].detach().clone()))
        self.s_scale_q.append(nn.Parameter(self.s_scale_q[base].detach().clone()))
        self.s_bias_q.append(nn.Parameter(self.s_bias_q[base].detach().clone()))
        self.s_emb.append(nn.Parameter(self.s_emb[base].detach().clone()))
        self.w_in = torch.cat([self.w_in, self.w_in[base:base + 1].detach().clone()], dim=0)
        new_slot = self.n_slots
        self.n_slots += 1
        return new_slot

    def slot_parameters(self, slot: int) -> list:
        s = int(slot)
        return [self.s_scale_f[s], self.s_bias_f[s], self.s_scale_q[s], self.s_bias_q[s], self.s_emb[s]]


    def _apply_slot(self, flat: torch.Tensor, seq: torch.Tensor, slot):
        if isinstance(slot, (int, np.integer)):
            s = int(slot)
            xf_w = flat @ self.w_in[s].to(dtype=flat.dtype)
            xf_cat = torch.cat([flat, xf_w], dim=-1)
            xf_a = xf_cat * self.s_scale_f[s] + self.s_bias_f[s]
            xs_a = seq * self.s_scale_q[s] + self.s_bias_q[s]
            se = self.s_emb[s].unsqueeze(0).expand(flat.shape[0], -1)
        else:
            sid = slot.long().to(flat.device)
            xf_w = torch.empty_like(flat)
            for s_val in torch.unique(sid):
                s_int = int(s_val.item())
                m = sid == s_val
                xf_w[m] = (flat[m] @ self.w_in[s_int].to(dtype=flat.dtype)).to(dtype=xf_w.dtype)
            xf_cat = torch.cat([flat, xf_w], dim=-1)
            sf = torch.stack(list(self.s_scale_f), dim=0)[sid]
            bf = torch.stack(list(self.s_bias_f), dim=0)[sid]
            sq = torch.stack(list(self.s_scale_q), dim=0)[sid]
            bq = torch.stack(list(self.s_bias_q), dim=0)[sid]
            se = torch.stack(list(self.s_emb), dim=0)[sid]
            xf_a = xf_cat * sf + bf
            xs_a = seq * sq + bq
        return xf_a, xs_a, se

    def encode_trunk(self, flat: torch.Tensor, seq: torch.Tensor, slot) -> torch.Tensor:
        xf_a, xs_a, se = self._apply_slot(flat, seq, slot)
        hf = self.flat_mlp(torch.cat([xf_a, se], dim=-1))
        if self.arch == "gru":
            h, _ = self.gru(self.seq_in(xs_a.transpose(1, 2)))
            ht = self.t_proj(self.t_pool(h))
        elif self.arch == "transformer":
            x_seq = self.seq_in(xs_a.transpose(1, 2))
            x_seq = x_seq + self.pos_emb[:, :x_seq.shape[1], :]
            ht = self.t_proj(self.t_pool(self.transformer(x_seq)))
        else:
            h = F.gelu(self.gn1(self.c1(F.dropout(xs_a, 0.20, self.training))))
            h = h + F.gelu(self.gn2(self.c2(F.dropout(h, 0.25, self.training))))
            h = h + F.gelu(self.gn3(self.c3(F.dropout(h, 0.25, self.training))))
            ht = self.t_pool(h.transpose(1, 2))
        return torch.cat([hf, ht], dim=-1)

    def encode_brain(self, flat: torch.Tensor, seq: torch.Tensor, slot) -> torch.Tensor:
        return F.normalize(self.clip_head(self.encode_trunk(flat, seq, slot)).float(), dim=-1)

    def encode_brain_all(self, flat: torch.Tensor, seq: torch.Tensor, slot):
        tr = self.encode_trunk(flat, seq, slot)
        return (
            F.normalize(self.clip_head(tr).float(), dim=-1),
            self.quad_head(tr),
            self.patch4_head(tr),
            self.layout_head(tr),
        )

    def encode_img(self, desc: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.img_enc(desc).float(), dim=-1)

    @torch.no_grad()
    def encode_candidates(self, cand_desc, batch_size: int = 512) -> torch.Tensor:
        """Encode candidate descriptors with 9-shift TTA averaging -> unit-normalized (C, D) float32."""
        dev = self.w_in.device
        use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
        cd = cand_desc if isinstance(cand_desc, torch.Tensor) else torch.as_tensor(np.asarray(cand_desc))
        if cd.ndim == 2:
            out = []
            for s in range(0, cd.shape[0], batch_size):
                x = cd[s:s + batch_size].to(device=dev, dtype=torch.float32)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out.append(self.encode_img(x).float())
            return F.normalize(torch.cat(out, dim=0), dim=-1)
        n_sh, n_c, _ = cd.shape
        acc = torch.zeros((n_c, self.emb_dim), dtype=torch.float32, device=dev)
        for k in range(n_sh):
            for s in range(0, n_c, batch_size):
                x = cd[k, s:s + batch_size].to(device=dev, dtype=torch.float32)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    acc[s:s + x.shape[0]] += self.encode_img(x).float()
        return F.normalize(acc / float(n_sh), dim=-1)


class OCFSpikeEncoder(nn.Module):
    """Fast Image(3328-D OCF desc)->Spikes(U*5 Anscombe) Whitened-MSE Encoder.
    Regularized residual MLP (3328 -> 512 -> U*5) with per-slot gain/bias & low-rank deltas."""

    def __init__(self, img_dim: int = 3328, spike_dim: int = 670, hidden_dim: int = 512,
                 n_slots: int = 5, rank: int = 16):
        super().__init__()
        self.img_dim = int(img_dim)
        self.spike_dim = int(spike_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_slots = int(n_slots)
        self.rank = int(rank)

        self.register_buffer("w_04", torch.eye(self.spike_dim, dtype=torch.float32))
        self.in_proj = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(self.img_dim, self.hidden_dim), nn.LayerNorm(self.hidden_dim), nn.GELU()
        )
        self.res_block = nn.Sequential(
            nn.Dropout(0.30), nn.Linear(self.hidden_dim, self.hidden_dim), nn.LayerNorm(self.hidden_dim), nn.GELU(),
            nn.Dropout(0.25), nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.res_norm = nn.LayerNorm(self.hidden_dim)
        self.base_head = nn.Linear(self.hidden_dim, self.spike_dim)

        self.g = nn.ParameterList([nn.Parameter(torch.ones(self.spike_dim)) for _ in range(n_slots)])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(self.spike_dim)) for _ in range(n_slots)])
        self.du = nn.ParameterList([nn.Parameter(torch.randn(self.hidden_dim, self.rank) * 0.02) for _ in range(n_slots)])
        self.dv = nn.ParameterList([nn.Parameter(torch.zeros(self.rank, self.spike_dim)) for _ in range(n_slots)])

    def set_w04(self, w_04: torch.Tensor):
        self.w_04.copy_(w_04.to(self.w_04.device, dtype=torch.float32))

    def add_adapter_slot(self, base_slot: int) -> int:
        base = int(base_slot)
        self.g.append(nn.Parameter(self.g[base].detach().clone()))
        self.b.append(nn.Parameter(self.b[base].detach().clone()))
        self.du.append(nn.Parameter(self.du[base].detach().clone()))
        self.dv.append(nn.Parameter(self.dv[base].detach().clone()))
        ns = self.n_slots
        self.n_slots += 1
        return ns

    def slot_parameters(self, slot: int) -> list:
        s = int(slot)
        return [self.g[s], self.b[s], self.du[s], self.dv[s]]


    def encode_hidden(self, desc: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(desc)
        return self.res_norm(h + self.res_block(h))

    def predict_spikes(self, desc: torch.Tensor, slot, return_base: bool = False):
        h = self.encode_hidden(desc)
        base = self.base_head(h)
        if isinstance(slot, (int, np.integer)):
            s = int(slot)
            out = base * self.g[s] + self.b[s] + (h @ self.du[s]) @ self.dv[s]
        else:
            sid = slot.long().to(desc.device)
            out = torch.empty_like(base, dtype=torch.float32)
            for s_val in torch.unique(sid):
                s_int = int(s_val.item())
                m = sid == s_val
                out[m] = (base[m] * self.g[s_int] + self.b[s_int] + (h[m] @ self.du[s_int]) @ self.dv[s_int]).to(dtype=out.dtype)
        return (out, base) if return_base else out

    @torch.no_grad()
    def encode_candidates(self, cand_desc, slot: int, batch_size: int = 512) -> torch.Tensor:
        """9-shift TTA predicted spikes (C, U*5) float32 on model device."""
        dev = self.w_04.device
        use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
        cd = cand_desc if isinstance(cand_desc, torch.Tensor) else torch.as_tensor(np.asarray(cand_desc))
        s_int = int(slot)
        if cd.ndim == 2:
            outs = []
            for st in range(0, cd.shape[0], batch_size):
                x = cd[st:st + batch_size].to(device=dev, dtype=torch.float32)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    outs.append(self.predict_spikes(x, s_int).float())
            return torch.cat(outs, dim=0)
        n_sh, n_c, _ = cd.shape
        acc = torch.zeros((n_c, self.spike_dim), dtype=torch.float32, device=dev)
        for k in range(n_sh):
            for st in range(0, n_c, batch_size):
                x = cd[k, st:st + batch_size].to(device=dev, dtype=torch.float32)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    acc[st:st + x.shape[0]] += self.predict_spikes(x, s_int).float()
        return acc / float(n_sh)

    @torch.no_grad()
    def encode_hidden_candidates(self, cand_desc, batch_size: int = 512):
        """9-shift TTA penultimate hidden features (C, H) and base_out (C, D) for fast self-train."""
        dev = self.w_04.device
        use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
        cd = cand_desc if isinstance(cand_desc, torch.Tensor) else torch.as_tensor(np.asarray(cand_desc))
        if cd.ndim == 2:
            cd = cd.unsqueeze(0)
        n_sh, n_c, _ = cd.shape
        h_acc = torch.zeros((n_c, self.hidden_dim), dtype=torch.float32, device=dev)
        b_acc = torch.zeros((n_c, self.spike_dim), dtype=torch.float32, device=dev)
        for k in range(n_sh):
            for st in range(0, n_c, batch_size):
                x = cd[k, st:st + batch_size].to(device=dev, dtype=torch.float32)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    h = self.encode_hidden(x).float()
                    b = self.base_head(h).float()
                h_acc[st:st + x.shape[0]] += h
                b_acc[st:st + x.shape[0]] += b
        return h_acc / float(n_sh), b_acc / float(n_sh)


# ======================================================================================
# 5. Calibrated Scoring (1-Param CLIP Tau + Exact Q_07 Eigenbasis Gaussian + Fusion)
# ======================================================================================
def zrow_torch(S: torch.Tensor) -> torch.Tensor:
    """Row-wise z-score standardization in float32."""
    sf = S.float()
    return (sf - sf.mean(dim=1, keepdim=True)) / sf.std(dim=1, keepdim=True).clamp_min(1e-6)


@torch.no_grad()
def clip_scores_from_embeddings(u: torch.Tensor, V: torch.Tensor, tau: float) -> torch.Tensor:
    """Calibrated CLIP log-likelihoods in true nats: tau * zrow(u @ V.T)."""
    sim = F.normalize(u.float(), dim=-1) @ F.normalize(V.float(), dim=-1).T
    return float(tau) * zrow_torch(sim)


@torch.no_grad()
def fit_clip_tau(u: torch.Tensor, V: torch.Tensor, labels: np.ndarray) -> float:
    """Convex 1D NLL fit for scalar temperature tau_clip on held-out val_idx."""
    z = zrow_torch(F.normalize(u.float().cpu(), dim=-1) @ F.normalize(V.float().cpu(), dim=-1).T)
    lab = torch.as_tensor(np.asarray(labels), dtype=torch.long)

    def _nll(tau):
        return float(F.cross_entropy(float(tau) * z, lab).item())

    res = minimize_scalar(_nll, bounds=(0.1, 15.0), method="bounded")
    return float(res.x)


@torch.no_grad()
def fit_spike_calibration(
    y5_val,
    mu_cand,
    val_labels,
    S_noise: torch.Tensor,
    n_val_reps: float = 4.0,
    alpha: float = 0.7,
) -> dict:
    """Exact v40 calibrated Gaussian likelihood in fixed neural noise eigenbasis Q_07:
    Sigma_07 = 0.7*S_noise + 0.3*diag(S_noise) = Q diag(v_eig) Q^T.
    Fits ONLY per-eigenmode scalars (a_k, b_k in [0, 2], H_k) and tunes kappa on held-out val_idx."""
    dev = torch.device("cpu")
    y = _to_f32_tensor(y5_val, dev)
    mu = _to_f32_tensor(mu_cand, dev)
    lab = torch.as_tensor(np.asarray(val_labels), dtype=torch.long)

    Sigma_07 = shrink_cov(S_noise.float().cpu(), alpha=alpha, eps=1e-4)
    v_eig, Q = torch.linalg.eigh(0.5 * (Sigma_07 + Sigma_07.T))
    v_eig = v_eig.clamp_min(1e-4)

    y_tilde = y @ Q                    # (N_val, D)
    mu_tilde = mu @ Q                  # (C, D)
    mu_true = mu_tilde[lab]            # (N_val, D)

    y_mean = y_tilde.mean(dim=0)
    m_mean = mu_true.mean(dim=0)
    yc = y_tilde - y_mean
    mc = mu_true - m_mean
    b = ((yc * mc).mean(dim=0) / ((mc * mc).mean(dim=0) + 1e-4)).clamp(0.0, 2.0)
    a = y_mean - b * m_mean

    res = y_tilde - (a.unsqueeze(0) + b.unsqueeze(0) * mu_true)
    res_var = res.var(dim=0, unbiased=True)
    h_eig = (res_var - v_eig / float(max(n_val_reps, 1.0))).clamp_min(1e-4 * v_eig)

    calib = {
        "mode": "eig", "a": a.float(), "b": b.float(),
        "Q": Q.float(), "v_eig": v_eig.float(), "h_eig": h_eig.float(), "kappa": 1.0,
    }
    mean_tilde = a.unsqueeze(0) + b.unsqueeze(0) * mu_tilde
    grid = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)
    best_k, best_nll = 1.0, float("inf")
    for k_try in grid:
        calib["kappa"] = float(k_try)
        ll = gaussian_scores(y_tilde, None, calib, n_val_reps, cand_mean=mean_tilde)
        nll = float(F.cross_entropy(ll, lab).item())
        if nll < best_nll:
            best_nll, best_k = nll, float(k_try)
    calib["kappa"] = best_k
    return calib


@torch.no_grad()
def gaussian_scores(pred, cand_emb, calib: dict, n_reps, cand_mean=None) -> torch.Tensor:
    """Exact calibrated Gaussian log-likelihood in Q_07 eigenbasis:
        LL(y, c) = -0.5 * sum_k [ (y_tilde_k - mean_tilde_{c,k})^2 / var_k + log(var_k) ]
        where var_k = v_eig_k / n_reps + kappa * h_eig_k.
    If `cand_mean` is provided, both `pred` and `cand_mean` are already in Q_07 eigenbasis.
    Otherwise, projects raw `pred` (y5) and `cand_emb` (mu_c) into Q_07 via calib['Q']."""
    y = pred if isinstance(pred, torch.Tensor) else torch.as_tensor(np.asarray(pred), dtype=torch.float32)
    y = y.float()
    dev = y.device
    v_eig = calib["v_eig"].to(device=dev, dtype=torch.float32)
    h_eig = calib["h_eig"].to(device=dev, dtype=torch.float32)
    kappa = float(calib["kappa"])

    if cand_mean is not None:
        y_t = y
        m_t = _to_f32_tensor(cand_mean, dev)
    else:
        Q = calib["Q"].to(device=dev, dtype=torch.float32)
        a = calib["a"].to(device=dev, dtype=torch.float32)
        b = calib["b"].to(device=dev, dtype=torch.float32)
        y_t = y @ Q
        m_t = a.unsqueeze(0) + b.unsqueeze(0) * (_to_f32_tensor(cand_emb, dev) @ Q)

    n_samples = y_t.shape[0]
    if np.ndim(n_reps) == 0:
        n_val = float(max(float(n_reps), 1.0))
        var = (v_eig / n_val) + kappa * h_eig                     # (D,)
        inv_var = 1.0 / var
        y_q = (y_t * y_t * inv_var).sum(dim=1, keepdim=True)      # (N, 1)
        m_q = (m_t * m_t * inv_var).sum(dim=1).unsqueeze(0)       # (1, C)
        cross = (y_t * inv_var) @ m_t.T                           # (N, C)
        logdet = torch.log(var).sum()
        return -0.5 * (y_q + m_q - 2.0 * cross + logdet)

    n_vec = _to_f32_tensor(n_reps, dev).clamp_min(1.0)
    if n_vec.ndim == 0:
        n_vec = n_vec.expand(n_samples)
    var = (v_eig.unsqueeze(0) / n_vec.unsqueeze(1)) + kappa * h_eig.unsqueeze(0)  # (N, D)
    inv_var = 1.0 / var
    y_q = (y_t * y_t * inv_var).sum(dim=1, keepdim=True)
    m_q = inv_var @ (m_t * m_t).T
    cross = (y_t * inv_var) @ m_t.T
    logdet = torch.log(var).sum(dim=1, keepdim=True)
    return -0.5 * (y_q + m_q - 2.0 * cross + logdet)


def fit_fusion_weights(ll_clip: np.ndarray, ll_enc: np.ndarray, labels: np.ndarray):
    """Optimize non-negative calibrated fusion weights (w_clip, w_enc) minimizing held-out NLL."""
    lc = torch.as_tensor(ll_clip, dtype=torch.float32)
    le = torch.as_tensor(ll_enc, dtype=torch.float32)
    lab = torch.as_tensor(np.asarray(labels), dtype=torch.long)
    # 2D convex optimization in log-parameterized positive weights
    params = torch.zeros(2, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([params], lr=0.5, max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        w = F.softplus(params)
        loss = F.cross_entropy(w[0] * lc + w[1] * le, lab) + 1e-4 * (w[0] ** 2 + w[1] ** 2)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        w = F.softplus(params).cpu().numpy()
    return float(w[0]), float(w[1])


def eval_340way_top1(ll: np.ndarray, labels: np.ndarray, n_way: int = 340, seed: int = 0) -> float:
    """Evaluate Task-1-like 340-way Top-1 accuracy on held-out val samples (val_idx + random distractors)."""
    n_classes = ll.shape[1]
    uniq_val = np.unique(labels)
    if n_classes <= n_way:
        return float((ll.argmax(axis=1) == labels).mean())
    rng = np.random.default_rng(seed)
    if len(uniq_val) >= n_way:
        sub = np.sort(uniq_val[:n_way])
        keep = np.isin(labels, sub)
        ll_s, lab_s = ll[keep][:, sub], labels[keep]
    else:
        others = np.setdiff1d(np.arange(n_classes), uniq_val, assume_unique=True)
        extra = rng.choice(others, size=n_way - len(uniq_val), replace=False)
        sub = np.sort(np.concatenate([uniq_val, extra]))
        ll_s, lab_s = ll[:, sub], labels
    remap = np.searchsorted(sub, lab_s)
    return float((ll_s.argmax(axis=1) == remap).mean())


def _resolve_clip_calib(ens: dict, m_idx: int, slot: int) -> dict:
    if int(slot) == int(ens.get("generic_slot", 4)) and ens.get("clip_calibs_generic"):
        return ens["clip_calibs_generic"][m_idx]
    return ens["clip_calibs"][m_idx]


def _resolve_enc_calib(ens: dict, e_idx: int, slot: int) -> dict:
    if int(slot) == int(ens.get("generic_slot", 4)) and ens.get("enc_calibs_generic"):
        return ens["enc_calibs_generic"][e_idx]
    return ens["enc_calibs"][e_idx]


def block_features(blk: dict, ens: dict, slot: int):
    """Build (flat, seq) float32 tensors for a test block (auto stats='self' for generic_slot)."""
    s = int(slot)
    if s == int(ens.get("generic_slot", 4)):
        stats = "self"
    else:
        base_s = int(ens.get("slot_to_base", {}).get(s, s))
        stats = ens["stats"][base_s]
    if "ans42" in blk and "ans10" in blk:
        flat, seq = build_features_v2(blk["ans42"], blk["ans10"], stats=stats, is_anscombe=True)
    else:
        flat, seq = build_features_v2(blk["c42"], blk["c10"], stats=stats, is_anscombe=False)
    return torch.from_numpy(flat), torch.from_numpy(seq)


@torch.no_grad()
def _encode_clip_batched(model: BrainCLIPDecoder, flat, seq, slot: int, batch_size: int = 512) -> torch.Tensor:
    dev = model.w_in.device
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    fl = flat if isinstance(flat, torch.Tensor) else torch.as_tensor(np.asarray(flat))
    sq = seq if isinstance(seq, torch.Tensor) else torch.as_tensor(np.asarray(seq))
    outs = []
    model.eval()
    for st in range(0, fl.shape[0], batch_size):
        xf = fl[st:st + batch_size].to(device=dev, dtype=torch.float32)
        xs = sq[st:st + batch_size].to(device=dev, dtype=torch.float32)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            outs.append(model.encode_brain(xf, xs, int(slot)).float())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def clip_member_embeddings(ens: dict, flat, seq, slot: int, cand_desc, batch_size: int = 512) -> list:
    """Return per-CLIP-member dict(u=(N,D), V=(C,D), tau_4, tau_1, arch) for 4-sess CLIP EB & scoring."""
    s = int(slot)
    results = []
    for m_idx, model in enumerate(ens["clip_models"]):
        calib = _resolve_clip_calib(ens, m_idx, s)
        u = _encode_clip_batched(model, flat, seq, s, batch_size=batch_size)
        V = model.encode_candidates(cand_desc, batch_size=batch_size)
        results.append({
            "u": u, "V": V, "tau_4": float(calib["tau_4"]), "tau_1": float(calib["tau_1"]),
            "arch": model.arch,
        })
    return results


@torch.no_grad()
def enc_member_outputs(ens: dict, flat, slot: int, cand_desc, batch_size: int = 512) -> list:
    """Return per-OCFSpikeEncoder dict(pred=(N,D) in Q_07, mean=(C,D) in Q_07, pred_raw, g, b, calib)."""
    s = int(slot)
    fl = flat if isinstance(flat, torch.Tensor) else torch.as_tensor(np.asarray(flat))
    results = []
    for e_idx, model in enumerate(ens["enc_models"]):
        dev = model.w_04.device
        model.eval()
        calib = _resolve_enc_calib(ens, e_idx, s)
        Q = calib["Q"].to(device=dev, dtype=torch.float32)
        a = calib["a"].to(device=dev, dtype=torch.float32)
        b = calib["b"].to(device=dev, dtype=torch.float32)
        y_raw = fl.to(device=dev, dtype=torch.float32)
        mu_c = model.encode_candidates(cand_desc, s, batch_size=batch_size)
        pred_tilde = y_raw @ Q
        mean_tilde = a.unsqueeze(0) + b.unsqueeze(0) * (mu_c @ Q)
        results.append({
            "pred": pred_tilde,
            "mean": mean_tilde,
            "pred_raw": y_raw,
            "g": model.g[s].detach().clone(),
            "b": model.b[s].detach().clone(),
            "calib": calib,
        })
    return results


@torch.no_grad()
def member_outputs(ens: dict, flat, seq, slot: int, cand_desc, batch_size: int = 512) -> list:
    """Backward-compatible alias returning spike-space encoder member outputs for mice2 EB."""
    return enc_member_outputs(ens, flat, slot, cand_desc, batch_size=batch_size)


def _select_tau_vec(tau_4: float, tau_1: float, n_reps, n_samples: int, dev: torch.device):
    if np.ndim(n_reps) == 0:
        return float(tau_1 if float(n_reps) <= 1.0 else tau_4)
    nv = _to_f32_tensor(n_reps, dev)
    return torch.where(nv <= 1.0, float(tau_1), float(tau_4)).unsqueeze(1)


@torch.no_grad()
def component_scores(ens: dict, flat, seq, slot: int, cand_desc, n_reps,
                     batch_size: int = 512) -> dict:
    """Compute separate calibrated log-likelihoods for CLIP, OCFSpikeEncoder, and Fused blend."""
    s = int(slot)
    is_gen = (s == int(ens.get("generic_slot", 4)))
    w_clip, w_enc = ens["fusion_generic"] if is_gen else ens["fusion_session"]

    clip_outs = clip_member_embeddings(ens, flat, seq, s, cand_desc, batch_size=batch_size)
    ll_clip_acc = None
    for co in clip_outs:
        tau = _select_tau_vec(co["tau_4"], co["tau_1"], n_reps, co["u"].shape[0], co["u"].device)
        z = zrow_torch(co["u"] @ co["V"].T)
        ll = (z * tau).cpu()
        ll_clip_acc = ll if ll_clip_acc is None else (ll_clip_acc + ll)
    ll_clip = (ll_clip_acc / float(max(len(clip_outs), 1))).numpy().astype(np.float32)

    enc_outs = enc_member_outputs(ens, flat, s, cand_desc, batch_size=batch_size)
    ll_enc_acc = None
    for eo in enc_outs:
        ll = gaussian_scores(eo["pred"], None, eo["calib"], n_reps, cand_mean=eo["mean"]).cpu()
        ll_enc_acc = ll if ll_enc_acc is None else (ll_enc_acc + ll)
    ll_enc = (ll_enc_acc / float(max(len(enc_outs), 1))).numpy().astype(np.float32)

    ll_fused = (float(w_clip) * ll_clip + float(w_enc) * ll_enc).astype(np.float32)
    return {
        "ll_clip": ll_clip, "ll_enc": ll_enc, "ll_fused": ll_fused,
        "w_clip": float(w_clip), "w_enc": float(w_enc),
    }


@torch.no_grad()
def ensemble_scores(ens: dict, flat, seq, slot: int, cand_desc, n_reps,
                    batch_size: int = 512) -> np.ndarray:
    """Compute fused calibrated log-likelihood matrix (N, C) float32 numpy."""
    return component_scores(ens, flat, seq, slot, cand_desc, n_reps, batch_size=batch_size)["ll_fused"]


@torch.no_grad()
def proxy_scores(ens: dict, n_reps: int = 4, slot_kind: str = "session") -> dict:
    """Held-out fused proxy log-likelihoods for Task 2/3 temperature fitting & gray-vs-crisp check."""
    if slot_kind not in ("session", "generic"):
        raise ValueError(f"slot_kind must be 'session' or 'generic', got {slot_kind!r}")
    use_single = int(n_reps) <= 1
    key = f"{slot_kind}_{'1' if use_single else '4'}"
    w_clip, w_enc = ens["fusion_generic"] if slot_kind == "generic" else ens["fusion_session"]
    clip_cache = ens.get("_clip_proxy_cache", [])
    enc_cache = ens.get("_enc_proxy_cache", [])
    n_shared = min(len(clip_cache), len(enc_cache))
    if n_shared == 0:
        raise RuntimeError("Missing proxy caches in ens; build with train_ensemble().")

    ll_c_parts, ll_e_parts, idx_parts, sess_parts = [], [], [], []
    for i in range(n_shared):
        ce = clip_cache[i]
        ee = enc_cache[i]
        ll_c_parts.append(ce[key])
        ll_e_parts.append(ee[key])
        idx_parts.append(ce[f"labels_{'1' if use_single else '4'}"])
        sess_parts.append(ce[f"sess_{'1' if use_single else '4'}"])

    ll_clip = np.concatenate(ll_c_parts, axis=0).astype(np.float32)
    ll_enc = np.concatenate(ll_e_parts, axis=0).astype(np.float32)
    return {
        "loglik": (float(w_clip) * ll_clip + float(w_enc) * ll_enc).astype(np.float32),
        "ll_clip": ll_clip,
        "ll_enc": ll_enc,
        "true_idx": np.concatenate(idx_parts, axis=0).astype(np.int64),
        "session": np.concatenate(sess_parts, axis=0).astype(np.int64),
    }


# ======================================================================================
# 6. Ensemble Training (InfoNCE+Aux CLIP + Pure Whitened-MSE OCFSpikeEncoder, v3_ Ckpts)
# ======================================================================================
@torch.no_grad()
def _ema_update(ema_state: dict, model: nn.Module, decay: float = 0.96):
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            ema_state[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)
        else:
            ema_state[k].copy_(v)


def _train_one_clip_member(
    arch: str,
    member_idx: int,
    n_units: int,
    flat_trials_cpu: list,
    tr_fl_dev: list,
    tr_sq_dev: list,
    avg_fl_dev: list,
    avg_sq_dev: list,
    bank: dict,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    device: torch.device,
    epochs: int = 60,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    weight_decay: float = 0.10,
    emb_dim: int = 256,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    n_sess = len(tr_fl_dev)
    generic_slot = n_sess
    n_reps_tr = int(tr_fl_dev[0].shape[1])
    raw_flat_dim = int(tr_fl_dev[0].shape[-1])
    desc9_cpu = bank["desc9"].cpu()
    img_dim = int(desc9_cpu.shape[-1])

    model = BrainCLIPDecoder(
        n_units=n_units, raw_flat_dim=raw_flat_dim, img_dim=img_dim,
        arch=arch, n_slots=n_sess + 1, emb_dim=emb_dim,
    ).to(device)
    w_in_all = estimate_input_whitening(flat_trials_cpu, train_idx, alpha=0.4)
    model.set_input_whitening(w_in_all)

    desc9_dev = desc9_cpu.to(device=device, dtype=torch.float16)
    quad9_dev = bank["quad9"].to(device=device, dtype=torch.float16)
    p4_9_dev = bank["patch4_9"].to(device=device, dtype=torch.float16)
    lay9_dev = bank["layout9"].to(device=device, dtype=torch.float16)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(epochs), 1), eta_min=1e-5)

    tr_idx_t = torch.as_tensor(train_idx, dtype=torch.long, device=device)
    n_tr = int(len(train_idx))
    ema_state = None
    ema_start = max(1, int(epochs) // 2)
    last_loss = 0.0

    for ep in range(1, int(epochs) + 1):
        model.train()
        ep_loss_sum, ep_steps = 0.0, 0
        for sid in rng.permutation(n_sess):
            sid = int(sid)
            # Unique character IDs per batch so InfoNCE has ZERO duplicate-char false negatives
            perm = torch.randperm(n_tr, device=device)
            for st in range(0, n_tr, batch_size):
                c_b = tr_idx_t[perm[st:st + batch_size]]
                bsz = int(c_b.shape[0])
                if bsz < 2:
                    continue
                use_avg = torch.rand(bsz, device=device) < 0.5
                r_b = torch.randint(0, n_reps_tr, (bsz,), device=device)

                xf = torch.empty((bsz, raw_flat_dim), device=device, dtype=torch.float32)
                xs = torch.empty((bsz, n_units, 21), device=device, dtype=torch.float32)
                if torch.any(use_avg):
                    n_a = int(use_avg.sum().item())
                    xf[use_avg] = avg_fl_dev[sid][c_b[use_avg]].float() + 0.20 * torch.randn(n_a, raw_flat_dim, device=device)
                    xs[use_avg] = avg_sq_dev[sid][c_b[use_avg]].float() + 0.20 * torch.randn(n_a, n_units, 21, device=device)
                m_one = ~use_avg
                if torch.any(m_one):
                    n_o = int(m_one.sum().item())
                    xf[m_one] = tr_fl_dev[sid][c_b[m_one], r_b[m_one]].float() + 0.30 * torch.randn(n_o, raw_flat_dim, device=device)
                    xs[m_one] = tr_sq_dev[sid][c_b[m_one], r_b[m_one]].float() + 0.30 * torch.randn(n_o, n_units, 21, device=device)

                slot_b = torch.full((bsz,), sid, dtype=torch.long, device=device)
                m_gen = torch.rand(bsz, device=device) < 0.25
                if torch.any(m_gen):
                    # Cross-day drift aug applied BEFORE whitening inside _apply_slot
                    xf_g, xs_g = apply_cross_day_drift_aug(xf[m_gen], xs[m_gen], n_units)
                    xf[m_gen], xs[m_gen] = xf_g, xs_g
                    slot_b[m_gen] = generic_slot

                k_sh = torch.randint(0, desc9_dev.shape[0], (bsz,), device=device)
                desc_b = desc9_dev[k_sh, c_b].float()
                quad_b = quad9_dev[k_sh, c_b].float()
                p4_b = p4_9_dev[k_sh, c_b].float()
                lay_b = lay9_dev[k_sh, c_b].float()

                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    u, qp, pp, lp = model.encode_brain_all(xf, xs, slot_b)
                    v = model.encode_img(desc_b)
                logits = model.log_temp.exp().clamp(max=50.0) * (u.float() @ v.float().T)
                labels = torch.arange(bsz, device=device)
                loss_clip = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
                loss_aux = (
                    0.25 * F.mse_loss(qp.float(), quad_b)
                    + 0.25 * F.mse_loss(pp.float(), p4_b)
                    + 0.20 * F.mse_loss(lp.float(), lay_b)
                )
                loss = loss_clip + loss_aux
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                ep_loss_sum += float(loss.item())
                ep_steps += 1
                if ep > ema_start:
                    if ema_state is None:
                        ema_state = {k: v.detach().clone().float() if v.is_floating_point() else v.detach().clone()
                                     for k, v in model.state_dict().items()}
                    else:
                        _ema_update(ema_state, model, decay=0.96)
        last_loss = ep_loss_sum / max(ep_steps, 1)
        sched.step()


    if ema_state is not None:
        model.load_state_dict(ema_state, strict=True)
    model.eval()

    cand_V = model.encode_candidates(desc9_cpu).cpu()  # (C, emb_dim)
    n_val = len(val_idx)
    val_t = torch.as_tensor(val_idx, dtype=torch.long, device=device)

    u_s4 = torch.empty((n_val, n_sess, emb_dim), dtype=torch.float32)
    u_g4 = torch.empty((n_val, n_sess, emb_dim), dtype=torch.float32)
    u_s1 = torch.empty((n_val, n_sess, n_reps_tr, emb_dim), dtype=torch.float32)
    u_g1 = torch.empty((n_val, n_sess, n_reps_tr, emb_dim), dtype=torch.float32)
    with torch.no_grad():
        for sid in range(n_sess):
            fl_a, sq_a = avg_fl_dev[sid][val_t].float(), avg_sq_dev[sid][val_t].float()
            u_s4[:, sid] = _encode_clip_batched(model, fl_a, sq_a, sid).cpu()
            u_g4[:, sid] = _encode_clip_batched(model, fl_a, sq_a, generic_slot).cpu()
            for r in range(n_reps_tr):
                fl_r, sq_r = tr_fl_dev[sid][val_t, r].float(), tr_sq_dev[sid][val_t, r].float()
                u_s1[:, sid, r] = _encode_clip_batched(model, fl_r, sq_r, sid).cpu()
                u_g1[:, sid, r] = _encode_clip_batched(model, fl_r, sq_r, generic_slot).cpu()

    lab_4 = np.repeat(val_idx, n_sess).astype(np.int64)
    sess_4 = np.tile(np.arange(n_sess, dtype=np.int64), n_val)
    lab_1 = np.repeat(val_idx, n_sess * n_reps_tr).astype(np.int64)
    sess_1 = np.tile(np.repeat(np.arange(n_sess, dtype=np.int64), n_reps_tr), n_val)

    tau_s4 = fit_clip_tau(u_s4.reshape(-1, emb_dim), cand_V, lab_4)
    tau_s1 = fit_clip_tau(u_s1.reshape(-1, emb_dim), cand_V, lab_1)
    tau_g4 = fit_clip_tau(u_g4.reshape(-1, emb_dim), cand_V, lab_4)
    tau_g1 = fit_clip_tau(u_g1.reshape(-1, emb_dim), cand_V, lab_1)

    ll_s4 = clip_scores_from_embeddings(u_s4.reshape(-1, emb_dim), cand_V, tau_s4).numpy().astype(np.float32)
    ll_g4 = clip_scores_from_embeddings(u_g4.reshape(-1, emb_dim), cand_V, tau_g4).numpy().astype(np.float32)
    ll_s1 = clip_scores_from_embeddings(u_s1.reshape(-1, emb_dim), cand_V, tau_s1).numpy().astype(np.float32)
    ll_g1 = clip_scores_from_embeddings(u_g1.reshape(-1, emb_dim), cand_V, tau_g1).numpy().astype(np.float32)

    calib_s = {"tau_4": tau_s4, "tau_1": tau_s1}
    calib_g = {"tau_4": tau_g4, "tau_1": tau_g1}
    diag = {
        "member": int(member_idx), "arch": arch, "n_val": int(n_val), "last_loss": float(last_loss),
        "val_top1_session": float((ll_s4.argmax(axis=1) == lab_4).mean()),
        "val_top1_generic": float((ll_g4.argmax(axis=1) == lab_4).mean()),
        "val_top1_340": eval_340way_top1(ll_s4, lab_4, 340, seed=member_idx),
        "tau_4": float(tau_s4), "tau_1": float(tau_s1), "tau_gen_4": float(tau_g4),
    }
    proxy_entry = {
        "val_idx": np.asarray(val_idx, dtype=np.int64),
        "session_4": ll_s4, "session_1": ll_s1, "generic_4": ll_g4, "generic_1": ll_g1,
        "labels_4": lab_4, "sess_4": sess_4, "labels_1": lab_1, "sess_1": sess_1,
    }
    return model, calib_s, calib_g, proxy_entry, diag


def _train_one_enc_member(
    enc_idx: int,
    flat_trials_cpu: list,
    tr_fl_dev: list,
    avg_fl_dev: list,
    desc9_cpu: torch.Tensor,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 2.0e-3,
    weight_decay: float = 0.05,
    l2_delta: float = 1e-2,
    seed: int = 1000,
):
    """Train one OCFSpikeEncoder seed via 100% pure neural Whitened MSE (Sigma_04 = 0.4*S + 0.6*diag(S))
    and fit exact v40 neural-eigenbasis Q_07 Gaussian calibration on held-out val_idx."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_sess = len(avg_fl_dev)
    generic_slot = n_sess
    n_reps_tr = int(tr_fl_dev[0].shape[1])
    spike_dim = int(avg_fl_dev[0].shape[-1])
    img_dim = int(desc9_cpu.shape[-1])

    _, S_noise = estimate_noise_cov(flat_trials_cpu, train_idx)
    Sigma_04 = shrink_cov(S_noise, alpha=0.4, eps=1e-4)
    W_04 = inv_sqrt_spd(Sigma_04, min_eig_ratio=0.05, min_eig=1e-4, trace_normalize=True)

    model = OCFSpikeEncoder(img_dim=img_dim, spike_dim=spike_dim, hidden_dim=512, n_slots=n_sess + 1, rank=16).to(device)
    model.set_w04(W_04)
    w04_dev = model.w_04

    desc9_dev = desc9_cpu.to(device=device, dtype=torch.float16)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(epochs), 1), eta_min=1e-5)

    tr_c_all = torch.as_tensor(np.repeat(train_idx, n_sess), dtype=torch.long, device=device)
    tr_s_all = torch.as_tensor(np.tile(np.arange(n_sess), len(train_idx)), dtype=torch.long, device=device)
    n_pairs = int(tr_c_all.shape[0])

    model.train()
    for _ in range(int(epochs)):
        perm = torch.randperm(n_pairs, device=device)
        for st in range(0, n_pairs, batch_size):
            idx_p = perm[st:st + batch_size]
            c_b, s_b = tr_c_all[idx_p], tr_s_all[idx_p]
            bsz = int(c_b.shape[0])
            y5 = torch.empty((bsz, spike_dim), device=device, dtype=torch.float32)
            for sid in range(n_sess):
                m = s_b == sid
                if torch.any(m):
                    y5[m] = avg_fl_dev[sid][c_b[m]].float()
            k_sh = torch.randint(0, desc9_dev.shape[0], (bsz,), device=device)
            desc_b = desc9_dev[k_sh, c_b].float()

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                y_hat, base_out = model.predict_spikes(desc_b, s_b, return_base=True)
            diff_s = (y_hat.float() - y5) @ w04_dev
            diff_b = (base_out.float() - y5) @ w04_dev
            loss_mse = diff_s.square().mean() + 0.25 * diff_b.square().mean()
            reg_d = sum(
                (model.g[s] - 1.0).square().mean() + model.b[s].square().mean()
                + model.du[s].square().mean() + model.dv[s].square().mean()
                for s in range(n_sess + 1)
            ) / float(n_sess + 1)
            loss = loss_mse + float(l2_delta) * reg_d
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()


    model.eval()
    n_val = len(val_idx)
    val_t = torch.as_tensor(val_idx, dtype=torch.long, device=device)
    with torch.no_grad():
        mu_sess = [model.encode_candidates(desc9_cpu, sid).cpu() for sid in range(n_sess)]
        mu_gen = model.encode_candidates(desc9_cpu, generic_slot).cpu()

    y4_list = [avg_fl_dev[sid][val_t].float().cpu() for sid in range(n_sess)]
    y1_list = [tr_fl_dev[sid][val_t].float().cpu() for sid in range(n_sess)]  # (n_val, R, D)
    y4_all = torch.stack(y4_list, dim=1).reshape(n_val * n_sess, spike_dim)
    lab_4 = np.repeat(val_idx, n_sess).astype(np.int64)
    sess_4 = np.tile(np.arange(n_sess, dtype=np.int64), n_val)
    lab_1 = np.repeat(val_idx, n_sess * n_reps_tr).astype(np.int64)
    sess_1 = np.tile(np.repeat(np.arange(n_sess, dtype=np.int64), n_reps_tr), n_val)

    # Fit shared Q_07 eigenbasis calibration for session slots (aligning each session's y to its mu_sess)
    # Using average session mu_bar for candidate template; per-session scoring uses each session's mu_sess[sid]
    mu_bar = torch.stack(mu_sess, dim=0).mean(dim=0)
    calib_s = fit_spike_calibration(y4_all, mu_bar, lab_4, S_noise, n_val_reps=n_reps_tr, alpha=0.7)
    calib_g = fit_spike_calibration(y4_all, mu_gen, lab_4, S_noise, n_val_reps=n_reps_tr, alpha=0.7)

    # Score held-out val_idx per session using each session's own readout mu_sess[sid]
    ll_s4 = np.empty((n_val, n_sess, mu_bar.shape[0]), dtype=np.float32)
    ll_s1 = np.empty((n_val, n_sess, n_reps_tr, mu_bar.shape[0]), dtype=np.float32)
    ll_g4 = np.empty((n_val, n_sess, mu_bar.shape[0]), dtype=np.float32)
    ll_g1 = np.empty((n_val, n_sess, n_reps_tr, mu_bar.shape[0]), dtype=np.float32)
    for sid in range(n_sess):
        ll_s4[:, sid] = gaussian_scores(y4_list[sid], mu_sess[sid], calib_s, n_reps_tr).numpy()
        ll_g4[:, sid] = gaussian_scores(y4_list[sid], mu_gen, calib_g, n_reps_tr).numpy()
        for r in range(n_reps_tr):
            ll_s1[:, sid, r] = gaussian_scores(y1_list[sid][:, r], mu_sess[sid], calib_s, 1).numpy()
            ll_g1[:, sid, r] = gaussian_scores(y1_list[sid][:, r], mu_gen, calib_g, 1).numpy()

    ll_s4_f = ll_s4.reshape(-1, mu_bar.shape[0])
    ll_g4_f = ll_g4.reshape(-1, mu_bar.shape[0])
    ll_s1_f = ll_s1.reshape(-1, mu_bar.shape[0])
    ll_g1_f = ll_g1.reshape(-1, mu_bar.shape[0])

    diag = {
        "enc_idx": int(enc_idx), "n_val": int(n_val),
        "val_top1_session": float((ll_s4_f.argmax(axis=1) == lab_4).mean()),
        "val_top1_generic": float((ll_g4_f.argmax(axis=1) == lab_4).mean()),
        "val_top1_340": eval_340way_top1(ll_s4_f, lab_4, 340, seed=enc_idx),
        "kappa_session": float(calib_s["kappa"]),
        "kappa_generic": float(calib_g["kappa"]),
        "b_active_frac": float((calib_s["b"] > 0.05).float().mean().item()),
    }
    proxy_entry = {
        "val_idx": np.asarray(val_idx, dtype=np.int64),
        "session_4": ll_s4_f, "session_1": ll_s1_f, "generic_4": ll_g4_f, "generic_1": ll_g1_f,
        "labels_4": lab_4, "sess_4": sess_4, "labels_1": lab_1, "sess_1": sess_1,
    }
    return model, calib_s, calib_g, proxy_entry, diag


def train_ensemble(
    mouse: str,
    n_units: int,
    sess_counts: list,
    bank: dict,
    device=None,
    ckpt_dir=None,
    archs=("gru", "transformer", "tcn", "gru", "transformer", "tcn"),
    epochs: int = 60,
    enc_seeds: int = 3,
    enc_epochs: int = 35,
    smoke_test: bool = False,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    weight_decay: float = 0.10,
    emb_dim: int = 256,
    seed: int = 42,
) -> dict:
    """Train Option B+ hybrid ensemble: InfoNCE+Aux CLIP (BiGRU/Transformer/TCN) + Whitened-MSE
    OCFSpikeEncoder with Q_07 eigenbasis calibration, zero-leakage fusion, and v3_ checkpointing."""
    dev = _as_device(device)
    n_sess = len(sess_counts)
    n_classes = int(sess_counts[0]["c42"].shape[0])
    if smoke_test:
        epochs = min(int(epochs), 2)
        enc_epochs = min(int(enc_epochs), 3)
        enc_seeds = min(int(enc_seeds), 1)
        batch_size = min(int(batch_size), 128)

    stats = [fit_session_stats(sc["c42"], sc["c10"]) for sc in sess_counts]
    flat_trials_cpu, tr_fl_dev, tr_sq_dev, avg_fl_dev, avg_sq_dev = [], [], [], [], []
    for sid, sc in enumerate(sess_counts):
        a42 = anscombe(sc["c42"])
        a10 = anscombe(sc["c10"])
        fl_tr, sq_tr = build_features_v2(a42, a10, stats=stats[sid], is_anscombe=True)
        fl_av, sq_av = build_features_v2(a42.mean(axis=1), a10.mean(axis=1), stats=stats[sid], is_anscombe=True)
        flat_trials_cpu.append(fl_tr)
        tr_fl_dev.append(torch.from_numpy(fl_tr).to(device=dev, dtype=torch.float16))
        tr_sq_dev.append(torch.from_numpy(sq_tr).to(device=dev, dtype=torch.float16))
        avg_fl_dev.append(torch.from_numpy(fl_av).to(device=dev, dtype=torch.float16))
        avg_sq_dev.append(torch.from_numpy(sq_av).to(device=dev, dtype=torch.float16))

    desc9_cpu = bank["desc9"].cpu()
    raw_flat_dim = int(flat_trials_cpu[0].shape[-1])
    img_dim = int(desc9_cpu.shape[-1])

    rng = np.random.default_rng(seed)
    perm_cls = rng.permutation(n_classes)
    fold_sz = max(1, n_classes // 10)
    ckpt_root = Path(ckpt_dir) if ckpt_dir is not None else None
    if ckpt_root is not None:
        ckpt_root.mkdir(parents=True, exist_ok=True)

    def _fold_split(idx: int):
        f0 = (idx * fold_sz) % n_classes
        v_idx = np.sort(perm_cls[f0:min(f0 + fold_sz, n_classes)])
        mask = np.zeros(n_classes, dtype=bool)
        mask[v_idx] = True
        return np.where(~mask)[0], v_idx


    # 1. Train / load Brain->Image CLIP ensemble (v3_ prefix)
    clip_models, clip_calibs_s, clip_calibs_g, clip_cache, clip_diag = [], [], [], [], []
    for m_idx, arch in enumerate(archs):
        t0 = time.time()
        train_idx, val_idx = _fold_split(m_idx)
        ckpt_path = ckpt_root / f"v3_{mouse}_clip_m{m_idx}_{arch}_ep{epochs}.pt" if ckpt_root else None
        if ckpt_path is not None and ckpt_path.exists():
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = BrainCLIPDecoder(
                n_units=n_units, raw_flat_dim=raw_flat_dim, img_dim=img_dim,
                arch=arch, n_slots=n_sess + 1, emb_dim=int(ck["emb_dim"]),
            ).to(dev)
            model.load_state_dict(ck["model_state"])
            model.eval()
            calib_s, calib_g, p_entry, diag = ck["calib_s"], ck["calib_g"], ck["proxy_entry"], ck["diag"]
            print(f"[{mouse}] Loaded {ckpt_path.name} | 2748w={diag['val_top1_session']:.3f} "
                  f"340w={diag['val_top1_340']:.3f} tau={diag['tau_4']:.2f}", flush=True)
        else:
            model, calib_s, calib_g, p_entry, diag = _train_one_clip_member(
                arch=arch, member_idx=m_idx, n_units=n_units, flat_trials_cpu=flat_trials_cpu,
                tr_fl_dev=tr_fl_dev, tr_sq_dev=tr_sq_dev, avg_fl_dev=avg_fl_dev, avg_sq_dev=avg_sq_dev,
                bank=bank, train_idx=train_idx, val_idx=val_idx, device=dev,
                epochs=epochs, batch_size=batch_size, lr=lr, weight_decay=weight_decay,
                emb_dim=emb_dim, seed=seed + 101 * m_idx,
            )
            print(f"[{mouse}] CLIP m{m_idx} ({arch}, ep={epochs}) {time.time()-t0:.1f}s | "
                  f"2748w sess={diag['val_top1_session']:.3f} gen={diag['val_top1_generic']:.3f} "
                  f"340w={diag['val_top1_340']:.3f} tau=({diag['tau_4']:.2f},{diag['tau_1']:.2f})", flush=True)
            if ckpt_path is not None:
                torch.save({
                    "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
                    "calib_s": calib_s, "calib_g": calib_g, "proxy_entry": p_entry,
                    "diag": diag, "emb_dim": emb_dim,
                }, ckpt_path)
        clip_models.append(model)
        clip_calibs_s.append(calib_s)
        clip_calibs_g.append(calib_g)
        clip_cache.append(p_entry)
        clip_diag.append(diag)

    # 2. Train / load Image(OCF-desc)->Spikes OCFSpikeEncoder ensemble (v3_ prefix, same held-out folds)
    enc_models, enc_calibs_s, enc_calibs_g, enc_cache, enc_diag = [], [], [], [], []
    for e_idx in range(int(enc_seeds)):
        t0 = time.time()
        train_idx, val_idx = _fold_split(e_idx)
        ckpt_path = ckpt_root / f"v3_{mouse}_enc_e{e_idx}_ep{enc_epochs}.pt" if ckpt_root else None
        if ckpt_path is not None and ckpt_path.exists():
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = OCFSpikeEncoder(
                img_dim=img_dim, spike_dim=raw_flat_dim, hidden_dim=512, n_slots=n_sess + 1, rank=16
            ).to(dev)
            model.load_state_dict(ck["model_state"])
            model.eval()
            calib_s, calib_g, p_entry, diag = ck["calib_s"], ck["calib_g"], ck["proxy_entry"], ck["diag"]
            print(f"[{mouse}] Loaded {ckpt_path.name} | 2748w={diag['val_top1_session']:.3f} "
                  f"340w={diag['val_top1_340']:.3f} kappa={diag['kappa_session']:.2f}", flush=True)
        else:
            model, calib_s, calib_g, p_entry, diag = _train_one_enc_member(
                enc_idx=e_idx, flat_trials_cpu=flat_trials_cpu, tr_fl_dev=tr_fl_dev,
                avg_fl_dev=avg_fl_dev, desc9_cpu=desc9_cpu, train_idx=train_idx, val_idx=val_idx,
                device=dev, epochs=enc_epochs, batch_size=batch_size, seed=seed + 1000 + 73 * e_idx,
            )
            print(f"[{mouse}] OCF->Spikes e{e_idx} (ep={enc_epochs}) {time.time()-t0:.1f}s | "
                  f"2748w sess={diag['val_top1_session']:.3f} gen={diag['val_top1_generic']:.3f} "
                  f"340w={diag['val_top1_340']:.3f} kappa=({diag['kappa_session']:.2f},{diag['kappa_generic']:.2f}) "
                  f"b_act={diag['b_active_frac']:.2f}", flush=True)
            if ckpt_path is not None:
                torch.save({
                    "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
                    "calib_s": calib_s, "calib_g": calib_g, "proxy_entry": p_entry, "diag": diag,
                }, ckpt_path)
        enc_models.append(model)
        enc_calibs_s.append(calib_s)
        enc_calibs_g.append(calib_g)
        enc_cache.append(p_entry)
        enc_diag.append(diag)

    # 3. Zero-leakage fusion weight optimization on shared held-out folds
    n_shared = min(len(clip_cache), len(enc_cache))
    llc_s = np.concatenate([clip_cache[i]["session_4"] for i in range(n_shared)], axis=0)
    lle_s = np.concatenate([enc_cache[i]["session_4"] for i in range(n_shared)], axis=0)
    lab_s = np.concatenate([clip_cache[i]["labels_4"] for i in range(n_shared)], axis=0)
    w_cs, w_es = fit_fusion_weights(llc_s, lle_s, lab_s)

    llc_g = np.concatenate([clip_cache[i]["generic_4"] for i in range(n_shared)], axis=0)
    lle_g = np.concatenate([enc_cache[i]["generic_4"] for i in range(n_shared)], axis=0)
    w_cg, w_eg = fit_fusion_weights(llc_g, lle_g, lab_s)

    llf_s = w_cs * llc_s + w_es * lle_s
    c_t1_2748, c_t1_340 = float((llc_s.argmax(1) == lab_s).mean()), eval_340way_top1(llc_s, lab_s, 340, seed=0)
    e_t1_2748, e_t1_340 = float((lle_s.argmax(1) == lab_s).mean()), eval_340way_top1(lle_s, lab_s, 340, seed=0)
    f_t1_2748, f_t1_340 = float((llf_s.argmax(1) == lab_s).mean()), eval_340way_top1(llf_s, lab_s, 340, seed=0)
    mean_tau = float(np.mean([d["tau_4"] for d in clip_diag]))
    mean_kap = float(np.mean([d["kappa_session"] for d in enc_diag]))
    print(f"[{mouse} SUMMARY] Held-out val ({len(lab_s)} rows) | "
          f"CLIP: 2748w={c_t1_2748:.3f} 340w={c_t1_340:.3f} (tau={mean_tau:.2f}) | "
          f"OCF->Spikes: 2748w={e_t1_2748:.3f} 340w={e_t1_340:.3f} (kappa={mean_kap:.2f}) | "
          f"FUSED: 2748w={f_t1_2748:.3f} 340w={f_t1_340:.3f} | "
          f"w_sess=({w_cs:.2f},{w_es:.2f}) w_gen=({w_cg:.2f},{w_eg:.2f})", flush=True)

    return {
        "mouse": mouse, "n_units": int(n_units), "generic_slot": n_sess,
        "clip_models": clip_models, "clip_calibs": clip_calibs_s, "clip_calibs_generic": clip_calibs_g,
        "enc_models": enc_models, "enc_calibs": enc_calibs_s, "enc_calibs_generic": enc_calibs_g,
        "fusion_session": (w_cs, w_es), "fusion_generic": (w_cg, w_eg),
        "stats": stats, "slot_to_base": {i: i for i in range(n_sess + 1)},
        "clip_diag": clip_diag, "enc_diag": enc_diag,
        "_clip_proxy_cache": clip_cache, "_enc_proxy_cache": enc_cache,
        "archs": tuple(archs), "enc_seeds": int(enc_seeds),
        "summary": {
            "clip_2748": c_t1_2748, "clip_340": c_t1_340,
            "enc_2748": e_t1_2748, "enc_340": e_t1_340,
            "fused_2748": f_t1_2748, "fused_340": f_t1_340,
            "tau_clip": mean_tau, "kappa": mean_kap,
            "w_session": (w_cs, w_es), "w_generic": (w_cg, w_eg),
        },
    }


def self_train_round(
    ens: dict,
    blk: dict,
    base_slot: int,
    P,
    cand_desc,
    weights=None,
    steps: int = 200,
    l2: float = 30.0,
    lr: float = 3e-3,
):
    """One round of Task 1 self-training adapting BOTH:
      1) CLIP members' new affine adapter slot with L2 pull toward base_slot via confidence-weighted
         (P.max(1)^2) cosine alignment to normalize(P @ V_novel) (cuDNN-safe for BiGRU);
      2) OCFSpikeEncoder members' new readout slot (g, b, du, dv) with L2 pull toward base_slot via
         confidence-weighted neural Whitened MSE against observed Task-1 spikes y5."""
    base = int(base_slot)
    flat_cpu, seq_cpu = block_features(blk, ens, base)
    P_np = np.asarray(P.detach().cpu().numpy() if isinstance(P, torch.Tensor) else P, dtype=np.float32)
    P_np = P_np / np.maximum(P_np.sum(axis=1, keepdims=True), 1e-12)
    n_samples = int(P_np.shape[0])
    w_np = (P_np.max(axis=1) ** 2).astype(np.float32) if weights is None else np.asarray(weights, dtype=np.float32)
    l2_coeff = float(l2) / float(max(n_samples, 1))

    # 1. Adapt CLIP members' new adapter slot
    new_clip_models = []
    new_slot = None
    for orig_model in ens["clip_models"]:
        model = copy.deepcopy(orig_model)
        dev = model.w_in.device
        use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
        ns = model.add_adapter_slot(base)
        new_slot = ns

        for p in model.parameters():
            p.requires_grad_(False)
        trainable = model.slot_parameters(ns)
        for p in trainable:
            p.requires_grad_(True)
        init_params = [p.detach().clone() for p in trainable]

        model.eval()
        with torch.no_grad():
            V_novel = model.encode_candidates(cand_desc)                       # (C, D) unit-norm
            P_t = torch.as_tensor(P_np, dtype=torch.float32, device=dev)
            tgt_u = F.normalize(P_t @ V_novel, dim=-1)                         # (N, D) unit-norm
            w_t = torch.as_tensor(w_np, dtype=torch.float32, device=dev)
            xf = flat_cpu.to(device=dev, dtype=torch.float32)
            xs = seq_cpu.to(device=dev, dtype=torch.float32)

        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
        with torch.backends.cudnn.flags(enabled=False):
            for _ in range(int(steps)):
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    u_pred = model.encode_brain(xf, xs, ns)
                # Confidence-weighted cosine alignment: 1 - (u · tgt_u)
                loss_align = (w_t * (1.0 - (u_pred.float() * tgt_u).sum(dim=-1))).mean()
                reg = sum((p.float() - p0.float()).square().sum() for p, p0 in zip(trainable, init_params))
                loss = loss_align + 0.5 * l2_coeff * reg
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 2.0)
                opt.step()

        for p in model.parameters():
            p.requires_grad_(True)
        model.eval()
        new_clip_models.append(model)

    # 2. Adapt OCFSpikeEncoder members' new readout slot (g, b, du, dv)
    new_enc_models = []
    for orig_enc in ens["enc_models"]:
        enc = copy.deepcopy(orig_enc)
        dev = enc.w_04.device
        ns = enc.add_adapter_slot(base)
        if new_slot is None:
            new_slot = ns

        for p in enc.parameters():
            p.requires_grad_(False)
        trainable = enc.slot_parameters(ns)
        for p in trainable:
            p.requires_grad_(True)
        init_params = [p.detach().clone() for p in trainable]

        enc.eval()
        with torch.no_grad():
            h_cand, base_cand = enc.encode_hidden_candidates(cand_desc)        # (C, H), (C, D)
            P_t = torch.as_tensor(P_np, dtype=torch.float32, device=dev)
            w_t = torch.as_tensor(w_np, dtype=torch.float32, device=dev)
            y5_t1 = flat_cpu.to(device=dev, dtype=torch.float32)
            w04 = enc.w_04.float()

        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
        g_ns, b_ns, du_ns, dv_ns = trainable
        for _ in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            mu_c = base_cand * g_ns + b_ns + (h_cand @ du_ns) @ dv_ns          # (C, D)
            y_exp = P_t @ mu_c                                                 # (N, D)
            diff = (y_exp - y5_t1) @ w04
            loss_wmse = (w_t * diff.square().mean(dim=-1)).mean()
            reg = sum((p.float() - p0.float()).square().sum() for p, p0 in zip(trainable, init_params))
            loss = loss_wmse + 0.5 * l2_coeff * reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 2.0)
            opt.step()

        for p in enc.parameters():
            p.requires_grad_(True)
        enc.eval()
        new_enc_models.append(enc)

    ens2 = dict(ens)
    ens2["clip_models"] = new_clip_models
    ens2["enc_models"] = new_enc_models
    ens2["slot_to_base"] = dict(ens.get("slot_to_base", {}))
    ens2["slot_to_base"][int(new_slot)] = int(ens.get("slot_to_base", {}).get(base, base))
    return ens2, int(new_slot)


# %% [markdown]
# ## 4. Task 1 Decoding Core (SourceHanSansSC v2.005, 340-char Dict, GPU OCF, Sinkhorn+MBR, Dual EB)
#
# _Inlined from `v2_task1.py`._
#
# > Task 1 decoding core: exact SourceHanSansSC v2.005 renderer, 340-char dict,
# > fast GPU pairwise OCF, Sinkhorn+MBR, mice2 cross-session EB, and self-training.
# >
# > Plain, inline-able Python (numpy/scipy/torch/PIL + optional fontTools; no local imports).


# %%
"""Task 1 decoding core: exact SourceHanSansSC v2.005 renderer, 340-char dict,
fast GPU pairwise OCF, Sinkhorn+MBR, mice2 cross-session EB, and self-training.

Plain, inline-able Python (numpy/scipy/torch/PIL + optional fontTools; no local imports).
"""
from functools import lru_cache
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F

SOURCE_HAN_V2005_ZIP_URL = (
    "https://github.com/adobe-fonts/source-han-sans/releases/download/"
    "2.005R/09_SourceHanSansSC.zip"
)
SOURCE_HAN_FALLBACK_OTF_URL = (
    "https://github.com/adobe-fonts/source-han-sans/raw/release/"
    "OTF/SimplifiedChinese/SourceHanSansSC-Regular.otf"
)
UNIHAN_URL = "https://www.unicode.org/Public/17.0.0/ucd/Unihan.zip"
TGH_L1_MAX_STROKE13_COUNT = 3048
RARE_40_TASK1_CHARS = list(
    "叿妅屾吢坔吅圸忎岄沝奀沯旵呇圼炏圭弜吙夼"
    "砳孖圲汖昍杳㺭斦旲旻牪杲玨杄屸灴夶坓砇杕"
)


def _check_font_revision(font_path: Path, expected_rev: float = 2.005):
    """Inspect OTF head.fontRevision via optional fontTools; warn if != expected_rev."""
    try:
        from fontTools.ttLib import TTFont
        with TTFont(str(font_path), lazy=True) as tt:
            rev = float(tt["head"].fontRevision)
        if abs(rev - expected_rev) > 1e-3:
            print(
                f"[Warning] {font_path.name} fontRevision={rev:.3f} != {expected_rev:.3f}",
                flush=True,
            )
        return rev
    except Exception:
        return None


def ensure_source_han_font(cache_dir, local_path=None) -> Path:
    """Return cached SourceHanSansSC-Regular.otf (v2.005), downloading if needed."""
    if local_path is not None:
        lp = Path(local_path)
        if lp.exists() and lp.stat().st_size > 0:
            _check_font_revision(lp)
            return lp
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / "SourceHanSansSC-Regular.otf"
    if not dst.exists() or dst.stat().st_size == 0:
        tmp_zip = cache_dir / "_tmp_SourceHanSansSC_2.005R.zip"
        try:
            print(f"[Font] Downloading v2.005R zip -> {dst}", flush=True)
            urllib.request.urlretrieve(SOURCE_HAN_V2005_ZIP_URL, tmp_zip)
            with zipfile.ZipFile(tmp_zip) as zf:
                matches = [
                    m for m in zf.namelist()
                    if m.endswith("SourceHanSansSC-Regular.otf") and not m.startswith("__MACOSX")
                ]
                if not matches:
                    raise RuntimeError("SourceHanSansSC-Regular.otf not found in zip")
                with zf.open(matches[0]) as src_f, open(dst, "wb") as out_f:
                    out_f.write(src_f.read())
        except Exception as exc:
            print(f"[Font] v2.005R zip failed ({exc}); trying fallback OTF URL", flush=True)
            urllib.request.urlretrieve(SOURCE_HAN_FALLBACK_OTF_URL, dst)
        finally:
            if tmp_zip.exists():
                tmp_zip.unlink(missing_ok=True)
    _check_font_revision(dst)
    return dst


def render_glyph_exact(
    ch: str, font: ImageFont.FreeTypeFont, canvas_sz: int = 2000, mid_sz: int = 500, out_sz: int = 64
):
    """Render glyph: font_size=1600 on 2000x2000 'L', floor bbox-center, LANCZOS 2000->500->64, >=128."""
    im = Image.new("L", (canvas_sz, canvas_sz), 0)
    ImageDraw.Draw(im).text((canvas_sz // 2, canvas_sz // 2), ch, fill=255, font=font, anchor="mm")
    bb = im.getbbox()
    if bb is None:
        return np.zeros((out_sz, out_sz), dtype=np.uint8), True
    g = im.crop(bb)
    c = Image.new("L", (canvas_sz, canvas_sz), 0)
    c.paste(g, ((canvas_sz - g.size[0]) // 2, (canvas_sz - g.size[1]) // 2))
    im_mid = c.resize((mid_sz, mid_sz), Image.Resampling.LANCZOS)
    im_out = im_mid.resize((out_sz, out_sz), Image.Resampling.LANCZOS)
    arr = (np.asarray(im_out, dtype=np.uint8) >= 128).astype(np.uint8) * 255
    return arr, False


def render_glyphs_exact(chars, font_path, font_size: int = 1600):
    """Render a list of characters with the exact v2.005 pipeline -> (N,64,64) uint8 {0,255}."""
    font = ImageFont.truetype(str(font_path), font_size)
    out = np.zeros((len(chars), 64, 64), dtype=np.uint8)
    empty = []
    for i, ch in enumerate(chars):
        arr, is_empty = render_glyph_exact(ch, font)
        out[i] = arr
        if is_empty:
            empty.append(ch)
    return out, empty


def validate_renderer_against_train(train_u8: np.ndarray, chars, font_path, sample_indices=None):
    """Compare rendered glyphs against train/pictures.npz ground-truth binaries."""
    idx = np.arange(len(chars)) if sample_indices is None else np.asarray(sample_indices)
    sub_chars = [chars[int(i)] for i in idx]
    ren_u8, empty = render_glyphs_exact(sub_chars, font_path)
    gt = (np.asarray(train_u8[idx]) >= 128)
    pr = (ren_u8 >= 128)
    inter = (gt & pr).sum(axis=(1, 2)).astype(np.float64)
    union = np.maximum((gt | pr).sum(axis=(1, 2)), 1).astype(np.float64)
    exact_px = (gt == pr).mean(axis=(1, 2))
    return {
        "n": int(len(idx)),
        "empty": empty,
        "mean_iou": float((inter / union).mean()),
        "min_iou": float((inter / union).min()),
        "mean_exact_px": float(exact_px.mean()),
        "exact_100pct": int((exact_px == 1.0).sum()),
    }


def _download_cached(url: str, dst: Path, label: str) -> Path:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size == 0:
        print(f"[Cache] Downloading {label} -> {dst}", flush=True)
        urllib.request.urlretrieve(url, dst)
    return dst


def _standardize_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = x - x.mean(axis=1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def _load_tgh_l1_chars(unihan_zip_path: Path) -> list:
    tgh_list = []
    with zipfile.ZipFile(unihan_zip_path) as zf:
        txt = zf.read("Unihan_OtherMappings.txt").decode("utf-8", errors="ignore")
    for line in txt.splitlines():
        if "\tkTGH\t" in line:
            cp, _, val = line.split("\t")
            for part in val.split():
                if part.startswith("2013:"):
                    idx = int(part.split(":")[1])
                    if 1 <= idx <= TGH_L1_MAX_STROKE13_COUNT:
                        tgh_list.append((idx, chr(int(cp[2:], 16))))
    tgh_list.sort(key=lambda pair: pair[0])
    chars = [ch for _, ch in tgh_list]
    if len(chars) != TGH_L1_MAX_STROKE13_COUNT:
        raise RuntimeError(
            f"Expected {TGH_L1_MAX_STROKE13_COUNT} TGH-2013 L1 chars, got {len(chars)}"
        )
    return chars


def build_task1_dictionary(
    train_raw_u8: np.ndarray,
    cache_dir,
    local_font_path=None,
    force_rebuild: bool = False,
):
    """Build (and cache) the exact 340-char Task 1 dictionary:
    300 unseen TGH-2013 L1 (1..3048) via 1-to-1 Hungarian vs train/pictures.npz + RARE_40_TASK1_CHARS.

    Returns:
        novel_bin_f32: (340, 64, 64) float32 in {0.0, 1.0}
        novel_u8:      (340, 64, 64) uint8 in {0, 255}
        novel_chars:   list[str] of length 340
        diag:          dict with match stats, font_path, matched_train_chars
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "task1_dict_340_v2005.npz"
    if cache_path.exists() and not force_rebuild:
        with np.load(cache_path, allow_pickle=False) as z:
            novel_u8 = z["novel_u8"].astype(np.uint8)
            novel_chars = z["novel_chars"].tolist()
            matched_train_chars = z["matched_train_chars"].tolist()
            font_path_cached = (
                str(z["font_path"].item()) if "font_path" in z.files
                else str(local_font_path or (cache_dir / "SourceHanSansSC-Regular.otf"))
            )
            diag = {
                "cached": True,
                "font_path": font_path_cached,
                "matched_r_mean": float(z["matched_r_mean"]),
                "matched_r_min": float(z["matched_r_min"]),
                "matched_train_chars": matched_train_chars,
            }
        return (novel_u8 >= 128).astype(np.float32), novel_u8, novel_chars, diag

    font_path = ensure_source_han_font(cache_dir, local_path=local_font_path)
    unihan_path = _download_cached(UNIHAN_URL, cache_dir / "Unihan.zip", "Unihan.zip")
    tgh_chars = _load_tgh_l1_chars(unihan_path)

    glyphs_u8, empty_l1 = render_glyphs_exact(tgh_chars, font_path)
    if empty_l1:
        print(f"[Warning] {len(empty_l1)} empty L1 glyphs: {empty_l1[:10]}", flush=True)

    tpls_p = _standardize_rows(glyphs_u8.reshape(len(glyphs_u8), -1))
    tr_p = _standardize_rows(np.asarray(train_raw_u8).reshape(len(train_raw_u8), -1))
    sim = tr_p @ tpls_p.T
    row_ind, col_ind = linear_sum_assignment(-sim)
    matched_r = sim[row_ind, col_ind]

    matched_train_chars = [""] * len(train_raw_u8)
    for r, c in zip(row_ind, col_ind):
        matched_train_chars[int(r)] = tgh_chars[int(c)]

    is_seen = np.zeros(TGH_L1_MAX_STROKE13_COUNT, dtype=bool)
    is_seen[col_ind] = True
    unseen_idx = np.flatnonzero(~is_seen)
    unseen_chars = [tgh_chars[i] for i in unseen_idx]
    unseen_u8 = glyphs_u8[unseen_idx]

    if len(RARE_40_TASK1_CHARS) != 40 or len(set(RARE_40_TASK1_CHARS)) != 40:
        raise RuntimeError("RARE_40_TASK1_CHARS must contain 40 unique characters")
    rare40_u8, empty_r40 = render_glyphs_exact(RARE_40_TASK1_CHARS, font_path)
    if empty_r40:
        print(f"[Warning] Empty rare-40 glyphs: {empty_r40}", flush=True)

    novel_u8 = np.concatenate([unseen_u8, rare40_u8], axis=0).astype(np.uint8)
    novel_chars = unseen_chars + RARE_40_TASK1_CHARS
    np.savez_compressed(
        cache_path,
        novel_u8=novel_u8,
        novel_chars=np.asarray(novel_chars),
        matched_train_chars=np.asarray(matched_train_chars),
        matched_r_mean=np.float32(matched_r.mean()),
        matched_r_min=np.float32(matched_r.min()),
        font_path=np.asarray(str(font_path)),
    )
    diag = {
        "cached": False,
        "font_path": str(font_path),
        "matched_r_mean": float(matched_r.mean()),
        "matched_r_min": float(matched_r.min()),
        "matched_train_chars": matched_train_chars,
    }
    return (novel_u8 >= 128).astype(np.float32), novel_u8, novel_chars, diag


@lru_cache(maxsize=16)
def _ocf_operators(size: int, device_str: str):
    """Separable Gaussian 0th/1st/2nd derivative matrices for scales (1, 2, 4) + pool sigma=2."""
    r = torch.arange(size, dtype=torch.float64)
    d = r[:, None] - r[None, :]
    ops = []
    for s in (1, 2, 4):
        g = (-0.5 * (d / s).square()).exp() * (d.abs() <= 4 * s)
        g = g / g[size // 2].sum().clone()
        ops.extend([g, -d * g / (s ** 2), (d.square() / (s ** 4) - 1.0 / (s ** 2)) * g])
    x = torch.stack(ops).to(device=torch.device(device_str), dtype=torch.float32)
    y = x[[2, 1, 0, 5, 4, 3, 8, 7, 6]]
    return x.transpose(-1, -2).contiguous(), y, x[3]


def _ocf_fields_and_energy(imgs_bin: torch.Tensor, border: int):
    """Precompute directional fields (C,3,4,H,W) and pooled energy (C,3,H,W) for all glyphs."""
    x = F.pad(imgs_bin.float(), (border,) * 4)
    horiz, vert, g = _ocf_operators(x.size(-1), str(x.device))
    hess = vert @ (x @ horiz)  # (C, 9, H, W)
    yy, xy, xx = hess.reshape(len(x), 3, 3, *x.shape[-2:]).unbind(2)
    avg = 0.5 * (xx + yy)
    fields = torch.stack([xx, avg + xy, yy, avg - xy], dim=2)  # (C, 3, 4, H, W)
    energy = (g @ fields.square().sum(2) @ g).clamp_min(0.0)  # (C, 3, H, W)
    return fields, energy, g


@torch.inference_mode()
def compute_pairwise_ocf_matrix(
    imgs_bin: np.ndarray,
    device=None,
    border: int = 8,
    shifts: bool = True,
    chunk_size: int = 64,
    cache_path=None,
) -> np.ndarray:
    """Compute exact (C, C) pairwise OCF matrix in [0, 100] (pred=row j, target=col i).

    Matches sec24_contour.py / official unregistered directional-energy OCF (border=8 or 32,
    shifts=True). Caches to disk when cache_path is provided.
    """
    if cache_path is not None:
        cp = Path(cache_path)
        if cp.exists() and cp.stat().st_size > 0:
            mat = np.load(cp)
            if mat.shape == (len(imgs_bin), len(imgs_bin)):
                return mat.astype(np.float32)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    arr = (np.asarray(imgs_bin) >= 0.5).astype(np.float32)
    if arr.ndim == 3:
        arr = arr[:, None, :, :]
    c_num = arr.shape[0]
    t_imgs = torch.as_tensor(arr, device=device, dtype=torch.float32)
    with torch.autocast(device_type=device.type, enabled=False):
        fields, energy, g = _ocf_fields_and_energy(t_imgs, border)
        h = fields.shape[-1]
        wide_f = F.pad(fields, (1,) * 4) if shifts else fields
        wide_e = F.pad(energy, (1,) * 4) if shifts else energy
        offsets = [(dy, dx) for dy in range(3) for dx in range(3)] if shifts else [(0, 0)]

        out = np.zeros((c_num, c_num), dtype=np.float32)
        for j in range(c_num):
            pj = fields[j : j + 1]  # (1, 3, 4, H, W)
            aj = energy[j : j + 1]  # (1, 3, H, W)
            for i0 in range(0, c_num, chunk_size):
                i1 = min(i0 + chunk_size, c_num)
                bi = energy[i0:i1]
                agree = torch.zeros_like(bi)
                for dy, dx in offsets:
                    sh_t = wide_f[i0:i1, ..., dy : dy + h, dx : dx + h]
                    sh_b = wide_e[i0:i1, ..., dy : dy + h, dx : dx + h]
                    cross = g @ (pj * sh_t).sum(2) @ g
                    cos2 = cross.relu().square() / (aj * sh_b).clamp_min(1e-18)
                    agree = torch.maximum(agree, cos2.clamp_max(1.0))
                shared = (torch.minimum(aj, bi) * agree).sum((1, 2, 3))
                union = (aj + bi).sum((1, 2, 3)) - shared
                sc = torch.where(union > 0, 100.0 * shared / union.clamp_min(1e-12), torch.full_like(union, 100.0))
                out[j, i0:i1] = sc.cpu().numpy()
        np.fill_diagonal(out, 100.0)

    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        np.save(cp, out)
    return out


def sinkhorn_square(log_scores: np.ndarray, T: float = 1.5, n_iters: int = 60) -> np.ndarray:
    """Log-domain square Sinkhorn scaling at temperature T -> doubly-stochastic posterior P (N,N)."""
    m = np.asarray(log_scores, dtype=np.float64) / float(T)
    for _ in range(n_iters):
        m = m - (np.max(m, axis=1, keepdims=True) + np.log(np.sum(np.exp(m - np.max(m, axis=1, keepdims=True)), axis=1, keepdims=True)))
        m = m - (np.max(m, axis=0, keepdims=True) + np.log(np.sum(np.exp(m - np.max(m, axis=0, keepdims=True)), axis=0, keepdims=True)))
    p = np.exp(m - np.max(m, axis=1, keepdims=True))
    p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    return p.astype(np.float32)


def mbr_decode(P: np.ndarray, ocf_mat: np.ndarray, compute_hungarian: bool = False) -> dict:
    """Minimum Bayes Risk decode: argmax_j sum_i P[r, i] * OCF(j, i) where ocf_mat[j, i] = OCF(j, i)."""
    p = np.asarray(P, dtype=np.float64)
    ocf = np.asarray(ocf_mat, dtype=np.float64)
    expected = p @ ocf.T  # (N, C): E[r, j] = sum_i P[r, i] * ocf[j, i]
    pred_idx = expected.argmax(axis=1).astype(np.int64)
    exp_ocf = expected[np.arange(len(p)), pred_idx]
    res = {
        "pred_idx": pred_idx,
        "expected_ocf": exp_ocf.astype(np.float32),
        "mean_expected_ocf": float(exp_ocf.mean()),
        "unique_preds": int(len(np.unique(pred_idx))),
        "mean_max_prob": float(p.max(axis=1).mean()),
    }
    if compute_hungarian:
        _, hung_idx = linear_sum_assignment(-expected)
        hung_ocf = expected[np.arange(len(p)), hung_idx]
        res["hungarian_idx"] = hung_idx.astype(np.int64)
        res["hungarian_mean_expected_ocf"] = float(hung_ocf.mean())
        res["mbr_hungarian_agree"] = float((pred_idx == hung_idx).mean())
    return res


def _resolve_api(api=None):
    """Resolve encoder API callables from dict/module or current globals (inline notebook mode)."""
    required = ("block_features", "ensemble_scores", "self_train_round", "gaussian_scores")
    optional = (
        "component_scores",
        "clip_member_embeddings",
        "clip_scores_from_embeddings",
        "enc_member_outputs",
        "member_outputs",
    )
    out = {}
    for k in required + optional:
        if isinstance(api, dict) and k in api:
            out[k] = api[k]
        elif api is not None and hasattr(api, k):
            out[k] = getattr(api, k)
        elif k in globals():
            out[k] = globals()[k]
        elif k in required:
            raise RuntimeError(f"Missing encoder API function '{k}'; pass api=v2_models or inline it.")
        else:
            out[k] = None
    if out["enc_member_outputs"] is None and out["member_outputs"] is not None:
        out["enc_member_outputs"] = lambda ens, flat, slot, cand_desc: out["member_outputs"](
            ens, flat, None, slot, cand_desc
        )
    return out


def _session_to_slot(sess_key) -> int:
    if isinstance(sess_key, int):
        return sess_key
    s = str(sess_key).lower()
    if s.startswith("session") and s[7:].isdigit():
        return int(s[7:]) - 1
    raise ValueError(f"Cannot infer session slot from {sess_key!r}")


def _select_clip_tau(cur: dict, n_reps) -> float:
    mean_reps = float(np.mean(np.asarray(n_reps, dtype=np.float32)))
    if mean_reps <= 1.5 and "tau_1" in cur:
        return float(cur["tau_1"])
    return float(cur.get("tau_4", cur.get("tau", 1.0)))


@torch.inference_mode()
def cross_session_enc_eb_scores(
    per_block_enc_mouts: list,
    per_block_P: list,
    per_block_nreps: list,
    gaussian_scores_fn,
    eb_prior_n: float = 2.0,
    eb_max_alpha: float = 0.5,
) -> list:
    """Spike-space mice2 cross-session Empirical-Bayes template re-scoring on OCFSpikeEncoder.

    Aligns each other block's raw Task-1 spike observations into block b via their
    self-trained readout gain/bias (g, b) and eigenbasis Q, then shrinks a + b*mu_c
    toward confidence-weighted (p^2) cross-session spike means.
    """
    n_blocks = len(per_block_enc_mouts)
    n_members = len(per_block_enc_mouts[0])
    out_scores = []
    for b in range(n_blocks):
        acc = None
        for m in range(n_members):
            cur = per_block_enc_mouts[b][m]
            base_mean = cur["mean"]  # (C, D)
            dev, dt = base_mean.device, base_mean.dtype
            c_num, dim = base_mean.shape
            has_align = ("pred_raw" in cur) and ("g" in cur) and ("b" in cur) and ("Q" in cur.get("calib", {}))
            if has_align:
                g_b = cur["g"].to(device=dev, dtype=dt)
                b_b = cur["b"].to(device=dev, dtype=dt)
                q_b = torch.as_tensor(cur["calib"]["Q"], device=dev, dtype=dt)
            w_sum = torch.zeros(c_num, device=dev, dtype=dt)
            p_sum = torch.zeros((c_num, dim), device=dev, dtype=dt)
            for k in range(n_blocks):
                if k == b:
                    continue
                mk = per_block_enc_mouts[k][m]
                pk = torch.as_tensor(per_block_P[k], device=dev, dtype=dt)  # (N_k, C)
                wk = pk.square()  # confidence-weighted: uniform 1/C -> ~0, peaked -> ~1
                if has_align and ("pred_raw" in mk) and ("g" in mk) and ("b" in mk):
                    raw_k = mk["pred_raw"].to(device=dev, dtype=dt)
                    g_k = mk["g"].to(device=dev, dtype=dt).clamp_min(0.25)
                    b_k = mk["b"].to(device=dev, dtype=dt)
                    pred_k = (((raw_k - b_k) / g_k) * g_b + b_b) @ q_b
                else:
                    pred_k = mk["pred"].to(device=dev, dtype=dt)
                w_sum = w_sum + wk.sum(dim=0)
                p_sum = p_sum + wk.T @ pred_k
            other_mean = p_sum / w_sum.clamp_min(1e-6).unsqueeze(1)
            alpha = (w_sum / (w_sum + float(eb_prior_n))).clamp(0.0, float(eb_max_alpha))
            eb_mean = (1.0 - alpha[:, None]) * base_mean + alpha[:, None] * other_mean
            ll = gaussian_scores_fn(
                cur["pred"], None, cur["calib"], per_block_nreps[b], cand_mean=eb_mean
            ).detach().float().cpu().numpy()
            acc = ll if acc is None else (acc + ll)
        out_scores.append((acc / float(n_members)).astype(np.float32))
    return out_scores


@torch.inference_mode()
def cross_session_clip_eb_scores(
    per_block_clip_mouts: list,
    per_block_P: list,
    per_block_nreps: list,
    clip_scores_fn,
    eb_prior_n: float = 2.0,
    eb_max_alpha: float = 0.4,
) -> list:
    """Embedding-space 4-sess soft Empirical-Bayes prototype pooling for CLIP members.

    Pools unit-normalized brain embeddings u_k from other Task-1 blocks with p^2
    confidence gating so uncertain rows never propagate swaps, shrinks V_c toward
    the cross-session prototype, re-normalizes, and re-scores in calibrated nats.
    """
    n_blocks = len(per_block_clip_mouts)
    n_members = len(per_block_clip_mouts[0])
    out_scores = []
    for b in range(n_blocks):
        acc = None
        for m in range(n_members):
            cur = per_block_clip_mouts[b][m]
            base_v = cur["V"]  # (C, D) unit-normalized
            dev, dt = base_v.device, base_v.dtype
            c_num, dim = base_v.shape
            w_sum = torch.zeros(c_num, device=dev, dtype=dt)
            u_sum = torch.zeros((c_num, dim), device=dev, dtype=dt)
            for k in range(n_blocks):
                if k == b:
                    continue
                pk = torch.as_tensor(per_block_P[k], device=dev, dtype=dt)  # (N_k, C)
                wk = pk.square()
                uk = per_block_clip_mouts[k][m]["u"].to(device=dev, dtype=dt)  # (N_k, D)
                w_sum = w_sum + wk.sum(dim=0)
                u_sum = u_sum + wk.T @ uk
            other_proto = u_sum / w_sum.clamp_min(1e-6).unsqueeze(1)
            alpha = (w_sum / (w_sum + float(eb_prior_n))).clamp(0.0, float(eb_max_alpha))
            eb_v = F.normalize((1.0 - alpha[:, None]) * base_v + alpha[:, None] * other_proto, dim=-1)
            tau = _select_clip_tau(cur, per_block_nreps[b])
            ll = clip_scores_fn(cur["u"], eb_v, tau).detach().float().cpu().numpy()
            acc = ll if acc is None else (acc + ll)
        out_scores.append((acc / float(n_members)).astype(np.float32))
    return out_scores


@torch.inference_mode()
def cross_session_eb_scores(
    per_block_enc_mouts: list,
    per_block_P: list,
    per_block_nreps: list,
    gaussian_scores_fn,
    eb_prior_n: float = 2.0,
    eb_max_alpha: float = 0.5,
    per_block_clip_mouts: list = None,
    clip_scores_fn=None,
    clip_eb_prior_n: float = 2.0,
    clip_eb_max_alpha: float = 0.4,
    apply_enc_eb: bool = True,
    apply_clip_eb: bool = False,
    fusion_weights=None,
    base_ll_enc: list = None,
    base_ll_clip: list = None,
):
    """Unified cross-session Empirical-Bayes re-scoring for Task 1.

    Supports both:
    - Spike-space mice2 EB on OCFSpikeEncoder members (`apply_enc_eb=True`)
    - Embedding-space 4-sess EB on CLIP members (`apply_clip_eb=True`)

    When `per_block_clip_mouts` is None and `apply_clip_eb` is False, returns a
    `list[np.ndarray]` of encoder EB scores (backward-compatible signature).
    Otherwise returns `dict(ll_clip=list, ll_enc=list, ll_fused=list)`.
    """
    if per_block_clip_mouts is None and not apply_clip_eb:
        return cross_session_enc_eb_scores(
            per_block_enc_mouts, per_block_P, per_block_nreps, gaussian_scores_fn,
            eb_prior_n=eb_prior_n, eb_max_alpha=eb_max_alpha,
        )

    n_blocks = len(per_block_P)
    if apply_enc_eb and per_block_enc_mouts and len(per_block_enc_mouts[0]) > 0:
        ll_enc = cross_session_enc_eb_scores(
            per_block_enc_mouts, per_block_P, per_block_nreps, gaussian_scores_fn,
            eb_prior_n=eb_prior_n, eb_max_alpha=eb_max_alpha,
        )
    else:
        ll_enc = list(base_ll_enc) if base_ll_enc is not None else [
            np.zeros_like(per_block_P[b], dtype=np.float32) for b in range(n_blocks)
        ]

    if apply_clip_eb and per_block_clip_mouts and len(per_block_clip_mouts[0]) > 0 and clip_scores_fn is not None:
        ll_clip = cross_session_clip_eb_scores(
            per_block_clip_mouts, per_block_P, per_block_nreps, clip_scores_fn,
            eb_prior_n=clip_eb_prior_n, eb_max_alpha=clip_eb_max_alpha,
        )
    else:
        ll_clip = list(base_ll_clip) if base_ll_clip is not None else [
            np.zeros_like(per_block_P[b], dtype=np.float32) for b in range(n_blocks)
        ]

    if fusion_weights is None:
        w_list = [(0.5, 0.5)] * n_blocks
    elif isinstance(fusion_weights, (tuple, list)) and len(fusion_weights) == 2 and not isinstance(fusion_weights[0], (tuple, list)):
        w_list = [(float(fusion_weights[0]), float(fusion_weights[1]))] * n_blocks
    else:
        w_list = [(float(wc), float(we)) for wc, we in fusion_weights]

    ll_fused = [
        (wc * ll_clip[b] + we * ll_enc[b]).astype(np.float32)
        for b, (wc, we) in enumerate(w_list)
    ]
    return {"ll_clip": ll_clip, "ll_enc": ll_enc, "ll_fused": ll_fused}


def _decode_branch_diag(ll: np.ndarray, ocf_340: np.ndarray, T: float, compute_hungarian: bool) -> dict:
    p = sinkhorn_square(ll, T=T)
    m = mbr_decode(p, ocf_340, compute_hungarian=compute_hungarian)
    return {
        "mean_max_prob": m["mean_max_prob"],
        "mbr_hungarian_agree": m.get("mbr_hungarian_agree", float("nan")),
        "mean_expected_ocf": m["mean_expected_ocf"],
        "unique_preds": m["unique_preds"],
    }


def _fmt_diag(label: str, d: dict, n_cand: int) -> str:
    ha = d.get("mbr_hungarian_agree", float("nan"))
    ha_s = f"{ha:.3f}" if np.isfinite(ha) else "n/a"
    return (
        f"  {label:<9s}: maxP={d['mean_max_prob']:.3f}  HungAgree={ha_s}  "
        f"ExpOCF={d['mean_expected_ocf']:.2f}  uniq={d['unique_preds']}/{n_cand}"
    )


def _score_components(fns: dict, ens: dict, flat, seq, slot: int, cand_desc, n_reps) -> dict:
    if fns["component_scores"] is not None:
        return fns["component_scores"](ens, flat, seq, slot, cand_desc, n_reps)
    sc = fns["ensemble_scores"](ens, flat, seq, slot, cand_desc, n_reps)
    return {"ll_clip": np.zeros_like(sc), "ll_enc": sc, "ll_fused": sc, "w_clip": 0.0, "w_enc": 1.0}


def _resolve_fusion_weights(fusion_weights, mouse: str):
    """Resolve optional Task 1 fusion weight override -> (w_clip, w_enc) or None (use ens default)."""
    if fusion_weights is None:
        return None
    if isinstance(fusion_weights, dict):
        if mouse in fusion_weights:
            w = fusion_weights[mouse]
        elif str(mouse).lower() in fusion_weights:
            w = fusion_weights[str(mouse).lower()]
        else:
            return None
        if w is None:
            return None
        return (float(w[0]), float(w[1]))
    if isinstance(fusion_weights, (tuple, list)) and len(fusion_weights) == 2:
        return (float(fusion_weights[0]), float(fusion_weights[1]))
    raise ValueError(
        f"Invalid fusion_weights={fusion_weights!r}; expected None, (w_clip, w_enc), or per-mouse dict."
    )


def run_task1_decode(
    ens: dict,
    t1_blocks: dict,
    cand_desc,
    ocf_340: np.ndarray,
    mouse: str,
    T: float = 1.5,
    st_steps: int = 200,
    st_l2: float = 30.0,
    enable_self_train: bool = True,
    enable_mice2_eb: bool = True,
    enable_clip_eb: bool = True,
    eb_prior_n: float = 2.0,
    eb_max_alpha: float = 0.5,
    clip_eb_prior_n: float = 2.0,
    clip_eb_max_alpha: float = 0.4,
    soft_fuse_weight: float = 0.0,
    fusion_weights=None,
    decision_mode: str = "hungarian",
    compute_hungarian: bool = True,
    verbose: bool = True,
    api=None,
) -> dict:
    """Orchestrate full Task 1 decoding for one mouse across its Task 1 session blocks:
    initial scoring -> Sinkhorn(T) -> 1-round self_train_round -> re-score ->
    cross-session EB (mice2 spike-space + 4-sess CLIP) -> final Sinkhorn(T) + decision_mode.

    fusion_weights: optional Task 1 fusion weight override (without mutating ens["fusion_session"]):
      - None: use ens["fusion_session"] (auto-fit weights from component_scores)
      - (w_clip, w_enc): fixed tuple applied to all blocks for this mouse
      - dict: per-mouse mapping, e.g. {"mice1": (0.25, 1.0), "mice2": (0.05, 1.0)}
    decision_mode: "hungarian" (exact 1-to-1 linear_sum_assignment(-P_final) when square N == C,
      falling back to MBR if N != C) or "mbr" (Minimum Bayes Risk).
    """
    mode_req = str(decision_mode).lower().strip()
    if mode_req not in ("hungarian", "mbr"):
        raise ValueError(f"Invalid decision_mode={decision_mode!r}; expected 'hungarian' or 'mbr'.")
    fns = _resolve_api(api)
    override_w = _resolve_fusion_weights(fusion_weights, mouse)
    sess_keys = list(t1_blocks.keys())
    st_ll_clip, st_ll_enc, st_ll_fused, st_weights = [], [], [], []
    st_P, enc_mouts_all, clip_mouts_all, nreps_all = [], [], [], []
    diag_blocks = {}

    for sk in sess_keys:
        blk = t1_blocks[sk]
        base_slot = _session_to_slot(blk.get("session", sk))
        n_reps = blk["n_reps"]
        flat0, seq0 = fns["block_features"](blk, ens, base_slot)
        comp0 = _score_components(fns, ens, flat0, seq0, base_slot, cand_desc, n_reps)
        if override_w is not None:
            wc0, we0 = override_w
            ll_fused_0 = (wc0 * comp0["ll_clip"] + we0 * comp0["ll_enc"]).astype(np.float32)
        else:
            ll_fused_0 = comp0["ll_fused"]
        p0 = sinkhorn_square(ll_fused_0, T=T)

        if enable_self_train and st_steps > 0:
            ens_b, slot_b = fns["self_train_round"](
                ens, blk, base_slot, p0, cand_desc, weights=None, steps=st_steps, l2=st_l2
            )
            flat_b, seq_b = fns["block_features"](blk, ens_b, base_slot)
            comp1 = _score_components(fns, ens_b, flat_b, seq_b, slot_b, cand_desc, n_reps)
        else:
            ens_b, slot_b, flat_b, seq_b, comp1 = ens, base_slot, flat0, seq0, comp0

        if override_w is not None:
            wc, we = override_w
            ll_fused_1 = (wc * comp1["ll_clip"] + we * comp1["ll_enc"]).astype(np.float32)
        else:
            wc, we = float(comp1["w_clip"]), float(comp1["w_enc"])
            ll_fused_1 = comp1["ll_fused"]
        p1 = sinkhorn_square(ll_fused_1, T=T)
        st_ll_clip.append(comp1["ll_clip"])
        st_ll_enc.append(comp1["ll_enc"])
        st_ll_fused.append(ll_fused_1)
        st_weights.append((wc, we))
        st_P.append(p1)
        nreps_all.append(n_reps)
        enc_mouts_all.append(
            fns["enc_member_outputs"](ens_b, flat_b, slot_b, cand_desc)
            if fns["enc_member_outputs"] is not None else []
        )
        clip_mouts_all.append(
            fns["clip_member_embeddings"](ens_b, flat_b, seq_b, slot_b, cand_desc)
            if fns["clip_member_embeddings"] is not None else []
        )
        diag_blocks[sk] = {"init_max_p": float(p0.max(axis=1).mean()), "st_max_p": float(p1.max(axis=1).mean())}

    any_enc_weight = any(we != 0.0 for _, we in st_weights)
    any_clip_weight = any(wc != 0.0 for wc, _ in st_weights)
    use_enc_eb = bool(
        enable_mice2_eb and any_enc_weight and (str(mouse).lower() == "mice2")
        and (len(sess_keys) > 1) and len(enc_mouts_all[0]) > 0
    )
    use_clip_eb = bool(
        enable_clip_eb and any_clip_weight and (len(sess_keys) > 1)
        and len(clip_mouts_all[0]) > 0 and fns["clip_scores_from_embeddings"] is not None
    )
    use_eb = use_enc_eb or use_clip_eb
    if use_eb:
        eb_out = cross_session_eb_scores(
            enc_mouts_all, st_P, nreps_all, fns["gaussian_scores"],
            eb_prior_n=eb_prior_n, eb_max_alpha=eb_max_alpha,
            per_block_clip_mouts=clip_mouts_all, clip_scores_fn=fns["clip_scores_from_embeddings"],
            clip_eb_prior_n=clip_eb_prior_n, clip_eb_max_alpha=clip_eb_max_alpha,
            apply_enc_eb=use_enc_eb, apply_clip_eb=use_clip_eb,
            fusion_weights=st_weights, base_ll_enc=st_ll_enc, base_ll_clip=st_ll_clip,
        )
        final_ll_clip, final_ll_enc, final_ll_fused = eb_out["ll_clip"], eb_out["ll_enc"], eb_out["ll_fused"]
    else:
        final_ll_clip, final_ll_enc, final_ll_fused = st_ll_clip, st_ll_enc, st_ll_fused

    results = {}
    n_cand = int(len(ocf_340))
    ocf_f64 = np.asarray(ocf_340, dtype=np.float64)
    for idx, sk in enumerate(sess_keys):
        p_final = sinkhorn_square(final_ll_fused[idx], T=T)
        if use_eb and soft_fuse_weight > 0.0:
            w = float(np.clip(soft_fuse_weight, 0.0, 1.0))
            p_final = (1.0 - w) * p_final + w * st_P[idx]
            p_final = p_final / np.maximum(p_final.sum(axis=1, keepdims=True), 1e-12)
        mbr = mbr_decode(p_final, ocf_340, compute_hungarian=compute_hungarian)
        use_hung = (mode_req == "hungarian") and (p_final.ndim == 2) and (p_final.shape[0] == p_final.shape[1])
        active_mode = "hungarian" if use_hung else "mbr"
        if use_hung:
            p_f64 = np.asarray(p_final, dtype=np.float64)
            hung_idx = linear_sum_assignment(-p_f64)[1].astype(np.int64)
            expected_mat = p_f64 @ ocf_f64.T
            hung_exp_ocf = expected_mat[np.arange(len(p_f64)), hung_idx].astype(np.float32)
            mbr_pred_idx = mbr["pred_idx"]
            mbr["mbr_pred_idx"] = mbr_pred_idx
            mbr["mbr_mean_expected_ocf"] = mbr["mean_expected_ocf"]
            mbr["mbr_unique_preds"] = mbr["unique_preds"]
            mbr["pred_idx"] = hung_idx
            mbr["hungarian_idx"] = hung_idx
            mbr["expected_ocf"] = hung_exp_ocf
            mbr["mean_expected_ocf"] = float(hung_exp_ocf.mean())
            mbr["unique_preds"] = int(len(np.unique(hung_idx)))
            mbr["mbr_hungarian_agree"] = float((mbr_pred_idx == hung_idx).mean())
        mbr["decision_mode"] = active_mode
        clip_diag = _decode_branch_diag(final_ll_clip[idx], ocf_340, T, compute_hungarian) if np.any(final_ll_clip[idx] != 0) else None
        enc_diag = _decode_branch_diag(final_ll_enc[idx], ocf_340, T, compute_hungarian) if np.any(final_ll_enc[idx] != 0) else None
        wc, we = st_weights[idx]
        if verbose:
            print(f"[Task1 {mouse} {sk}] mode={active_mode} w=({wc:.2f},{we:.2f}) EB(enc={use_enc_eb},clip={use_clip_eb})", flush=True)
            if clip_diag is not None:
                print(_fmt_diag("CLIP-only", clip_diag, n_cand), flush=True)
            if enc_diag is not None:
                print(_fmt_diag("Enc-only", enc_diag, n_cand), flush=True)
            print(_fmt_diag("Fused", mbr, n_cand), flush=True)
        uniq_thresh = 150 if n_cand >= 340 else max(1, int(0.45 * n_cand))
        if mbr["mean_max_prob"] < 0.10 or mbr["unique_preds"] < uniq_thresh:
            print(
                f"[WARNING][Task1 {mouse} {sk}] Potential miscalibration/collapse: "
                f"mean_maxP={mbr['mean_max_prob']:.4f} (<0.10) or uniq={mbr['unique_preds']}/{n_cand} (<{uniq_thresh})!",
                flush=True,
            )
        mbr.update({
            "P": p_final, "sample_ids": t1_blocks[sk].get("sample_ids"),
            "eb_applied": use_eb, "enc_eb_applied": use_enc_eb, "clip_eb_applied": use_clip_eb,
            "w_clip": wc, "w_enc": we, "clip_diag": clip_diag, "enc_diag": enc_diag,
        })
        mbr.update(diag_blocks[sk])
        results[sk] = mbr
    return {"mouse": mouse, "decision_mode": mode_req, "eb_applied": use_eb, "enc_eb_applied": use_enc_eb, "clip_eb_applied": use_clip_eb, "blocks": results}


# %% [markdown]
# ## 5. Task 2/3 Decoding & Submission Packaging (Expected-OCF, Gated Gray Opt, 30,200-row ZIP)
#
# _Inlined from `v2_task23.py`._
#
# > v2_task23.py -- Task 2 / Task 3 decoding on top of calibrated Gaussian log-likelihoods.
# >
# > Inline-able (numpy / torch only). Pipeline per test block (N rows, C=2748 seen glyphs):
# >
# >   1. loglik (N, C)  -- from the encoder's calibrated full-covariance Gaussian scorer.
# >   2. Sinkhorn posteriors P = Sinkhorn(loglik / T)  (every seen char appears exactly once per
# >      Task 2 / Task 3 block, so the square doubly-stochastic constraint is exact).
# >   3. Expected-OCF selection  j* = argmax_j sum_i P[r, i] * O[j, i]  with O a (C, C) OCF matrix
# >      (contour-feature cosine, optionally calibrated to the official scorer on a few thousand
# >      pairs -> close to Bayes-optimal crisp pick).
# >   4. Confidence gate: if max_i P[r, i] >= conf_thresh -> crisp {0,255} glyph j*.
# >      Otherwise optimise a GRAY image x in [0,1]^(64x64) maximising
# >          E(x) = sum_k w_k * OCF~(x, T_k)   over the top-K posterior candidates,
# >      where OCF~ is the differentiable sec24 contour score (9-shift orientation agreement,
# >      border 8). Batched on GPU, factorised so the prediction's fields are computed once per
# >      sample and shared across its K targets. The gray image is kept only if its expected score
# >      beats the crisp pick's expected score (safety check), so the gate can never hurt the
# >      surrogate objective. The host scorer does NOT binarise predictions -> gray PNGs are valid.


# %%
"""v2_task23.py -- Task 2 / Task 3 decoding on top of calibrated Gaussian log-likelihoods.

Inline-able (numpy / torch only). Pipeline per test block (N rows, C=2748 seen glyphs):

  1. loglik (N, C)  -- from the encoder's calibrated full-covariance Gaussian scorer.
  2. Sinkhorn posteriors P = Sinkhorn(loglik / T)  (every seen char appears exactly once per
     Task 2 / Task 3 block, so the square doubly-stochastic constraint is exact).
  3. Expected-OCF selection  j* = argmax_j sum_i P[r, i] * O[j, i]  with O a (C, C) OCF matrix
     (contour-feature cosine, optionally calibrated to the official scorer on a few thousand
     pairs -> close to Bayes-optimal crisp pick).
  4. Confidence gate: if max_i P[r, i] >= conf_thresh -> crisp {0,255} glyph j*.
     Otherwise optimise a GRAY image x in [0,1]^(64x64) maximising
         E(x) = sum_k w_k * OCF~(x, T_k)   over the top-K posterior candidates,
     where OCF~ is the differentiable sec24 contour score (9-shift orientation agreement,
     border 8). Batched on GPU, factorised so the prediction's fields are computed once per
     sample and shared across its K targets. The gray image is kept only if its expected score
     beats the crisp pick's expected score (safety check), so the gate can never hurt the
     surrogate objective. The host scorer does NOT binarise predictions -> gray PNGs are valid.
"""
import base64
import csv
import io
import math
import time
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

GLYPH_SIZE = (64, 64)
EXPECTED_COUNTS = {"task1": 2720, "task2": 5496, "task3": 21984}

# --------------------------------------------------------------------------------------
# Config (all knobs exposed to the notebook)
# --------------------------------------------------------------------------------------
T23_DEFAULTS = dict(
    temperature=1.5,      # Sinkhorn temperature on the calibrated log-likelihoods (fit_temperature can tune)
    sinkhorn_iters=60,
    select="expocf",      # "expocf" (Bayes crisp pick) or "argmax" (MAP of Sinkhorn posterior)
    expocf_top_m=32,      # restrict expected-OCF sum to top-M posterior classes (prevents hub-glyph collapse;
                          # verified +20 OCF vs full-tail sum when P is diffuse; None = full C)
    gray=True,            # enable confidence-gated gray expected-OCF images
    conf_thresh=0.60,     # p_top1 >= thresh -> crisp glyph, no optimisation
    top_k=12,             # candidates in the gray objective
    gray_init="norm_wmean",  # "norm_wmean" (contrast-normalised posterior mean) or "top1_blend"
    gray_steps=32,        # Adam steps per batch
    gray_shift_steps=8,   # last N steps use the official 9-way orientation shifts (earlier steps
                          # use the unshifted score: ~9x cheaper, same optimum direction)
    gray_lr=0.35,
    gray_batch=96,        # samples per optimisation batch (L4/T4 safe ~5-6 GB peak; CPU smoke: 16)
    gray_border=8,
    gray_margin=0.002,    # gray must beat crisp expected score by this much (final 9-shift score)
)


def _to_tensor(x, dtype, device):
    """Accept numpy array, sequence, or CPU/CUDA torch tensor without crashing on CUDA->numpy."""
    if isinstance(x, torch.Tensor):
        return x.detach().to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


# --------------------------------------------------------------------------------------
# 1. Posteriors
# --------------------------------------------------------------------------------------
@torch.no_grad()
def sinkhorn_posteriors(loglik, temperature=1.5, n_iter=60, device=None):
    """Log-domain Sinkhorn on exp(loglik / T). Rows sum to 1, columns to N/C.
    Returns a float32 torch tensor on `device` (N, C)."""
    dev = device if device is not None else torch.device("cpu")
    x = _to_tensor(loglik, torch.float32, dev) / float(temperature)
    x = x - x.amax(dim=1, keepdim=True)
    n, c = x.shape
    log_col = float(math.log(n / c))
    for _ in range(int(n_iter)):
        x = x - torch.logsumexp(x, dim=1, keepdim=True)
        x = x - (torch.logsumexp(x, dim=0, keepdim=True) - log_col)
    x = x - torch.logsumexp(x, dim=1, keepdim=True)
    return x.exp()


@torch.no_grad()
def row_softmax_posteriors(loglik, temperature=1.5, device=None):
    """Row-wise softmax exp(loglik / T) / Z without column balancing.
    Use on subset proxies (n < C or non-uniform class coverage) where uniform column marginals fail."""
    dev = device if device is not None else torch.device("cpu")
    x = _to_tensor(loglik, torch.float32, dev) / float(temperature)
    return F.softmax(x, dim=1)


@torch.no_grad()
def fit_temperature(loglik, true_idx, grid=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0),
                    n_iter=60, device=None, use_sinkhorn="auto"):
    """Pick the temperature minimising NLL of `true_idx` on a labelled proxy block.
    use_sinkhorn='auto' uses Sinkhorn only when `true_idx` covers all C classes 1-to-1 (e.g. a full
    2748-row block); on held-out fold subsets (e.g. encoder's proxy_scores with n < C) it uses
    row-softmax so absent columns are not forced to receive probability mass.
    Returns (best_T, {T: (nll, top1)})."""
    dev = device if device is not None else torch.device("cpu")
    ll = _to_tensor(loglik, torch.float32, dev)
    t_idx = _to_tensor(true_idx, torch.long, torch.device("cpu"))
    n_rows, n_cols = ll.shape
    if use_sinkhorn == "auto":
        do_sh = (n_rows == n_cols) and (int(torch.unique(t_idx).numel()) == n_cols)
    else:
        do_sh = bool(use_sinkhorn)
    table = {}
    for T in grid:
        P = (sinkhorn_posteriors(ll, T, n_iter, dev) if do_sh else row_softmax_posteriors(ll, T, dev)).cpu()
        p_true = P[torch.arange(len(t_idx)), t_idx].clamp_min(1e-12)
        table[float(T)] = (float(-p_true.log().mean()), float((P.argmax(1) == t_idx).float().mean()))
    best = min(table, key=lambda t: table[t][0])
    return best, table


# --------------------------------------------------------------------------------------
# 2. Differentiable contour (OCF-surrogate) machinery -- inlined from sec24_contour.py
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=16)
def _contour_ops(size, device_str):
    """Separable Gaussian derivative operators for scales 1, 2, 4 (zero outside canvas)."""
    r = torch.arange(size, dtype=torch.float64)
    d = r[:, None] - r[None, :]
    ops = []
    for s in (1, 2, 4):
        g = (-0.5 * (d / s).square()).exp() * (d.abs() <= 4 * s)
        g /= g[size // 2].sum().clone()
        ops.extend([g, -d * g / s ** 2, (d.square() / s ** 4 - 1 / s ** 2) * g])
    x = torch.stack(ops).to(device=torch.device(device_str), dtype=torch.float32)
    y = x[[2, 1, 0, 5, 4, 3, 8, 7, 6]]
    return x.transpose(-1, -2).contiguous(), y, x[3]


def contour_fields(images, border=8):
    """images (B, 64, 64) or (B, 1, 64, 64) float in [0,1] -> (B, 3 scales, 4 dirs, H, W)."""
    if images.ndim == 3:
        images = images[:, None]
    x = F.pad(images.float(), [border] * 4)
    horizontal, vertical, _ = _contour_ops(x.size(-1), str(x.device))
    hessian = vertical @ (x @ horizontal)                       # (B, 9, H, W)
    yy, xy, xx = hessian.reshape(len(x), 3, 3, *x.shape[-2:]).unbind(2)
    avg = (xx + yy) * 0.5
    return torch.stack([xx, avg + xy, yy, avg - xy], dim=2)


def _blur(x, g):
    return g @ x @ g


def target_bank(glyphs01, border=8):
    """Pre-compute target fields + pooled energies for binary glyphs (B, 64, 64)."""
    t = contour_fields((glyphs01 >= 0.5).float(), border)
    _, _, g = _contour_ops(t.shape[-1], str(t.device))
    return t, _blur(t.square().sum(2), g)


@torch.no_grad()
def precompute_target_bank(glyphs01, border=8, device=None, store_device="cpu", batch=256):
    """Precompute (tf_all, te_all) once for the full C-glyph bank in float32.
    Storing on CPU (~1.0 GB RAM for C=2748, 0 VRAM) avoids recomputing target fields on every
    gray-optimisation batch while keeping GPU VRAM free."""
    dev = device if device is not None else torch.device("cpu")
    sdev = torch.device(store_device)
    tfs, tes = [], []
    with torch.autocast(device_type=dev.type, enabled=False):
        for s in range(0, len(glyphs01), batch):
            x = _to_tensor(glyphs01[s:s + batch], torch.float32, dev)
            tf, te = target_bank(x, border)
            tfs.append(tf.to(sdev))
            tes.append(te.to(sdev))
    return torch.cat(tfs, dim=0), torch.cat(tes, dim=0)


def expected_contour_scores(pred, t_fields, t_energy, border=8, shifts=True):
    """Factorised batched sec24 contour_scores.
    pred:     (B, 64, 64) or (B, 1, 64, 64) float in [0, 1] (may require grad)
    t_fields: (B, K, 3, 4, H, W) target fields;  t_energy: (B, K, 3, H, W)
    Returns (B, K) overlap scores in [0, 1] (identical to sec24 contour_scores pairwise)."""
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p = contour_fields(pred, border)                       # (B, 3, 4, H, W)
        h = p.shape[-1]
        _, _, g = _contour_ops(h, str(p.device))
        a = _blur(p.square().sum(2), g)[:, None]                # (B, 1, 3, H, W)
        p = p[:, None]                                          # (B, 1, 3, 4, H, W)
        if shifts:
            wide_t = F.pad(t_fields, (1, 1, 1, 1))
            wide_b = F.pad(t_energy, (1, 1, 1, 1))
            offsets = [(i, j) for i in range(3) for j in range(3)]
        else:
            wide_t, wide_b, offsets = t_fields, t_energy, [(0, 0)]
        agreement = None
        for i, j in offsets:
            shifted = wide_t[..., i:i + h, j:j + h]
            energy = wide_b[..., i:i + h, j:j + h]
            cross = _blur((p * shifted).sum(3), g)              # (B, K, 3, H, W)
            cos2 = (cross.relu().square() / (a * energy).clamp_min(1e-18)).clamp_max(1)
            agreement = cos2 if agreement is None else torch.maximum(agreement, cos2)
        shared = (torch.minimum(a, t_energy) * agreement).sum((2, 3, 4))
        union = (a + t_energy).sum((2, 3, 4)) - shared
        return torch.where(union > 0, shared / union.clamp_min(1e-12), torch.ones_like(union))


# --------------------------------------------------------------------------------------
# 3. (C, C) OCF matrix for expected-OCF selection
# --------------------------------------------------------------------------------------
@torch.no_grad()
def contour_descriptors(glyphs01, device, grid=8, batch=512):
    """sec24 contour_features: unit vectors whose dot products approximate visual similarity."""
    dev = torch.device(device)
    out = []
    with torch.autocast(device_type=dev.type, enabled=False):
        for s in range(0, len(glyphs01), batch):
            x = _to_tensor(glyphs01[s:s + batch], torch.float32, dev)
            f = contour_fields(x, 0).flatten(1, 2)              # (B, 12, 64, 64)
            signed = torch.cat([f.relu(), (-f).relu()], dim=1)
            pooled = F.adaptive_avg_pool2d(signed, grid)
            pooled = pooled.view(len(x), 2, 3, -1).transpose(1, 2).flatten(2)
            out.append(F.normalize(F.normalize(pooled, dim=2).flatten(1), dim=1))
    return torch.cat(out)


def _ocf_poly_feats(c8, c4):
    return np.stack([np.ones_like(c8), c8, c8 ** 2, c8 ** 3, c8 ** 8, c4, c4 ** 2, c8 * c4], axis=-1)


@torch.no_grad()
def build_ocf_matrix(glyphs01, device, score_fn=None, n_pairs=3000, seed=0, verbose=True):
    """(C, C) float32 matrix O[j, i] ~ OCF(pred=glyph_j, target=glyph_i) / 100, diag = 1.
    Without score_fn: clamp(cos8, 0) (uncalibrated, monotone proxy).
    With score_fn(pred01 (n,64,64), tgt01 (n,64,64)) -> OCF in [0, 100] (e.g. the inlined
    official GPU scorer): least-squares polynomial calibration on random + near-neighbour pairs."""
    t0 = time.time()
    d8 = contour_descriptors(glyphs01, device, grid=8)
    d4 = contour_descriptors(glyphs01, device, grid=4)
    c8 = (d8 @ d8.T).clamp_min(0)
    c4 = (d4 @ d4.T).clamp_min(0)
    C = len(glyphs01)
    if score_fn is None:
        O = c8.clone()
        O.fill_diagonal_(1.0)
        return O.float(), {"calibrated": False}
    rng = np.random.default_rng(seed)
    n_rand = n_pairs // 2
    ia = rng.integers(0, C, n_rand)
    ib = rng.integers(0, C, n_rand)
    # near neighbours (where posterior mass concentrates): rank 1..min(30, C-1) by cos8
    k_nn = min(31, C)
    if k_nn > 1:
        nn_idx = torch.topk(c8, k_nn, dim=1).indices[:, 1:].cpu().numpy()
        ja = rng.integers(0, C, n_pairs - n_rand)
        jb = nn_idx[ja, rng.integers(0, nn_idx.shape[1], len(ja))]
        pa = np.concatenate([ia, ja])
        pb = np.concatenate([ib, jb])
    else:
        pa, pb = ia, ib
    keep = pa != pb
    pa, pb = pa[keep], pb[keep]
    y = np.asarray(score_fn(glyphs01[pa].astype(np.float32), glyphs01[pb].astype(np.float32)),
                   dtype=np.float64) / 100.0
    c8n, c4n = c8.cpu().numpy(), c4.cpu().numpy()
    X = _ocf_poly_feats(c8n[pa, pb].astype(np.float64), c4n[pa, pb].astype(np.float64))
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = np.clip(X @ coef, 0, 1)
    r2 = 1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    ct = torch.as_tensor(coef, dtype=torch.float32, device=c8.device)
    O = (ct[0] + ct[1] * c8 + ct[2] * c8 ** 2 + ct[3] * c8 ** 3 + ct[4] * c8 ** 8
         + ct[5] * c4 + ct[6] * c4 ** 2 + ct[7] * c8 * c4).clamp(0.0, 0.99)
    O.fill_diagonal_(1.0)
    info = {"calibrated": True, "r2": float(r2), "n_pairs": int(len(pa)), "sec": time.time() - t0}
    if verbose:
        print(f"  [OCF matrix] calibrated on {len(pa)} official-scored pairs: R2={r2:.3f} "
              f"(off-diag mean {float(O.mean()):.3f}, {time.time()-t0:.1f}s)", flush=True)
    return O.float(), info


@torch.no_grad()
def expected_ocf_select(P, O, top_m=32, chunk=1024):
    """P (N, C) torch, O (C, C) torch (O[j, i]) -> (sel (N,) long, exp_score (N,) float).
    When top_m is an int < C, renormalises P over each row's top-M candidates before multiplying
    by O.T so near-zero tail mass cannot bias selection toward high-row-mean hub glyphs."""
    sels, scores = [], []
    C = P.shape[1]
    use_top = top_m is not None and int(top_m) < C
    m = int(top_m) if use_top else C
    for s in range(0, len(P), chunk):
        ps = P[s:s + chunk]
        if use_top:
            w, idx = torch.topk(ps, m, dim=1)
            w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
            # (chunk, m) @ (m, C) via sparse scatter or gather; chunk*C is tiny (~1024*2748 = 11 MB)
            p_top = torch.zeros_like(ps).scatter_(1, idx, w)
            e = p_top @ O.T
        else:
            e = ps @ O.T
        v, j = e.max(dim=1)
        sels.append(j)
        scores.append(v)
    return torch.cat(sels), torch.cat(scores)


# --------------------------------------------------------------------------------------
# 4. Gated gray expected-OCF images
# --------------------------------------------------------------------------------------
def optimize_gray_images(cand_idx, cand_w, glyph_t, crisp_idx, cfg, target_cache=None, verbose=False):
    """cand_idx (B, K) long, cand_w (B, K) float (rows sum to 1), glyph_t (C, 64, 64) float {0,1}
    on device, crisp_idx (B,) long. Optional target_cache=(tf_all, te_all) from precompute_target_bank.
    Returns (gray_u8 (B,64,64) uint8 tensor, e_gray (B,), e_crisp (B,))."""
    border = int(cfg["gray_border"])
    n_steps = int(cfg["gray_steps"])
    shift_from = n_steps - int(cfg["gray_shift_steps"])
    B, K = cand_idx.shape
    dev = glyph_t.device
    flat_idx = cand_idx.reshape(-1)
    t_imgs = glyph_t[flat_idx]                                             # (B*K, 64, 64)
    with torch.no_grad():
        if target_cache is not None:
            tf_all, te_all = target_cache
            idx_c = flat_idx.to(tf_all.device)
            tf = tf_all[idx_c].to(dev, non_blocking=True)
            te = te_all[idx_c].to(dev, non_blocking=True)
        else:
            tf, te = target_bank(t_imgs, border)
        tf = tf.reshape(B, K, *tf.shape[1:])
        te = te.reshape(B, K, *te.shape[1:])
        wmean = (cand_w[:, :, None, None] * t_imgs.reshape(B, K, 64, 64)).sum(1)
        # Normalise peak contrast to 1.0: OCF energy scales quadratically with pixel contrast,
        # so raw blurred wmean (~0.1-0.2) starts in a tiny-gradient valley.
        norm_wmean = wmean / wmean.amax(dim=(1, 2), keepdim=True).clamp_min(1e-3)
        if cfg.get("gray_init", "norm_wmean") == "top1_blend":
            init = 0.5 * glyph_t[crisp_idx] + 0.5 * norm_wmean
        else:
            init = norm_wmean
        logits = torch.logit(init.clamp(0.03, 0.97))
    logits = logits.detach().requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=float(cfg["gray_lr"]))
    for step in range(n_steps):
        x = torch.sigmoid(logits)
        s = expected_contour_scores(x, tf, te, border, step >= shift_from)  # (B, K)
        loss = -(cand_w * s).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        gray_u8 = (torch.sigmoid(logits) * 255.0).round().clamp(0, 255).to(torch.uint8)
        x_q = gray_u8.float() / 255.0
        e_gray = (cand_w * expected_contour_scores(x_q, tf, te, border, True)).sum(1)
        e_crisp = (cand_w * expected_contour_scores(glyph_t[crisp_idx], tf, te, border, True)).sum(1)
    return gray_u8, e_gray, e_crisp


def decode_task23_block(loglik, glyph01, O, cfg=None, device=None, label="", verbose=True,
                        gray_rows=None, use_sinkhorn=True, target_cache=None):
    """Full Task 2/3 decode for one block.
    loglik (N, C) numpy/torch (CPU or CUDA), glyph01 (C, 64, 64) float {0,1}, O (C, C) torch.
    gray_rows: optional subset of row indices eligible for gray optimisation (proxy evaluation).
    use_sinkhorn: True for full 2748-row blocks; False for subset proxies (n < C).
    target_cache: optional (tf_all, te_all) from precompute_target_bank.
    Returns (pred_u8 (N,64,64) numpy uint8, sel (N,) numpy crisp idx, diag dict)."""
    cfg = {**T23_DEFAULTS, **(cfg or {})}
    dev = device if device is not None else torch.device("cpu")
    t0 = time.time()
    if use_sinkhorn:
        P = sinkhorn_posteriors(loglik, cfg["temperature"], cfg["sinkhorn_iters"], dev)
    else:
        P = row_softmax_posteriors(loglik, cfg["temperature"], dev)
    N, C = P.shape
    O = O.to(dev)
    p1, amax = P.max(dim=1)
    if cfg["select"] == "expocf":
        sel, exp_sc = expected_ocf_select(P, O, top_m=cfg.get("expocf_top_m", 32))
    else:
        sel = amax
        exp_sc = (P * O[sel]).sum(1)
    glyph_t = _to_tensor(glyph01, torch.float32, dev)
    pred = (glyph_t[sel] * 255.0).to(torch.uint8)
    n_opt = n_gray = 0
    e_gain = 0.0
    if cfg["gray"]:
        unc_mask = p1 < float(cfg["conf_thresh"])
        if gray_rows is not None:
            keep = torch.zeros_like(unc_mask)
            keep[_to_tensor(gray_rows, torch.long, dev)] = True
            unc_mask &= keep
        unc = torch.nonzero(unc_mask).flatten()
        n_opt = int(len(unc))
        K = int(min(cfg["top_k"], C))
        bs = int(cfg["gray_batch"])
        for s in range(0, n_opt, bs):
            rows = unc[s:s + bs]
            w, idx = torch.topk(P[rows], K, dim=1)
            w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
            g_u8, e_g, e_c = optimize_gray_images(idx, w, glyph_t, sel[rows], cfg, target_cache=target_cache)
            use = e_g > e_c + float(cfg["gray_margin"])
            pred[rows[use]] = g_u8[use]
            n_gray += int(use.sum())
            e_gain += float((e_g - e_c).clamp_min(0)[use].sum())
    diag = {
        "block": label, "n": int(N), "mean_p1": float(p1.mean()),
        "frac_conf": float((p1 >= float(cfg["conf_thresh"])).float().mean()),
        "agree_argmax": float((sel == amax).float().mean()),
        "unique": int(len(torch.unique(sel))),
        "exp_ocf_proxy": float(exp_sc.mean()) * 100.0,
        "n_opt": n_opt, "n_gray": n_gray,
        "mean_gray_gain": e_gain / max(n_gray, 1) * 100.0,
        "sec": time.time() - t0,
    }
    if verbose:
        print(f"    [{label}] mean_p1={diag['mean_p1']:.3f} conf={diag['frac_conf']:.1%} "
              f"agree(MAP)={diag['agree_argmax']:.1%} uniq={diag['unique']} "
              f"ExpOCF_proxy={diag['exp_ocf_proxy']:.1f} | gray {n_gray}/{n_opt} "
              f"(+{diag['mean_gray_gain']:.2f} surrogate) | {diag['sec']:.1f}s", flush=True)
    return pred.cpu().numpy(), sel.cpu().numpy(), diag


# --------------------------------------------------------------------------------------
# 5. Labelled proxy evaluation (official scorer) -- optional Colab diagnostic
# --------------------------------------------------------------------------------------
def proxy_eval_task23(loglik, true_idx, glyph01, O, score_fn, cfg=None, n_eval=300,
                      device=None, seed=0, use_sinkhorn="auto", target_cache=None):
    """Compare MAP crisp / expected-OCF crisp / gated-gray outputs with the official scorer on a
    labelled proxy block (rows = held-out trials with known glyph index). Automatically uses
    row-softmax when `true_idx` does not cover all C classes 1-to-1. Returns dict of mean OCF."""
    cfg = {**T23_DEFAULTS, **(cfg or {})}
    dev = device if device is not None else torch.device("cpu")
    rng = np.random.default_rng(seed)
    t_idx = _to_tensor(true_idx, torch.long, torch.device("cpu")).numpy()
    ll_t = _to_tensor(loglik, torch.float32, dev)
    n_rows, n_cols = ll_t.shape
    if use_sinkhorn == "auto":
        do_sh = (n_rows == n_cols) and (len(np.unique(t_idx)) == n_cols)
    else:
        do_sh = bool(use_sinkhorn)
    rows = np.sort(rng.choice(len(t_idx), min(n_eval, len(t_idx)), replace=False))
    pred_g, sel, diag = decode_task23_block(
        ll_t, glyph01, O, cfg, dev, "proxy", verbose=False,
        gray_rows=rows, use_sinkhorn=do_sh, target_cache=target_cache,
    )
    P = (sinkhorn_posteriors(ll_t, cfg["temperature"], cfg["sinkhorn_iters"], dev)
         if do_sh else row_softmax_posteriors(ll_t, cfg["temperature"], dev))
    amax = P.argmax(1).cpu().numpy()
    tgt = glyph01[t_idx[rows]].astype(np.float32)
    res = {
        "map_crisp": float(np.mean(score_fn(glyph01[amax[rows]].astype(np.float32), tgt))),
        "expocf_crisp": float(np.mean(score_fn(glyph01[sel[rows]].astype(np.float32), tgt))),
        "gated_gray": float(np.mean(score_fn(pred_g[rows].astype(np.float32) / 255.0, tgt))),
        "top1": float((amax == t_idx).mean()),
        "n_eval": int(len(rows)), "n_gray": int(diag["n_gray"]), "mean_p1": diag["mean_p1"],
        "used_sinkhorn": do_sh,
    }
    return res


# --------------------------------------------------------------------------------------
# 6. Task 2 (cross-day) & Task 3 block runners using encoder's API
# --------------------------------------------------------------------------------------
def decode_task2_crossday(ens, blk, cand_desc_seen, glyph01, O, cfg=None, device=None,
                          block_features_fn=None, ensemble_scores_fn=None, label="task2",
                          verbose=True, target_cache=None, gray_rows=None):
    """Cross-day Task 2 (session5, 4-rep) decode using encoder's session-ID-free generic slot.
    `block_features(blk, ens, slot=ens['generic_slot'])` applies unsupervised per-block z-score
    (`stats='self'`) automatically to align cross-day drift."""
    bf_fn = block_features_fn if block_features_fn is not None else globals()["block_features"]
    es_fn = ensemble_scores_fn if ensemble_scores_fn is not None else globals()["ensemble_scores"]
    slot = int(ens["generic_slot"])
    flat, seq = bf_fn(blk, ens, slot)
    loglik = es_fn(ens, flat, seq, slot, cand_desc_seen, blk["n_reps"])
    pred_u8, sel, diag = decode_task23_block(loglik, glyph01, O, cfg=cfg, device=device, label=label,
                                             verbose=verbose, gray_rows=gray_rows, target_cache=target_cache)
    return pred_u8, sel, diag, loglik


def decode_task3_block(ens, blk, session_slot, cand_desc_seen, glyph01, O, cfg=None, device=None,
                       block_features_fn=None, ensemble_scores_fn=None, label="task3",
                       verbose=True, target_cache=None, gray_rows=None):
    """Single-trial Task 3 (session1..4, 1-rep) decode using the block's per-session adapter slot."""
    bf_fn = block_features_fn if block_features_fn is not None else globals()["block_features"]
    es_fn = ensemble_scores_fn if ensemble_scores_fn is not None else globals()["ensemble_scores"]
    slot = int(session_slot)
    flat, seq = bf_fn(blk, ens, slot)
    loglik = es_fn(ens, flat, seq, slot, cand_desc_seen, blk["n_reps"])
    pred_u8, sel, diag = decode_task23_block(loglik, glyph01, O, cfg=cfg, device=device, label=label,
                                             verbose=verbose, gray_rows=gray_rows, target_cache=target_cache)
    return pred_u8, sel, diag, loglik


# --------------------------------------------------------------------------------------
# 7. Submission packaging (gray uint8 PNGs allowed for Tasks 2/3; Task 1 binary {0, 255})
# --------------------------------------------------------------------------------------
def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    b = buf.getvalue()
    if len(b) > 65536:
        raise ValueError(f"PNG exceeds 64 KB limit ({len(b)} bytes)")
    return b


def validate_predictions(preds_by_task: dict, binary_tasks=("task1",)):
    """Validate exact sample-ID coverage and (64, 64) uint8 arrays.
    Tasks in `binary_tasks` must be crisp {0, 255}; Tasks 2/3 allow gray uint8 PNGs
    (the host OCF scorer reads PNG/255 directly and does not binarise)."""
    stats = {}
    for task, expected_n in EXPECTED_COUNTS.items():
        got = preds_by_task.get(task, {})
        expected_ids = {f"test_{task}_pic{i}" for i in range(expected_n)}
        if set(got.keys()) != expected_ids:
            raise ValueError(
                f"[{task}] sample-ID mismatch: got {len(got)}, expected {expected_n} "
                f"(missing={len(expected_ids - set(got))}, extra={len(set(got) - expected_ids)})"
            )
        n_gray = n_blank = 0
        for sid, arr in got.items():
            if arr.shape != GLYPH_SIZE or arr.dtype != np.uint8:
                raise ValueError(f"{sid}: expected (64, 64) uint8, got {arr.shape} {arr.dtype}")
            is_bin = bool(np.all((arr == 0) | (arr == 255)))
            if task in binary_tasks and not is_bin:
                raise ValueError(f"{sid}: {task} prediction must be binary {{0, 255}}")
            n_gray += int(not is_bin)
            n_blank += int(arr.max() == 0)
        stats[task] = dict(n=expected_n, gray=n_gray, blank=n_blank)
    return stats


def write_submissions(preds_by_task: dict, out_dir, png_zip_name="submission.zip",
                      kaggle_zip_name="kaggle_submission.zip", write_png_zip=True):
    """Write validated 30,200-image `submission.zip` and `kaggle_submission.zip` (`submission.csv`).
    Allows gray uint8 PNGs for Tasks 2/3 while enforcing binary {0, 255} for Task 1."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = validate_predictions(preds_by_task, binary_tasks=("task1",))
    kaggle_zip = out_dir / kaggle_zip_name
    sub_zip = out_dir / png_zip_name if write_png_zip else None
    rows = [(task, f"test_{task}_pic{i}") for task, n in EXPECTED_COUNTS.items() for i in range(n)]
    cache = {}  # identical arrays (crisp glyphs / blanks) are PNG-encoded once
    z_png = zipfile.ZipFile(sub_zip, "w", compression=zipfile.ZIP_STORED) if write_png_zip else None
    try:
        with zipfile.ZipFile(kaggle_zip, "w", compression=zipfile.ZIP_DEFLATED) as z_kag:
            with z_kag.open("submission.csv", "w") as raw_csv, io.TextIOWrapper(raw_csv, newline="") as dest:
                writer = csv.writer(dest)
                writer.writerow(["sample_id", "prediction"])
                for task, sid in rows:
                    arr = preds_by_task[task][sid]
                    key = arr.tobytes()
                    if key not in cache:
                        b = _png_bytes(arr)
                        cache[key] = (b, base64.b64encode(b).decode("ascii"))
                    b, b64 = cache[key]
                    if z_png is not None:
                        z_png.writestr(f"{task}/{sid}.png", b)
                    writer.writerow([sid, b64])
    finally:
        if z_png is not None:
            z_png.close()
    print(
        f"\n[Packaging] {len(rows):,} verified 64x64 mode='L' PNGs "
        f"(gray: task2={stats['task2']['gray']}, task3={stats['task3']['gray']}; "
        f"blank: {sum(s['blank'] for s in stats.values())})",
        flush=True,
    )
    for p in (sub_zip, kaggle_zip):
        if p is not None:
            print(f"  - {p} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)
    return sub_zip, kaggle_zip


def verify_kaggle_zip(kaggle_zip, expect_black_tasks=()):
    """Decode every unique PNG in submission.csv and verify exact 30,200-row order, IDs, mode='L' 64x64."""
    order = [(task, f"test_{task}_pic{i}") for task, n in EXPECTED_COUNTS.items() for i in range(n)]
    counts = {t: dict(rows=0, gray=0, blank=0) for t in EXPECTED_COUNTS}
    with zipfile.ZipFile(kaggle_zip) as z:
        assert z.namelist() == ["submission.csv"], f"Unexpected entries: {z.namelist()}"
        with z.open("submission.csv") as f:
            reader = csv.reader(io.TextIOWrapper(f, newline=""))
            assert next(reader) == ["sample_id", "prediction"], "bad header"
            rows = list(reader)
    assert len(rows) == 30200, f"Expected 30200 rows, got {len(rows)}"
    decoded = {}
    for (task, sid_exp), (sid, b64) in zip(order, rows):
        assert sid == sid_exp, f"row order mismatch: {sid} != {sid_exp}"
        if b64 not in decoded:
            im = Image.open(io.BytesIO(base64.b64decode(b64)))
            assert im.format == "PNG" and im.mode == "L" and im.size == (64, 64), sid
            arr = np.asarray(im, dtype=np.uint8)
            decoded[b64] = (bool(np.all((arr == 0) | (arr == 255))), arr.max() == 0)
        is_bin, is_blank = decoded[b64]
        if task == "task1":
            assert is_bin, f"Task 1 PNG must be binary {{0, 255}}: {sid}"
        if task in expect_black_tasks:
            assert is_blank, f"{task} row must be all-black: {sid}"
        counts[task]["rows"] += 1
        counts[task]["gray"] += int(not is_bin)
        counts[task]["blank"] += int(is_blank)
    for t, c in counts.items():
        assert c["rows"] == EXPECTED_COUNTS[t], (t, c)
    print(
        f"Verified {kaggle_zip}: 30,200 rows | "
        + " | ".join(f"{t}: {c['rows']} rows, {c['gray']} gray, {c['blank']} blank" for t, c in counts.items()),
        flush=True,
    )
    return counts


def save_prediction_preview(preds_by_task: dict, out_dir, n_cols: int = 12,
                            tasks=("task1", "task2", "task3"), name: str = "preview_predictions.png") -> Path:
    """Save a (len(tasks) x n_cols) visual preview grid for Colab inspection."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pad, cell = 4, 68
    canvas = np.full((len(tasks) * cell + pad, n_cols * cell + pad), 40, dtype=np.uint8)
    for r, task in enumerate(tasks):
        for c in range(n_cols):
            arr = preds_by_task.get(task, {}).get(f"test_{task}_pic{c}")
            if arr is not None:
                canvas[pad + r * cell:pad + r * cell + 64, pad + c * cell:pad + c * cell + 64] = arr
    path = out_dir / name
    Image.fromarray(canvas, mode="L").save(path)
    return path


# %% [markdown]
# ## 6. Runtime Bookkeeping Table


# %%
# Runtime bookkeeping table (prints per-stage wall-clock timing at the end of the notebook).
RUNTIME = []  # list of (stage, seconds)


class timed:
    """Context manager: `with timed("mice1 train"):` appends (stage, seconds) to RUNTIME."""

    def __init__(self, stage):
        self.stage = stage

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        RUNTIME.append((self.stage, time.time() - self.t0))
        print(f"  [time] {self.stage}: {RUNTIME[-1][1]:.1f}s", flush=True)
        return False


def print_runtime_table():
    total = sum(s for _, s in RUNTIME)
    print(f"{'stage':<48s} {'sec':>8s} {'min':>6s}")
    print("-" * 64)
    for stage, sec in RUNTIME:
        print(f"{stage:<48s} {sec:8.1f} {sec / 60:6.2f}")
    print("-" * 64)
    print(f"{'TOTAL (timed stages)':<48s} {total:8.1f} {total / 60:6.2f}")


# %% [markdown]
# ## 7. End-to-End Pipeline


# %%
@torch.no_grad()
def _shifted_ocf_pair_scorer(pred01: np.ndarray, tgt01: np.ndarray, device=None, batch: int = 128) -> np.ndarray:
    """Fast batched 9-shift directional contour OCF scorer in [0, 100] (inlined sec24_contour)."""
    dev = device if device is not None else DEVICE
    out = []
    with torch.autocast(device_type=dev.type, enabled=False):
        for s in range(0, len(pred01), batch):
            p = torch.as_tensor(pred01[s:s + batch], dtype=torch.float32, device=dev)
            t = torch.as_tensor(tgt01[s:s + batch], dtype=torch.float32, device=dev)
            tf, te = target_bank(t, border=8)
            sc = expected_contour_scores(p, tf[:, None], te[:, None], border=8, shifts=True)[:, 0]
            out.append((sc * 100.0).cpu().numpy())
    return np.concatenate(out, axis=0)


def _load_or_build_ocf_2748(train_bin_f32: np.ndarray, cache_dir: Path, device: torch.device,
                            calibrate: bool = True, smoke_test: bool = False) -> torch.Tensor:
    cache_path = cache_dir / "ocf_mat_2748_v2.npy"
    if cache_path.exists() and not smoke_test:
        arr = np.load(cache_path)
        if arr.shape == (len(train_bin_f32), len(train_bin_f32)):
            print(f"[OCF 2748] Loaded cached matrix: {cache_path}", flush=True)
            return torch.as_tensor(arr, dtype=torch.float32)
    do_cal = calibrate and not (smoke_test and device.type == "cpu")
    score_fn = (lambda p, t: _shifted_ocf_pair_scorer(p, t, device=device)) if do_cal else None
    n_pairs = 500 if smoke_test else 2500
    O, _ = build_ocf_matrix(train_bin_f32, device=device, score_fn=score_fn, n_pairs=n_pairs, verbose=True)
    O_cpu = O.cpu()
    if not smoke_test:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, O_cpu.numpy().astype(np.float32))
    return O_cpu


def run_pipeline(
    data_dir, out_dir, cache_dir, font_path=None,
    epochs: int = 60,
    archs=("gru", "transformer", "tcn", "gru", "transformer", "tcn"),
    enc_seeds: int = 3,
    use_checkpoints: bool = True, smoke_test: bool = False,
    t1_sinkhorn_t: float = 1.5, t1_self_train: bool = True,
    t1_self_train_steps: int = 200, t1_self_train_l2: float = 30.0,
    t1_use_eb_mice2: bool = True, t1_use_4sess_clip_eb: bool = True,
    t1_soft_fuse_weight: float = 0.0, t1_fusion_weights=T1_FUSION_WEIGHTS,
    t1_decision_mode: str = T1_DECISION_MODE,
    t23_calibrate_ocf: bool = True, t23_auto_temp: bool = True,
    t23_expocf_top_m: int = 32, t23_gray_enable: bool = True,
    t23_gray_conf_thresh: float = 0.60, t23_gray_top_k: int = 12,
    t23_gray_steps: int = 32, t23_gray_batch: int = 96,
    run_proxy_eval: bool = False,
):
    RUNTIME.clear()
    data_dir, out_dir, cache_dir = Path(data_dir), Path(out_dir), Path(cache_dir)
    device = DEVICE
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== Visual BCI v3 Full Pipeline (Option B+ Hybrid) | Device: {device} ({dev_name}) | smoke={smoke_test} ===", flush=True)

    catalog = json.loads((data_dir / "catalog.json").read_text(encoding="utf-8"))
    sr_hz = int(catalog["sample_rate_hz"])
    test_blocks = [b for b in catalog["blocks"] if b["split"] == "test"]
    with np.load(data_dir / "train" / "pictures.npz", allow_pickle=False) as bank_f:
        train_raw_u8 = bank_f["images"]
    train_bin_f32 = (train_raw_u8 >= 128).astype(np.float32)

    with timed("Task1 340-char dict (SourceHanSans v2.005)"):
        novel_bin_f32, novel_u8, novel_chars, dict_diag = build_task1_dictionary(
            train_raw_u8, cache_dir, local_font_path=font_path
        )
        print(f"  [Task1 Dict] cached={dict_diag['cached']} matched_r mean={dict_diag['matched_r_mean']:.4f} "
              f"min={dict_diag['matched_r_min']:.4f} (340 candidates, last='{novel_chars[-1]}')", flush=True)
        if not dict_diag["cached"] and "font_path" in dict_diag:
            val_idx = np.linspace(0, len(train_raw_u8) - 1, 64, dtype=int)
            r_val = validate_renderer_against_train(train_raw_u8, dict_diag["matched_train_chars"],
                                                    dict_diag["font_path"], sample_indices=val_idx)
            print(f"  [Renderer Check 64 chars] mean_iou={r_val['mean_iou']:.4f} "
                  f"exact_px={r_val['mean_exact_px']:.4f} exact_100%={r_val['exact_100pct']}/{r_val['n']}", flush=True)

    with timed("Task1 340x340 pairwise OCF matrix"):
        ocf_cache = None if (smoke_test and device.type == "cpu") else (cache_dir / "ocf_340_v2005.npy")
        ocf_340 = compute_pairwise_ocf_matrix(
            novel_bin_f32, device=device, border=8,
            shifts=not (smoke_test and device.type == "cpu"), cache_path=ocf_cache,
        )
        print(f"  [OCF 340] shape={ocf_340.shape} off-diag mean={float(ocf_340.mean()):.2f}", flush=True)

    with timed("9-shift OCF visual descriptor bank"):
        bank = prepare_image_bank(train_bin_f32, device=device)
        cand_desc_seen = bank["desc9"]
        cand_desc_novel = candidate_descriptors(bank, novel_bin_f32, device=device)
        print(f"  [Visual Bank] seen={tuple(cand_desc_seen.shape)} novel={tuple(cand_desc_novel.shape)}", flush=True)

    with timed("Task2/3 2748x2748 OCF matrix & target bank"):
        O_2748 = _load_or_build_ocf_2748(train_bin_f32, cache_dir, device,
                                         calibrate=t23_calibrate_ocf, smoke_test=smoke_test)
        use_tcache = t23_gray_enable and not (smoke_test and device.type == "cpu")
        target_cache = precompute_target_bank(train_bin_f32, border=8, device=device, store_device="cpu") if use_tcache else None

    preds_by_task = {"task1": {}, "task2": {}, "task3": {}}
    diag_log = {"task1": [], "task2": [], "task3": []}
    ckpt_dir = (out_dir / "checkpoints_v3") if (use_checkpoints and not smoke_test) else None
    eff_epochs = 1 if smoke_test else int(epochs)
    eff_archs = tuple(dict.fromkeys(archs)) if smoke_test else tuple(archs)
    eff_enc_seeds = 1 if smoke_test else int(enc_seeds)
    eff_st_steps = min(5, int(t1_self_train_steps)) if smoke_test else int(t1_self_train_steps)
    smoke_n = 160

    for mouse in ("mice1", "mice2"):
        n_units = N_UNITS_BY_MOUSE[mouse]
        print(f"\n==================== {mouse.upper()} ({n_units} units) ====================", flush=True)

        with timed(f"{mouse}: load 40-250ms train counts"):
            sess_counts = [
                load_train_session_counts(data_dir / "train" / mouse / f"{s}.npz", n_units, sr=sr_hz)
                for s in SESSIONS_TRAIN
            ]
            if smoke_test:
                sess_train = [{"c42": sc["c42"][:smoke_n], "c10": sc["c10"][:smoke_n]} for sc in sess_counts]
                bank_train = {**bank, "desc9": bank["desc9"][:, :smoke_n], "quad9": bank["quad9"][:, :smoke_n],
                              "patch4_9": bank["patch4_9"][:, :smoke_n], "layout9": bank["layout9"][:, :smoke_n]}
            else:
                sess_train, bank_train = sess_counts, bank

        with timed(f"{mouse}: train/resume hybrid ({','.join(eff_archs)} + {eff_enc_seeds}xEnc)"):
            ens = train_ensemble(
                mouse=mouse, n_units=n_units, sess_counts=sess_train, bank=bank_train,
                device=device, ckpt_dir=ckpt_dir, archs=eff_archs,
                epochs=eff_epochs, enc_seeds=eff_enc_seeds, smoke_test=smoke_test,
            )
            del sess_counts, sess_train

        with timed(f"{mouse}: Task 1 decode (4 blocks)"):
            t1_meta = sorted([b for b in test_blocks if b["mouse"] == mouse and b["task"] == "task1"],
                             key=lambda b: SESSION_TO_IDX[b["session"]])
            t1_blocks = {}
            for b in t1_meta:
                blk = load_test_block_counts(data_dir / b["path"], n_units, sr=sr_hz)
                blk["session"] = b["session"]
                t1_blocks[b["session"]] = blk
            t1_out = run_task1_decode(
                ens=ens, t1_blocks=t1_blocks, cand_desc=cand_desc_novel, ocf_340=ocf_340,
                mouse=mouse, T=t1_sinkhorn_t, st_steps=eff_st_steps, st_l2=t1_self_train_l2,
                enable_self_train=t1_self_train, enable_mice2_eb=t1_use_eb_mice2,
                enable_clip_eb=t1_use_4sess_clip_eb, soft_fuse_weight=t1_soft_fuse_weight,
                fusion_weights=t1_fusion_weights, decision_mode=t1_decision_mode, compute_hungarian=True,
            )
            for sk, res in t1_out["blocks"].items():
                for sid_str, idx_pred in zip(res["sample_ids"], res["pred_idx"]):
                    preds_by_task["task1"][sid_str] = novel_u8[int(idx_pred)]
                top5 = np.argsort(-res["expected_ocf"])[:5]
                s_top = " ".join(f"{novel_chars[int(res['pred_idx'][i])]}({res['expected_ocf'][i]:.0f})" for i in top5)
                print(f"    [Task1 {mouse}/{sk}] mode={res.get('decision_mode', t1_decision_mode)} maxP: init={res['init_max_p']:.3f}->st={res['st_max_p']:.3f}"
                      f"->fin={res['mean_max_prob']:.3f} | ExpOCF={res['mean_expected_ocf']:.1f} "
                      f"uniq={res['unique_preds']}/340 HungAgree={res.get('mbr_hungarian_agree', 0):.1%} "
                      f"EB(enc={res['enc_eb_applied']},clip={res['clip_eb_applied']}) | top5: {s_top}", flush=True)
                diag_log["task1"].append({"block": f"{mouse}/{sk}", **{k: res[k] for k in
                                         ("mean_max_prob", "mean_expected_ocf", "unique_preds")}})

        T_t2, T_t3 = float(T23_DEFAULTS["temperature"]), float(T23_DEFAULTS["temperature"])
        if t23_auto_temp:
            pr_t2 = proxy_scores(ens, n_reps=4, slot_kind="generic")
            T_t2, _ = fit_temperature(pr_t2["loglik"], pr_t2["true_idx"], device=device)
            pr_t3 = proxy_scores(ens, n_reps=1, slot_kind="session")
            T_t3, _ = fit_temperature(pr_t3["loglik"], pr_t3["true_idx"], device=device)
            print(f"  [{mouse} Proxy Temp] Task2(generic,4-rep) T={T_t2} | Task3(session,1-rep) T={T_t3}", flush=True)
            if run_proxy_eval and not smoke_test:
                sf = lambda p, t: _shifted_ocf_pair_scorer(p, t, device=device)
                r2 = proxy_eval_task23(pr_t2["loglik"], pr_t2["true_idx"], train_bin_f32, O_2748, sf,
                                       cfg={"temperature": T_t2, "gray": t23_gray_enable}, n_eval=120, device=device)
                r3 = proxy_eval_task23(pr_t3["loglik"], pr_t3["true_idx"], train_bin_f32, O_2748, sf,
                                       cfg={"temperature": T_t3, "gray": t23_gray_enable}, n_eval=120, device=device)
                print(f"  [{mouse} Proxy OCF] T2={r2} | T3={r3}", flush=True)

        base_t23 = dict(
            expocf_top_m=t23_expocf_top_m, gray=t23_gray_enable, conf_thresh=t23_gray_conf_thresh,
            top_k=6 if smoke_test else t23_gray_top_k,
            gray_steps=4 if smoke_test else t23_gray_steps,
            gray_shift_steps=1 if smoke_test else max(1, t23_gray_steps // 4),
            gray_batch=16 if (smoke_test or device.type == "cpu") else t23_gray_batch,
        )
        g_cap = np.arange(8) if (smoke_test and device.type == "cpu") else None

        with timed(f"{mouse}: Task 2 decode (session5 cross-day)"):
            for b in [x for x in test_blocks if x["mouse"] == mouse and x["task"] == "task2"]:
                blk = load_test_block_counts(data_dir / b["path"], n_units, sr=sr_hz)
                pred_u8, _, d2, _ = decode_task2_crossday(
                    ens, blk, cand_desc_seen, train_bin_f32, O_2748,
                    cfg={**base_t23, "temperature": T_t2}, device=device,
                    label=f"Task2 {mouse}/{b['session']}", target_cache=target_cache, gray_rows=g_cap,
                )
                for sid_str, arr in zip(blk["sample_ids"], pred_u8):
                    preds_by_task["task2"][sid_str] = arr
                diag_log["task2"].append(d2)

        with timed(f"{mouse}: Task 3 decode (4 blocks)"):
            t3_meta = sorted([b for b in test_blocks if b["mouse"] == mouse and b["task"] == "task3"],
                             key=lambda b: SESSION_TO_IDX[b["session"]])
            for b in t3_meta:
                blk = load_test_block_counts(data_dir / b["path"], n_units, sr=sr_hz)
                pred_u8, _, d3, _ = decode_task3_block(
                    ens, blk, SESSION_TO_IDX[b["session"]], cand_desc_seen, train_bin_f32, O_2748,
                    cfg={**base_t23, "temperature": T_t3}, device=device,
                    label=f"Task3 {mouse}/{b['session']}", target_cache=target_cache, gray_rows=g_cap,
                )
                for sid_str, arr in zip(blk["sample_ids"], pred_u8):
                    preds_by_task["task3"][sid_str] = arr
                diag_log["task3"].append(d3)

        del ens
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with timed("Package submission.zip + kaggle_submission.zip"):
        sub_zip, kaggle_zip = write_submissions(preds_by_task, out_dir)
        preview_path = save_prediction_preview(preds_by_task, out_dir, n_cols=12)

    print("\n================ END-OF-RUN SUMMARY ================", flush=True)
    for t in ("task1", "task2", "task3"):
        ds = diag_log[t]
        if t == "task1":
            print(f"  TASK1 ({len(ds)} blk): mean_maxP={np.mean([x['mean_max_prob'] for x in ds]):.3f} | "
                  f"mean_ExpOCF={np.mean([x['mean_expected_ocf'] for x in ds]):.1f} | "
                  f"avg_uniq={np.mean([x['unique_preds'] for x in ds]):.0f}/340", flush=True)
        else:
            print(f"  {t.upper():5s} ({len(ds)} blk): mean_p1={np.mean([x['mean_p1'] for x in ds]):.3f} | "
                  f"ExpOCF_proxy={np.mean([x['exp_ocf_proxy'] for x in ds]):.1f} | "
                  f"gray={sum(x['n_gray'] for x in ds)}/{sum(x['n_opt'] for x in ds)}", flush=True)
    return sub_zip, kaggle_zip, preview_path


# %% CLI Entrypoint (mirrors Run Pipeline + Verification notebook cells)
import argparse


def parse_args():
    p = argparse.ArgumentParser(description="Visual BCI v3 Full Kaggle Submission Pipeline (Option B+ Hybrid)")
    p.add_argument("--data", type=str, default=DATA_DIR)
    p.add_argument("--out", type=str, default=OUT_DIR)
    p.add_argument("--cache", type=str, default=CACHE_DIR)
    p.add_argument("--font", type=str, default=FONT_PATH)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--enc-seeds", type=int, default=ENC_SEEDS)
    p.add_argument("--smoke-test", action="store_true", default=SMOKE_TEST)
    p.add_argument("--no-gray", action="store_true")
    p.add_argument("--no-self-train", action="store_true")
    p.add_argument("--no-ckpt", action="store_true")
    p.add_argument("--proxy-eval", action="store_true", default=RUN_PROXY_EVAL)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sub_zip, kaggle_zip, preview_path = run_pipeline(
        data_dir=args.data, out_dir=args.out, cache_dir=args.cache, font_path=args.font,
        epochs=args.epochs, archs=ARCHS, enc_seeds=args.enc_seeds,
        use_checkpoints=not args.no_ckpt, smoke_test=args.smoke_test,
        t1_sinkhorn_t=T1_SINKHORN_T, t1_self_train=not args.no_self_train,
        t1_self_train_steps=T1_SELF_TRAIN_STEPS, t1_self_train_l2=T1_SELF_TRAIN_L2,
        t1_use_eb_mice2=T1_USE_EB_MICE2, t1_use_4sess_clip_eb=T1_USE_4SESS_CLIP_EB,
        t1_soft_fuse_weight=T1_SOFT_FUSE_WEIGHT, t1_fusion_weights=T1_FUSION_WEIGHTS,
        t1_decision_mode=T1_DECISION_MODE,
        t23_calibrate_ocf=T23_CALIBRATE_OCF,
        t23_auto_temp=T23_AUTO_TEMP, t23_expocf_top_m=T23_EXPOCF_TOP_M,
        t23_gray_enable=not args.no_gray, t23_gray_conf_thresh=T23_GRAY_CONF_THRESH,
        t23_gray_top_k=T23_GRAY_TOP_K, t23_gray_steps=T23_GRAY_STEPS,
        t23_gray_batch=T23_GRAY_BATCH, run_proxy_eval=args.proxy_eval,
    )
    verify_kaggle_zip(kaggle_zip, expect_black_tasks=())
    with zipfile.ZipFile(sub_zip) as z:
        assert len(z.namelist()) == 30200, f"Expected 30200 PNGs, got {len(z.namelist())}"
    print("\n=== Measured Runtime Breakdown ===")
    print_runtime_table()

