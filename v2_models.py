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
