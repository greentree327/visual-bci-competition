"""
================================================================================
ANNOTATED STUDY COPY — Task 1 Champion Architecture (~27 OCF on 275 Unseen Chars)
================================================================================
Original scripts:
  - gpu_task1_champions.py
  - gpu_common.py (key helpers `build_psth` and `DifferentiableOCFLossGPU`
    are included inline below so you can read the entire pipeline in one file!)

BIG-PICTURE ROADMAP (bridging Multivariate Analysis & Deep Learning -> 27 OCF):
  - Problem: Train on 2,473 seen Chinese characters, reconstruct 275 UNSEEN
    characters from 134 mouse V1 neurons (250 ms response, 4 sessions).
  - Metric (OCF): Grades multi-scale oriented stroke energy (0°, 45°, 90°, 135°
    at scales sigma=1,2,4) with +-1px shift tolerance. Blurry pixel averages
    collapse second derivatives -> terrible OCF.

  STAGE 0 (Features):
    * Brain -> Dual PSTH view: log1p multi-window flat summary + smoothed 10ms wave.
    * Image -> 4x4 pooled binary pixels + 3 scales x 4 orientations = 3,328-D
      stroke descriptor (avoids p >> n overfitting on 2,473 chars).

  STAGE 1 (3-Model Multi-Session CLIP = Nonlinear Contrastive CCA):
    * Maps Brain -> 256-D unit vector `u`, Image -> 256-D unit vector `v`.
    * Cross-entropy maximizes diagonal cosine similarity (u_i · v_i) and pushes
      wrong pairs apart. Ensembling 3 models gives a 768-D brain embedding `U`
      and a zero-shot similarity ranking over all 2,473 seen characters.

  STAGE 2 (4-Channel Retrieval-Augmented Prior = Vision RAG):
    * Even unseen Chinese characters share radicals & strokes with seen chars.
    * Uses Stage 1 similarity to build 4 spatial 64x64 hints (broad/med/sharp
      weighted averages + Top-1 neighbor), with `exclude_self=True` on train!

  STAGE 3 (Shifted-DiffOCF RAG-U-Net = Autoencoder + Skip Connections + OCF Loss):
    * Encoder compresses the 4-channel retrieved prior (64 -> 8).
    * Bottleneck injects the 768-D brain vector `U` to decide which strokes to
      keep, suppress, or move.
    * Decoder + skip connections restores crisp 64x64 edges.
    * Trained directly with `-DiffOCF(+-1px shift) + 1.5*BCE + 2.5*Dice`.

  STAGE 4 (CLIP-Conditioned Rectified Flow = Fast Generative Diffusion Cousin):
    * Learns a straight-line velocity field from noise -> clean character
      conditioned on `U` with Classifier-Free Guidance (CFG=2.0).
    * Final blend: 0.75 * Shifted-RAG-UNet + 0.25 * Rectified Flow.
================================================================================
"""

import math
import time
from itertools import product

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.fft import next_fast_len
from scipy.ndimage import gaussian_filter1d


# ==============================================================================
# STAGE 0A: BRAIN FEATURE EXTRACTION (from gpu_common.py)
# ==============================================================================
def build_psth(counts_5ms):
    """Turn raw sparse 5ms spike counts into two clean neural representations.

    Input:
      counts_5ms: (N_chars, R_repeats, U_neurons=134, 50_bins)  [50 * 5ms = 250ms]

    Why `log1p(x) = ln(1 + x)`?
      Spike counts are Poisson-like & right-skewed (many 0s, occasional big bursts).
      `log1p` stabilizes variance (like Box-Cox) so bursts don't dominate dot products.

    Why Gaussian smoothing along time?
      Neurons have +-10-20ms trial-to-trial timing jitter. Smoothing turns discrete
      spikes into overlapping firing-rate curves (PSTH = Peri-Stimulus Time Histogram).

    Returns:
      flat: (N, R, 134 * 14 = 1876)  -- multi-scale temporal summary for the MLP branch
      seq:  (N, R, 134, 25)          -- smooth 10ms time-series for the 1D-CNN branch
    """
    N, R, U, _ = counts_5ms.shape

    # 1) Total spikes across full 250ms window -> (N, R, U)
    c250 = np.log1p(counts_5ms.sum(axis=-1))

    # 2) Five 50ms windows (0-50, 50-100, ..., 200-250ms) -> (N, R, U, 5)
    c50 = np.log1p(counts_5ms.reshape(N, R, U, 5, 10).sum(axis=-1))

    # 3) Re-bin 5ms -> 10ms (25 bins total) -> (N, R, U, 25)
    c10 = counts_5ms.reshape(N, R, U, 25, 2).sum(axis=-1)

    # 4) Fine temporal wave (sigma=1.5 bins = 15ms) -> kept as sequence for 1D-CNN
    psth_15 = np.log1p(gaussian_filter1d(c10, sigma=1.5, axis=-1))

    # 5) Coarse smoothed wave (sigma=3.0 bins = 30ms), subsampled every 3rd bin (8 bins)
    psth_30 = np.log1p(gaussian_filter1d(c10, sigma=3.0, axis=-1))[:, :, :, 2::3]

    # Concatenate 1 + 5 + 8 = 14 features per neuron -> 134 * 14 = 1,876 flat features
    flat = np.concatenate([
        c250.reshape(N, R, -1),
        c50.reshape(N, R, -1),
        psth_30.reshape(N, R, -1),
    ], axis=-1).astype(np.float32)
    return flat, psth_15.astype(np.float32)


def zrow(S):
    """Row-wise z-score standardization so different CLIP models sit on the same scale."""
    return (S - S.mean(axis=1, keepdims=True)) / np.maximum(S.std(axis=1, keepdims=True), 1e-6)


# ==============================================================================
# STAGE 0B: DIFFERENTIABLE SHIFTED-OCF LOSS (from gpu_common.py)
# ==============================================================================
class DifferentiableOCFLossGPU(nn.Module):
    """Exact differentiable version of the competition OCF metric on GPU.

    Why write OCF in PyTorch?
      Standard BCE/MSE punishes a 1-pixel stroke shift as harshly as a missing
      stroke, forcing models to hedge with blurry grey clouds (terrible OCF!).
      By implementing OCF with differentiable FFT convolutions (`torch.fft.rfft2`),
      we can backpropagate `-OCF` directly into our U-Net decoder!

    How OCF works:
      1. At scales sigma in (1, 2, 4), compute Gaussian second derivatives
         (Gxx, Gyy, Gxy) and project onto 4 stroke orientations: 0°, 45°, 90°, 135°.
      2. Compute local stroke energy a = blur(||p||^2), b = blur(||t||^2).
      3. Check all 9 shifts (dy, dx) in {-1, 0, +1}^2 and take the maximum
         squared cosine similarity `agreement` in [0, 1].
      4. Fuzzy IoU: shared = min(a, b) * agreement; union = a + b - shared;
         OCF = 100 * sum(shared) / sum(union).
    """

    def __init__(self, directions, gaussian_spectrum_fn, sigmas=(1, 2, 4), use_shifts=True, pad=8, eps=1e-8):
        super().__init__()
        self.sigmas = sigmas
        self.use_shifts = use_shifts
        self.pad = pad
        self.eps = eps
        self.size = 64 + 2 * pad  # 80x80 after zero-padding 8px on each side
        self.pool = 2             # local energy blur radius (sigma=2)
        self._shapes = {}
        self._radii = {}

        # Precompute 2D FFT frequency spectra of Gaussian derivative kernels
        for sigma in set(sigmas) | {self.pool}:
            r = int(4 * sigma + 0.5)
            h = next_fast_len(self.size + 2 * r, real=True)
            self._radii[sigma] = r
            self._shapes[sigma] = (h, h)
            for dy, dx in ((0, 0), (0, 2), (2, 0), (1, 1)):
                if (sigma not in sigmas) and (dy, dx) != (0, 0):
                    continue
                ky = gaussian_spectrum_fn(sigma, dy, h, False)
                kx = gaussian_spectrum_fn(sigma, dx, h, True)
                spec = torch.as_tensor(ky[:, None] * kx[None, :], dtype=torch.complex64)
                self.register_buffer(f"k_{sigma}_{dy}_{dx}", spec)

        # Projection weights for 4 orientations: cos^2(th)*Gxx + sin^2(th)*Gyy + 2sin(th)cos(th)*Gxy
        self.dir_coeffs = [
            (float(np.cos(th) ** 2), float(np.sin(th) ** 2), float(2 * np.sin(th) * np.cos(th)))
            for th in directions
        ]

    def _conv(self, x, sigma, dy, dx):
        r = self._radii[sigma]
        shape = self._shapes[sigma]
        freq = torch.fft.rfft2(x, s=shape)
        out = torch.fft.irfft2(freq * getattr(self, f"k_{sigma}_{dy}_{dx}"), s=shape)
        return out[..., r:r + self.size, r:r + self.size]

    def _blur(self, x):
        return self._conv(x, self.pool, 0, 0)

    def _dir_fields(self, x, sigma):
        """Returns (B, 4_orientations, 80, 80) directional second-derivative stroke maps."""
        r = self._radii[sigma]
        shape = self._shapes[sigma]
        freq = torch.fft.rfft2(x, s=shape)
        gxx = torch.fft.irfft2(freq * getattr(self, f"k_{sigma}_0_2"), s=shape)[..., r:r + self.size, r:r + self.size]
        gyy = torch.fft.irfft2(freq * getattr(self, f"k_{sigma}_2_0"), s=shape)[..., r:r + self.size, r:r + self.size]
        gxy = torch.fft.irfft2(freq * getattr(self, f"k_{sigma}_1_1"), s=shape)[..., r:r + self.size, r:r + self.size]
        return torch.stack([c1 * gxx + c2 * gyy + c3 * gxy for c1, c2, c3 in self.dir_coeffs], dim=1)

    def forward(self, preds, targets):
        """preds, targets: (B, 64, 64) float32 on GPU. Returns per-sample OCF in [0, 100]."""
        p_pad = F.pad(preds, (self.pad,) * 4)
        t_pad = F.pad(targets, (self.pad,) * 4)
        total_shared = 0.0
        total_union = 0.0

        for sigma in self.sigmas:
            pd = self._dir_fields(p_pad, sigma)                 # (B, 4, 80, 80)
            a = self._blur(pd.square().sum(dim=1)).clamp_min(0.0)  # predicted stroke energy
            with torch.no_grad():
                td = self._dir_fields(t_pad, sigma)             # target stroke fields (fixed)
                b = self._blur(td.square().sum(dim=1)).clamp_min(0.0)

            if self.use_shifts:
                # Check all 9 shifts in {-1, 0, +1} x {-1, 0, +1} and take best cosine^2
                wide_t = F.pad(td, (1,) * 4)
                wide_b = F.pad(b, (1,) * 4)
                H, W = a.shape[-2:]
                dots, sh_bs = [], []
                for dy, dx in product((-1, 0, 1), repeat=2):
                    y, x = 1 - dy, 1 - dx
                    dots.append((pd * wide_t[..., y:y + H, x:x + W]).sum(dim=1))
                    sh_bs.append(wide_b[..., y:y + H, x:x + W])
                cross = self._blur(torch.stack(dots, dim=1)).clamp_min(0.0)
                sh_b_all = torch.stack(sh_bs, dim=1)
                cos2 = (cross.square() / (a[:, None] * sh_b_all + self.eps)).clamp_max(1.0)
                agreement = cos2.amax(dim=1)  # best match within +-1 pixel
            else:
                cross = self._blur((pd * td).sum(dim=1)).clamp_min(0.0)
                agreement = (cross.square() / (a * b + self.eps)).clamp_max(1.0)

            shared = torch.minimum(a, b) * agreement
            union = a + b - shared
            total_shared = total_shared + shared.sum(dim=(-2, -1))
            total_union = total_union + union.sum(dim=(-2, -1))

        return 100.0 * total_shared / (total_union + self.eps)


# ==============================================================================
# STAGE 1: MULTI-SESSION CLIP (= Nonlinear Contrastive CCA)
# ==============================================================================
class FastGPUClip(nn.Module):
    """Dual-encoder aligning Brain Activity -> u (256-D) and Image -> v (256-D).

    Bridge from Multivariate Analysis:
      Just like Canonical Correlation Analysis (CCA) projects X and Y to maximize
      correlation of matched pairs, CLIP uses two neural networks to project brain
      and image onto the 256-D unit sphere and maximizes diagonal cosine similarity
      `u_i · v_i` while pushing wrong pairs `u_i · v_j` apart via cross-entropy.
    """

    def __init__(self, flat_dim, img_dim, arch="dilated", n_sessions=4, emb_dim=256):
        super().__init__()
        self.arch = arch

        # --- Multi-Session Alignment ---
        # Electrode drift & arousal shift neuron firing rates across sessions 1-4.
        # Each session gets its own learnable affine calibration (scale * x + bias)
        # plus a 32-D session ID embedding.
        self.s_scale_f = nn.Parameter(torch.ones(n_sessions, flat_dim))
        self.s_bias_f = nn.Parameter(torch.zeros(n_sessions, flat_dim))
        self.s_scale_q = nn.Parameter(torch.ones(n_sessions, 134, 1))
        self.s_bias_q = nn.Parameter(torch.zeros(n_sessions, 134, 1))
        self.s_emb = nn.Embedding(n_sessions, 32)

        # --- Brain Temporal Branch (processes `xs` of shape (B, 134, 25)) ---
        if arch == "dilated":
            # Multi-scale dilated 1D-CNN with residual skips (dilations 1, 2, 4)
            # lets neurons combine fast 30ms onset bursts and slower 100ms waves.
            self.c1 = nn.Conv1d(134, 192, 3, padding=1, dilation=1)
            self.c2 = nn.Conv1d(192, 192, 3, padding=2, dilation=2)
            self.c3 = nn.Conv1d(192, 192, 3, padding=4, dilation=4)
            self.gn1, self.gn2, self.gn3 = nn.GroupNorm(8, 192), nn.GroupNorm(8, 192), nn.GroupNorm(8, 192)
            self.attn = nn.Linear(192, 1)  # learned attention weights over the 25 time bins
            t_out = 384                    # concat(attention_pool, mean_pool) = 192 + 192
        else:
            # Diverse second architecture ("tconv") for ensembling
            self.tconv = nn.Sequential(
                nn.Dropout(0.20),
                nn.Conv1d(134, 160, 5, padding=2), nn.GroupNorm(8, 160), nn.GELU(),
                nn.Conv1d(160, 160, 3, padding=1), nn.GroupNorm(8, 160), nn.GELU(),
            )
            t_out = 320                    # concat(mean_pool, max_pool) = 160 + 160

        # --- Brain Flat Branch (processes `xf` + session embedding) ---
        self.mlp = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(flat_dim + 32, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(512, 384), nn.LayerNorm(384), nn.GELU(),
        )

        # Fuse flat branch (384) + temporal branch (t_out) -> 256-D brain embedding `u`
        self.head = nn.Sequential(nn.Dropout(0.30), nn.Linear(384 + t_out, emb_dim))

        # --- Image Encoder (processes 3,328-D pooled pixel + oriented stroke descriptor) ---
        self.img_enc = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(img_dim, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(512, emb_dim),
        )

        # Learnable temperature scaling cosine similarity in [-1, 1] -> sharper logits
        self.log_temp = nn.Parameter(torch.tensor(np.log(14.0), dtype=torch.float32))

    def encode_brain(self, xf, xs, sid):
        xf_a = xf * self.s_scale_f[sid] + self.s_bias_f[sid]
        xs_a = xs * self.s_scale_q[sid] + self.s_bias_q[sid]

        if self.arch == "dilated":
            h = F.gelu(self.gn1(self.c1(F.dropout(xs_a, 0.20, self.training))))
            h = h + F.gelu(self.gn2(self.c2(F.dropout(h, 0.25, self.training))))
            h = h + F.gelu(self.gn3(self.c3(F.dropout(h, 0.25, self.training))))
            w = F.softmax(self.attn(h.transpose(1, 2)), dim=1)  # (B, 25, 1)
            ht = torch.cat([(h * w.transpose(1, 2)).sum(dim=-1), h.mean(dim=-1)], dim=-1)
        else:
            h = self.tconv(xs_a)
            ht = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)

        hf = self.mlp(torch.cat([xf_a, self.s_emb(sid)], dim=-1))
        # Unit-normalize so dot product (u @ v.T) is exact cosine similarity!
        return F.normalize(self.head(torch.cat([hf, ht], dim=-1)), dim=-1)

    def encode_img(self, x_img):
        return F.normalize(self.img_enc(x_img), dim=-1)


# ==============================================================================
# STAGE 2: 4-CHANNEL RETRIEVAL-AUGMENTED PRIOR (Vision RAG)
# ==============================================================================
def build_4ch_consensus(sim_mat, imgs_tr, exclude_self=False):
    """Build a 4-channel 64x64 spatial hint by retrieving similar SEEN characters.

    Why do this before the U-Net decoder?
      A pure decoder from a 768-D vector -> 64x64 image struggles to invent crisp
      strokes for UNSEEN characters. Even unseen Chinese characters share radicals
      and stroke layouts with the 2,473 seen characters!

    CRITICAL: `exclude_self=True` during training!
      When training the U-Net on the 2,473 seen characters, we MUST mask out
      each character's own self-match (`row[i] = -1e9`), otherwise the U-Net
      would just learn to copy Channel 4 (identity) and fail on unseen test chars!

    Returns: (N_queries, 4, 64, 64) tensor:
      Ch 0: Broad average (top 80 neighbors, temp=1.5) -> coarse global layout
      Ch 1: Medium average (top 40 neighbors, temp=3.0) -> main radical zones
      Ch 2: Sharp average  (top 15 neighbors, temp=6.0) -> strong stroke candidates
      Ch 3: Hard Top-1 nearest neighbor image           -> crisp stroke template
    """
    N_q = len(sim_mat)
    N_TR = len(imgs_tr)
    flat_tr = imgs_tr.reshape(N_TR, -1)
    chans = []

    for tau, tm in [(1.5, 80), (3.0, 40), (6.0, 15)]:
        probs = np.zeros((N_q, N_TR), dtype=np.float32)
        for i in range(N_q):
            row = sim_mat[i].copy()
            if exclude_self:
                row[i] = -1e9  # prevent data leakage during U-Net training!
            idx_m = np.argpartition(-row, tm)[:tm]
            lg = tau * (row[idx_m] - row[idx_m].max())
            pr = np.exp(lg)
            probs[i, idx_m] = pr / pr.sum()
        chans.append((probs @ flat_tr).reshape(N_q, 1, 64, 64))

    top1_imgs = []
    for i in range(N_q):
        row = sim_mat[i].copy()
        if exclude_self:
            row[i] = -1e9
        top1_imgs.append(imgs_tr[int(np.argmax(row))])
    chans.append(np.array(top1_imgs, dtype=np.float32)[:, None, :, :])

    return torch.as_tensor(np.concatenate(chans, axis=1), dtype=torch.float32)


# ==============================================================================
# STAGE 3: SHIFTED-DIFFOCF RAG-U-NET (= Autoencoder + Skip Connections)
# ==============================================================================
class ShiftedRAGUNet(nn.Module):
    """Convolutional Autoencoder with skip connections, conditioned on Brain `U`.

    Inputs:
      cons: (B, 4, 64, 64)  -- the 4 retrieved character hints from Stage 2
      emb:  (B, 768)        -- concatenated 3-CLIP brain embedding `U`

    How it works:
      1. Encoder downsamples the 4-channel retrieved hints: 64 -> 32 -> 16 -> 8.
      2. Bottleneck (8x8): projects the 768-D brain embedding `emb` into a
         (160, 8, 8) spatial map and concatenates it with the encoded hints.
         Here the brain signal decides WHICH retrieved strokes to keep or erase!
      3. Decoder upsamples 8 -> 16 -> 32 -> 64 while concatenating encoder skip
         connections (`h2, h1, h0`) so crisp stroke edges aren't lost in the bottleneck.

    Training loss (in training loop):
      loss = -ocf_shift_gpu(probs, yb).mean() + 1.5 * bce + 2.5 * dice.mean()
    """

    def __init__(self, in_ch=4, emb_dim=768):
        super().__init__()
        # Encoder: 64 -> 32 -> 16 -> 8
        self.enc1 = nn.Sequential(nn.Conv2d(in_ch, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU())
        self.down1 = nn.Sequential(nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.GroupNorm(8, 64), nn.GELU())
        self.down2 = nn.Sequential(nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.GroupNorm(8, 128), nn.GELU())
        self.down3 = nn.Sequential(nn.Conv2d(128, 160, 4, stride=2, padding=1), nn.GroupNorm(8, 160), nn.GELU())

        # Bottleneck: inject 768-D brain vector as a 160-ch 8x8 feature map
        self.emb_proj = nn.Sequential(nn.Dropout(0.35), nn.Linear(emb_dim, 160 * 8 * 8), nn.GELU())
        self.mid = nn.Sequential(nn.Conv2d(320, 160, 3, padding=1), nn.GroupNorm(8, 160), nn.GELU())

        # Decoder with U-Net skip connections: 8 -> 16 -> 32 -> 64
        self.up2 = nn.Sequential(nn.ConvTranspose2d(160, 96, 4, stride=2, padding=1), nn.GroupNorm(8, 96), nn.GELU())
        self.up1 = nn.Sequential(nn.ConvTranspose2d(96 + 128, 64, 4, stride=2, padding=1), nn.GroupNorm(8, 64), nn.GELU())
        self.up0 = nn.Sequential(nn.ConvTranspose2d(64 + 64, 32, 4, stride=2, padding=1), nn.GroupNorm(8, 32), nn.GELU())
        self.out = nn.Sequential(nn.Conv2d(32 + 32, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 1, 3, padding=1))

    def forward(self, cons, emb):
        h0 = self.enc1(cons)                              # (B,  32, 64, 64)
        h1 = self.down1(h0)                               # (B,  64, 32, 32)
        h2 = self.down2(h1)                               # (B, 128, 16, 16)
        h3 = self.down3(h2)                               # (B, 160,  8,  8)
        e_map = self.emb_proj(emb).view(-1, 160, 8, 8)    # (B, 160,  8,  8) from brain
        m = self.mid(torch.cat([h3, e_map], dim=1))       # fuse retrieved hints + brain
        u2 = self.up2(m)                                  # (B,  96, 16, 16)
        u1 = self.up1(torch.cat([u2, h2], dim=1))         # (B,  64, 32, 32) + skip h2
        u0 = self.up0(torch.cat([u1, h1], dim=1))         # (B,  32, 64, 64) + skip h1
        logits = self.out(torch.cat([u0, h0], dim=1))[:, 0]  # (B, 64, 64)   + skip h0
        return torch.sigmoid(logits), logits


# ==============================================================================
# STAGE 4: CLIP-CONDITIONED RECTIFIED FLOW (Fast Generative Model)
# ==============================================================================
def time_emb(t, dim=64):
    """Sinusoidal embedding of flow time t in [0, 1] (like Transformer positional encoding)."""
    freqs = torch.exp(-math.log(10000.0) * torch.arange(dim // 2, dtype=torch.float32, device=t.device) / (dim // 2))
    ang = (t * 100.0)[:, None] * freqs[None]
    return torch.cat([ang.cos(), ang.sin()], dim=1)


class FlowResBlock(nn.Module):
    """Residual conv block modulated by (time + brain embedding) via scale & shift (FiLM/AdaGN)."""

    def __init__(self, c_in, c_out, cond_dim=128):
        super().__init__()
        self.n1 = nn.GroupNorm(8, c_in)
        self.c1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.n2 = nn.GroupNorm(8, c_out)
        self.mod = nn.Linear(cond_dim, 2 * c_out)  # predicts per-channel (scale, bias)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, cond):
        h = self.c1(F.silu(self.n1(x)))
        sc, bi = self.mod(F.silu(cond)).chunk(2, dim=1)
        h = self.n2(h) * (1.0 + sc[:, :, None, None]) + bi[:, :, None, None]
        return self.skip(x) + self.c2(F.silu(h))


class ClipFlowUNet(nn.Module):
    """Generates a crisp 64x64 character from pure noise, guided by brain vector `U`.

    How Rectified Flow works:
      - Training: pick random t in [0, 1] and straight-line interpolate between
        clean image x0 in {-1, +1} and Gaussian noise eps:
            x_t = (1 - t) * x0 + t * eps
        Train the U-Net to predict the straight-line velocity `v = eps - x0` (MSE loss).
      - Classifier-Free Guidance (CFG): 10% of the time during training, replace
        the brain embedding with a learnable `null_c` (unconditional generation).
      - Sampling (20 Euler steps from t=1 -> 0):
            v_guided = v_uncond + cfg * (v_cond - v_uncond)   [cfg = 2.0]
            x = x - (1/20) * v_guided
        This steers the generated strokes strongly toward the brain embedding!
      - Final champion output:
            blend = 0.75 * ShiftedRAGUNet_2seed_avg + 0.25 * RectifiedFlow_4draw_avg
    """

    def __init__(self, cond_in=768):
        super().__init__()
        self.t_net = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128))
        self.c_net = nn.Sequential(nn.Linear(cond_in, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 128))
        self.null_c = nn.Parameter(torch.zeros(128))  # unconditional embedding for CFG
        self.inp = nn.Conv2d(1, 16, 3, padding=1)
        self.e1 = FlowResBlock(16, 16)
        self.d1 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.e2 = FlowResBlock(32, 32)
        self.d2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.m1 = FlowResBlock(64, 64)
        self.u2 = FlowResBlock(64 + 32, 32)
        self.u1 = FlowResBlock(32 + 16, 16)
        self.out = nn.Sequential(nn.GroupNorm(8, 16), nn.SiLU(), nn.Conv2d(16, 1, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t, cond_vec, drop=None):
        c = self.c_net(cond_vec)
        if drop is not None:
            c = torch.where(drop[:, None], self.null_c[None], c)
        emb = self.t_net(time_emb(t)) + c
        h1 = self.e1(self.inp(x), emb)
        h2 = self.e2(self.d1(h1), emb)
        hm = self.m1(self.d2(h2), emb)
        u2 = self.u2(torch.cat([F.interpolate(hm, scale_factor=2, mode="nearest"), h2], dim=1), emb)
        u1 = self.u1(torch.cat([F.interpolate(u2, scale_factor=2, mode="nearest"), h1], dim=1), emb)
        return self.out(u1)
