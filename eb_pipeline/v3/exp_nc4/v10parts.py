# Parts of "SiClink v10 Open Solution" by shipeixing (Kaggle), Apache License 2.0. Unchanged except float16 + loss scaling in place of bfloat16.
from __future__ import annotations
import math,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from typing import Dict,List,Optional,Tuple


def warp_raw_bicubic(raw_1ch: torch.Tensor, dy_px: torch.Tensor, dx_px: torch.Tensor) -> torch.Tensor:
    """Differentiable sub-pixel 2-DOF bicubic warp on raw (B, 1, 64, 64) images matching shift_image_batch sign!

    Convention: out[y, x] = raw_1ch[y - dy_px, x - dx_px] (positive dy DOWN, positive dx RIGHT).
    Preserves ~100% sharp edge contrast at half-pixel shifts and matches integer shift_image_batch to <3e-6!
    """
    B, _, H, _ = raw_1ch.shape
    sf = 2.0 / float(H - 1)
    tx = -dx_px * sf
    ty = -dy_px * sf
    one = torch.ones_like(tx)
    zero = torch.zeros_like(tx)
    if tx.ndim == 0:
        row0 = torch.stack([one, zero, tx])
        row1 = torch.stack([zero, one, ty])
        theta = torch.stack([row0, row1], dim=0)[None].expand(B, 2, 3)
    else:
        row0 = torch.stack([one, zero, tx], dim=-1)
        row1 = torch.stack([zero, one, ty], dim=-1)
        theta = torch.stack([row0, row1], dim=1)
    grid = F.affine_grid(theta, raw_1ch.size(), align_corners=True)
    return F.grid_sample(raw_1ch, grid, mode="bicubic", padding_mode="zeros", align_corners=True)

class DifferentiableGaborDoG(nn.Module):
    """Exact differentiable separable GPU front-end: 1 lum + 8 oriented Gabor (2 scales) + optional 4 DoG ON/OFF (13-ch)."""

    def __init__(self, gabor_scales: int = 2, use_dog: bool = True):
        super().__init__()
        self.gabor_scales = gabor_scales
        self.use_dog = use_dog
        self.out_ch = 1 + 4 * gabor_scales + (4 if use_dog else 0)

        kxx = torch.tensor([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=torch.float32)[None, None]
        kyy = kxx.transpose(-1, -2).contiguous()
        kxy = torch.tensor([[0.25, 0, -0.25], [0, 0, 0], [-0.25, 0, 0.25]], dtype=torch.float32)[None, None]
        self.register_buffer("k_deriv", torch.cat([kxx, kyy, kxy], dim=0))

        sigmas = (1.5,) if gabor_scales == 1 else (1.2, 2.8)
        self.sigmas = sigmas
        self.rads = []
        for idx, sig in enumerate(sigmas):
            rad = int(math.ceil(3.0 * sig))
            self.rads.append(rad)
            g1 = self._make_g1(sig, rad)
            self.register_buffer(f"g1_y_{idx}", g1[None, None, :, None].contiguous())
            self.register_buffer(f"g1_x_{idx}", g1[None, None, None, :].contiguous())

        oris = []
        for deg in (0.0, 45.0, 90.0, 135.0):
            th = math.radians(deg)
            c, s = math.cos(th), math.sin(th)
            oris.append([c * c, s * s, 2.0 * s * c])
        self.register_buffer("ori_w", torch.tensor(oris, dtype=torch.float32))

        if use_dog:
            # Fine retinal/LGN DoG (0.8 vs 2.0) and coarse DoG (1.8 vs 4.5)
            self.dog_pairs = [(0.8, 2.0, 4.0), (1.8, 4.5, 4.0)]
            self.dog_rads = []
            for idx, (s1, s2, _) in enumerate(self.dog_pairs):
                r1, r2 = int(math.ceil(3.0 * s1)), int(math.ceil(3.0 * s2))
                self.dog_rads.append((r1, r2))
                g_a = self._make_g1(s1, r1)
                g_b = self._make_g1(s2, r2)
                self.register_buffer(f"dg_ay_{idx}", g_a[None, None, :, None].contiguous())
                self.register_buffer(f"dg_ax_{idx}", g_a[None, None, None, :].contiguous())
                self.register_buffer(f"dg_by_{idx}", g_b[None, None, :, None].contiguous())
                self.register_buffer(f"dg_bx_{idx}", g_b[None, None, None, :].contiguous())

    @staticmethod
    def _make_g1(sig: float, rad: int) -> torch.Tensor:
        coords = torch.arange(-rad, rad + 1, dtype=torch.float32)
        g1 = torch.exp(-0.5 * (coords / sig) ** 2)
        return g1 / g1.sum()

    def forward(self, x_lum: torch.Tensor) -> torch.Tensor:
        chans = [x_lum]
        for idx, (sig, rad) in enumerate(zip(self.sigmas, self.rads)):
            gy = getattr(self, f"g1_y_{idx}")
            gx = getattr(self, f"g1_x_{idx}")
            xs = F.conv2d(F.conv2d(x_lum, gy, padding=(rad, 0)), gx, padding=(0, rad))
            d3 = F.conv2d(xs, self.k_deriv, padding=1)
            d_phi = torch.einsum("oc,bchw->bohw", self.ori_w, d3)
            scale_gain = 3.0 if sig <= 1.8 else 6.0
            chans.append(torch.sqrt(d_phi.square() + 1e-4) * scale_gain)
        if self.use_dog:
            for idx, ((_, _, gain), (r1, r2)) in enumerate(zip(self.dog_pairs, self.dog_rads)):
                a = F.conv2d(F.conv2d(x_lum, getattr(self, f"dg_ay_{idx}"), padding=(r1, 0)), getattr(self, f"dg_ax_{idx}"), padding=(0, r1))
                b = F.conv2d(F.conv2d(x_lum, getattr(self, f"dg_by_{idx}"), padding=(r2, 0)), getattr(self, f"dg_bx_{idx}"), padding=(0, r2))
                dog = (a - b) * gain
                chans.append(F.relu(dog))
                chans.append(F.relu(-dog))
        return torch.cat(chans, dim=1)

class SwiGLUBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.25):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.w12 = nn.Linear(dim, 2 * hidden)
        self.drop = nn.Dropout(dropout)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(self.norm(x)).chunk(2, dim=-1)
        return x + self.w3(self.drop(F.silu(a) * b))

class SEBlock2D(nn.Module):
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(ch // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, mid),
            nn.ELU(inplace=True),
            nn.Linear(mid, ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x)[:, :, None, None]
        return x * w

class SEResBlock2D(nn.Module):
    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(ch),
            nn.ELU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(ch),
            SEBlock2D(ch, reduction=4),
        )
        self.act = nn.ELU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))

def _bin_per_trial(d: dict, n_units: int, edges_ms, sr: int = 30000) -> np.ndarray:
    trial_ptr = d["trial_ptr"]
    n_trials = len(trial_ptr) - 1
    edges_samp = np.asarray(edges_ms, dtype=np.float64) * (sr / 1000.0)
    n_bins = len(edges_ms) - 1
    events_per_trial = np.diff(trial_ptr)
    trial_idx = np.repeat(np.arange(n_trials, dtype=np.int64), events_per_trial)
    b_idx = np.searchsorted(edges_samp, d["spike_samples"], side="right") - 1
    valid = (b_idx >= 0) & (b_idx < n_bins)
    flat = (trial_idx[valid] * n_units + d["unit_index"][valid]) * n_bins + b_idx[valid]
    return np.bincount(flat, minlength=n_trials * n_units * n_bins).reshape(n_trials, n_units, n_bins).astype(np.float32)

def _raised_cos_per_trial(d: dict, n_units: int, centers_ms, width_ms: float, sr: int = 30000) -> np.ndarray:
    trial_ptr = d["trial_ptr"]
    n_trials = len(trial_ptr) - 1
    K = len(centers_ms)
    events_per_trial = np.diff(trial_ptr)
    trial_idx = np.repeat(np.arange(n_trials, dtype=np.int64), events_per_trial)
    t_ms = d["spike_samples"].astype(np.float32) * (1000.0 / sr)
    u_idx = d["unit_index"].astype(np.int64)
    out = np.zeros((n_trials, n_units, K), dtype=np.float32)
    for k, c in enumerate(centers_ms):
        dist = np.abs(t_ms - float(c))
        m = dist < width_ms
        if m.any():
            w = 0.5 * (1.0 + np.cos(np.pi * dist[m] / width_ms))
            out[:, :, k] = np.bincount(trial_idx[m] * n_units + u_idx[m], weights=w, minlength=n_trials * n_units).reshape(n_trials, n_units)
    return out

def zscore_session(X: np.ndarray, ref: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-(unit, bin) z-score across all trials in a session (or using ref stats for leak-free split).

    X shape: (..., U, B). Mean/std computed over all leading axes of ref (or X).
    """
    src = X if ref is None else ref
    axes = tuple(range(src.ndim - 2))
    mu = src.mean(axis=axes, keepdims=True)
    sd = src.std(axis=axes, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return ((X - mu) / sd).astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)

def fit_apply_causal_pre_cond(
    ev_tr_resid: np.ndarray,
    pre_tr: np.ndarray,
    ev_target: np.ndarray,
    pre_target: np.ndarray,
    n_pop_pcs: int = 8,
    ridge: float = 200.0,
) -> np.ndarray:
    """Low-variance causal pre-evoked [0-35ms] residualization (ZERO stimulus leakage!).

    Models each unit-bin's evoked noise residual from:
      1) That SAME unit's own pre-evoked [0-18, 18-35] ms activity (2 features: self-autocorrelation/refractory!)
      2) The top `n_pop_pcs` population pre-evoked PCs (global arousal/locomotion state!)
    Total parameters per unit-bin = only (2 + n_pop_pcs) ~ 10 params on ~8,000+ training trials -> zero overfit!

    Args:
      ev_tr_resid: (N_tr, U, B) evoked training noise residuals (y - char_mean)
      pre_tr:      (N_tr, U, 2) z-scored pre-evoked training features
      ev_target:   (N_te, U, B) target evoked features to denoise
      pre_target:  (N_te, U, 2) z-scored target pre-evoked features
    """
    N_tr, U, B = ev_tr_resid.shape
    N_te = ev_target.shape[0]
    P_tr = pre_tr.reshape(N_tr, U * 2).astype(np.float64)
    P_te = pre_target.reshape(N_te, U * 2).astype(np.float64)
    # Center P
    p_mu = P_tr.mean(axis=0, keepdims=True)
    P_tr_c = P_tr - p_mu
    P_te_c = P_te - p_mu
    # Top K population arousal PCs from training pre-evoked cov
    cov_p = (P_tr_c.T @ P_tr_c) / max(N_tr, 1)
    evals, evecs = np.linalg.eigh(cov_p)
    V_pop = evecs[:, -n_pop_pcs:]  # (2U, K)
    Z_pop_tr = P_tr_c @ V_pop  # (N_tr, K)
    Z_pop_te = P_te_c @ V_pop  # (N_te, K)

    out = ev_target.astype(np.float64).copy()
    # Fit compact (2 + K) -> B regression per unit!
    K_tot = 2 + n_pop_pcs
    reg = ridge * np.eye(K_tot, dtype=np.float64)
    for u in range(U):
        Xu_tr = np.concatenate([pre_tr[:, u, :].astype(np.float64), Z_pop_tr], axis=1)  # (N_tr, 2+K)
        Xu_te = np.concatenate([pre_target[:, u, :].astype(np.float64), Z_pop_te], axis=1)
        Yu_tr = ev_tr_resid[:, u, :].astype(np.float64)  # (N_tr, B)
        Wu = np.linalg.solve(Xu_tr.T @ Xu_tr + reg, Xu_tr.T @ Yu_tr)  # (2+K, B)
        out[:, u, :] -= Xu_te @ Wu
    return out.astype(np.float32)

def preprocess_train_and_test_cross_day(
    ev_tr_list: List[np.ndarray],
    pre_tr_list: List[np.ndarray],
    ev_te_4d: np.ndarray,
    pre_te_4d: np.ndarray,
    n_pop_pcs: int = 8,
    ridge: float = 300.0,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Leak-free cross-day z-score (each session standardized independently) + causal [0-35ms] pre-cond fitted on training days."""
    U, B = ev_tr_list[0].shape[-2], ev_tr_list[0].shape[-1]
    ev_tr_z = [zscore_session(x)[0] for x in ev_tr_list]
    pre_tr_z = [zscore_session(x)[0] for x in pre_tr_list]
    ev_te_z = zscore_session(ev_te_4d)[0]
    pre_te_z = zscore_session(pre_te_4d)[0]

    res_pc = np.concatenate([(x - x.mean(axis=1, keepdims=True)).reshape(-1, U, B) for x in ev_tr_z], axis=0)
    pre_pc = np.concatenate([x.reshape(-1, U, 2) for x in pre_tr_z], axis=0)

    tr_out = [
        zscore_session(
            fit_apply_causal_pre_cond(res_pc, pre_pc, x.reshape(-1, U, B), p.reshape(-1, U, 2), n_pop_pcs=n_pop_pcs, ridge=ridge).reshape(x.shape)
        )[0]
        for x, p in zip(ev_tr_z, pre_tr_z)
    ]
    te_out = zscore_session(
        fit_apply_causal_pre_cond(res_pc, pre_pc, ev_te_z.reshape(-1, U, B), pre_te_z.reshape(-1, U, 2), n_pop_pcs=n_pop_pcs, ridge=ridge).reshape(ev_te_z.shape)
    )[0]
    return tr_out, te_out

def extract_fine_spike_tensors(d: dict, n_units: int, sr: int = 30000) -> Tuple[np.ndarray, np.ndarray]:
    """Extract per-trial (1) 24 x 10ms counts across [10..250ms] and (2) [inv_latency, burst_count] per unit."""
    trial_ptr = d["trial_ptr"]
    n_trials = len(trial_ptr) - 1
    events_per_trial = np.diff(trial_ptr)
    trial_idx = np.repeat(np.arange(n_trials, dtype=np.int64), events_per_trial)
    t_ms = d["spike_samples"].astype(np.float32) * (1000.0 / sr)
    u_idx = d["unit_index"].astype(np.int64)

    # 1) 24 bins of 10ms from 10ms to 250ms
    edges = np.linspace(10.0, 250.0, 25)
    b_idx = np.searchsorted(edges, t_ms, side="right") - 1
    valid = (b_idx >= 0) & (b_idx < 24)
    flat = (trial_idx[valid] * n_units + u_idx[valid]) * 24 + b_idx[valid]
    bins24 = np.bincount(flat, minlength=n_trials * n_units * 24).reshape(n_trials, n_units, 24).astype(np.float32)
    bins24 = np.sqrt(bins24 + 0.375)

    # 2) First-spike inverse-latency in [35, 250]ms & ISI <= 10ms burst count
    m = (t_ms >= 35.0) & (t_ms < 250.0)
    tr, ui, tm = trial_idx[m], u_idx[m], t_ms[m]
    key = tr * n_units + ui
    order = np.lexsort((tm, key))
    key_s, tm_s = key[order], tm[order]

    inv_lat = np.zeros(n_trials * n_units, dtype=np.float32)
    burst_cnt = np.zeros(n_trials * n_units, dtype=np.float32)
    if len(key_s) > 0:
        first_m = np.empty(len(key_s), dtype=bool)
        first_m[0] = True
        first_m[1:] = key_s[1:] != key_s[:-1]
        inv_lat[key_s[first_m]] = np.exp(-(tm_s[first_m] - 35.0) / 40.0)

        same = key_s[1:] == key_s[:-1]
        is_b = same & ((tm_s[1:] - tm_s[:-1]) <= 10.0)
        if is_b.any():
            burst_cnt = np.bincount(key_s[1:][is_b], minlength=n_trials * n_units).astype(np.float32)

    aux = np.stack([inv_lat.reshape(n_trials, n_units), np.sqrt(burst_cnt.reshape(n_trials, n_units) + 0.375)], axis=-1)
    return bins24, aux.astype(np.float32)

def fit_unit_spatial_whitener(Y_tr_list: List[np.ndarray], alpha: float = 0.45) -> np.ndarray:
    """Fit (U, U) symmetric noise whitener strictly on training repeat residuals across all time bins."""
    # Y_tr_list[s]: (N, R, U, B)
    res_l = []
    for Y in Y_tr_list:
        r = (Y - Y.mean(axis=1, keepdims=True))  # (N, R, U, B)
        # Transpose to (N, R, B, U) -> (-1, U)
        res_l.append(r.transpose(0, 1, 3, 2).reshape(-1, Y.shape[2]))
    R_all = np.concatenate(res_l, axis=0).astype(np.float64)
    S = (R_all.T @ R_all) / max(len(R_all), 1)
    S_reg = (1.0 - alpha) * S + alpha * np.diag(np.diag(S)) + 1e-4 * np.eye(S.shape[0])
    ev, vec = np.linalg.eigh(S_reg)
    ev = np.maximum(ev, 1e-4)
    W_u = (vec / np.sqrt(ev)[None, :]) @ vec.T
    return W_u.astype(np.float32)

def make_dual_channel_neural(Y: np.ndarray, W_u: np.ndarray) -> np.ndarray:
    """Build (N, R, 2, U, B) tensor: ch0 = causally-denoised z-scored, ch1 = unit-whitened."""
    # Y: (N, R, U, B)
    Yw = np.einsum("nrub,uk->nrkb", Y, W_u).astype(np.float32)
    return np.stack([Y.astype(np.float32), Yw], axis=2)

class TemporalAttnBlock(nn.Module):
    """Lightweight Pre-Norm Multi-Head Temporal Self-Attention + SwiGLU FFN over T=12 time bins."""

    def __init__(self, dim: int = 256, n_heads: int = 4, dropout: float = 0.20):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.ffn = SwiGLUBlock(dim, dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, dim)
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        return self.ffn(x)

class NeuroCLIPNet(nn.Module):
    """End-to-End Spatiotemporal Neural-to-Visual Contrastive Network (`256-dim` L2-normalized joint space)."""

    def __init__(
        self,
        n_units: int,
        n_bins: int,
        n_sessions: int,
        in_ch_vis: int = 13,
        emb_dim: int = 256,
        d_model: int = 256,
        unit_drop: float = 0.15,
        noise_std: float = 0.20,
    ):
        super().__init__()
        self.n_units = n_units
        self.n_bins = n_bins
        self.n_sessions = n_sessions
        self.in_ch_vis = in_ch_vis
        self.emb_dim = emb_dim
        self.unit_drop = unit_drop
        self.noise_std = noise_std

        # Per-session FiLM on neural inputs (strongly pulled toward identity, dropped 35% of steps!)
        self.sess_scale = nn.Parameter(torch.ones(n_sessions, 2, n_units, 1))
        self.sess_shift = nn.Parameter(torch.zeros(n_sessions, 2, n_units, 1))

        # --- Neural Tower ---
        # Factorized per-unit multi-scale 1D temporal stem (preserves single-unit onset/sustained dynamics!)
        self.dw_t3 = nn.Conv1d(2 * n_units, 2 * n_units, kernel_size=3, padding=1, groups=2 * n_units, bias=False)
        self.dw_t5 = nn.Conv1d(2 * n_units, 2 * n_units, kernel_size=5, padding=2, groups=2 * n_units, bias=False)
        self.t_proj = nn.Sequential(
            nn.Conv1d(4 * n_units, d_model, kernel_size=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.pos_t = nn.Parameter(torch.randn(1, n_bins, d_model) * 0.02)
        self.t_blocks = nn.Sequential(
            TemporalAttnBlock(d_model, n_heads=4, dropout=0.20),
            TemporalAttnBlock(d_model, n_heads=4, dropout=0.20),
        )
        # 4 learned temporal queries pooling over T=12 bins
        self.t_q = nn.Conv1d(d_model, 4, kernel_size=1)

        # Direct cross-neuron gated summary branch (from time-averaged + early/mid/late 3-band summary + aux!)
        self.aux_mlp = nn.Sequential(
            nn.Linear(2 * n_units, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.n_head = nn.Sequential(
            nn.Linear(4 * d_model + 128, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.20),
            SwiGLUBlock(384, 384, dropout=0.20),
            nn.LayerNorm(384),
            nn.Linear(384, emb_dim),
        )

        # --- Visual Tower (Multi-Scale GaborDoG + SE-ResNet + Retinotopic Spatial Pyramid 4x4 + 2x2 + 1x1!) ---
        self.v_core = nn.Sequential(
            nn.Conv2d(in_ch_vis, 32, 5, stride=2, padding=2, bias=False),  # 32x32
            nn.BatchNorm2d(32),
            nn.ELU(inplace=True),
            SEResBlock2D(32, dilation=1),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),         # 16x16
            nn.BatchNorm2d(64),
            nn.ELU(inplace=True),
            SEResBlock2D(64, dilation=1),
            nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False),         # 8x8
            nn.BatchNorm2d(96),
            nn.ELU(inplace=True),
            SEResBlock2D(96, dilation=1),
            SEResBlock2D(96, dilation=2),
        )
        # Retinotopic spatial pyramid: 4x4 (16) + 2x2 (4) + 1x1 (1) = 21 cells * 96 = 2016
        self.v_head = nn.Sequential(
            nn.Linear(96 * 21, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.15),
            SwiGLUBlock(384, 384, dropout=0.15),
            nn.LayerNorm(384),
            nn.Linear(384, emb_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def encode_neural(
        self,
        x_2ub: torch.Tensor,
        aux_u2: torch.Tensor,
        sess_idx: Optional[int] = None,
        apply_aug: bool = True,
    ) -> torch.Tensor:
        # x_2ub: (B, 2, U, T), aux_u2: (B, U, 2)
        B = x_2ub.shape[0]
        if sess_idx is not None:
            x_2ub = x_2ub * self.sess_scale[sess_idx][None] + self.sess_shift[sess_idx][None]
            aux_u2 = aux_u2 * self.sess_scale[sess_idx, 0][None] + self.sess_shift[sess_idx, 0][None]
        if self.training and apply_aug:
            if self.unit_drop > 0.0:
                keep = (torch.rand(B, 1, self.n_units, 1, device=x_2ub.device) >= self.unit_drop).float() / (1.0 - self.unit_drop)
                x_2ub = x_2ub * keep
                aux_u2 = aux_u2 * keep[:, 0]
            if self.noise_std > 0.0:
                x_2ub = x_2ub + self.noise_std * torch.randn_like(x_2ub)
            # Random 1-bin temporal masking
            if torch.rand(1).item() < 0.35:
                t_drop = torch.randint(0, self.n_bins, (B,), device=x_2ub.device)
                t_mask = torch.ones((B, 1, 1, self.n_bins), device=x_2ub.device)
                t_mask[torch.arange(B, device=x_2ub.device), :, :, t_drop] = 0.0
                x_2ub = x_2ub * t_mask

        xf = x_2ub.reshape(B, 2 * self.n_units, self.n_bins)
        h_t = torch.cat([self.dw_t3(xf), self.dw_t5(xf)], dim=1)  # (B, 4U, T)
        h = self.t_proj(h_t).transpose(1, 2) + self.pos_t          # (B, T, D)
        h = self.t_blocks(h).transpose(1, 2)                       # (B, D, T)
        w = torch.softmax(self.t_q(h), dim=-1)                     # (B, 4, T)
        pooled = torch.einsum("bdt,bqt->bqd", h, w).flatten(1)     # (B, 4D)
        ha = self.aux_mlp(aux_u2.flatten(1))
        z = self.n_head(torch.cat([pooled, ha], dim=1))
        return F.normalize(z, dim=-1)

    def encode_visual(self, x_dog: torch.Tensor) -> torch.Tensor:
        f = self.v_core(x_dog)  # (B, 96, 8, 8)
        p4 = F.adaptive_avg_pool2d(f, (4, 4)).flatten(1)
        p2 = F.adaptive_avg_pool2d(f, (2, 2)).flatten(1)
        p1 = F.adaptive_avg_pool2d(f, (1, 1)).flatten(1)
        return F.normalize(self.v_head(torch.cat([p4, p2, p1], dim=1)), dim=-1)

    def reg_loss(self) -> torch.Tensor:
        return 2.0 * ((self.sess_scale - 1.0).square().mean() + self.sess_shift.square().mean())

def train_neuroclip(
    raw_1ch: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    X_tr_list: List[np.ndarray],   # list of S x (N, R, 2, U, B)
    Aux_tr_list: List[np.ndarray], # list of S x (N, R, U, 2)
    sess_shifts: np.ndarray,       # (S, 2)
    O_dir: np.ndarray,
    ocf_beta: float = 0.30,
    tau_ocf: float = 7.5,
    n2n_weight: float = 0.15,
    sess_drop_prob: float = 0.35,
    epochs: int = 100,  # EPOCHS
    batch_size: int = 256,
    lr: float = 2.0e-3,
    seed: int = 42,
    nrep=None,   # trials available per row (rows with fewer trials are padded by repetition)
    device: str = "cuda:0",
) -> NeuroCLIPNet:
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    S = len(X_tr_list)
    N, R, _, U, B_bins = X_tr_list[0].shape

    model = NeuroCLIPNet(n_units=U, n_bins=B_bins, n_sessions=S, in_ch_vis=fe_dog.out_ch, emb_dim=256, d_model=256).to(device)
    raw_t = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
    X_t = torch.stack([torch.as_tensor(x, dtype=torch.float32, device=device) for x in X_tr_list], dim=0)
    A_t = torch.stack([torch.as_tensor(a, dtype=torch.float32, device=device) for a in Aux_tr_list], dim=0)
    O_t = torch.as_tensor(O_dir, dtype=torch.float32, device=device)
    sh_t = torch.as_tensor(sess_shifts[:, :2], dtype=torch.float32, device=device)

    steps_per_ep = max(1, (N + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15, anneal_strategy="cos")
    _sc = torch.amp.GradScaler("cuda"); ema_p = None
    ema_start = int(epochs * 0.55)
    rng = np.random.default_rng(seed + 1777)

    nr_t = torch.as_tensor(np.full(N, R) if nrep is None else nrep, device=device).float()
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        for st in range(0, N, batch_size):
            idx = perm[st : st + batch_size]
            bs = len(idx)
            if bs < 16:
                continue
            rb = raw_t[idx]
            O_b = O_t[idx][:, idx]
            eye_b = torch.eye(bs, dtype=torch.float32, device=device)
            tgt_n2v = (1.0 - ocf_beta) * eye_b + ocf_beta * torch.softmax(O_b / float(tau_ocf), dim=1)
            tgt_v2n = (1.0 - ocf_beta) * eye_b + ocf_beta * torch.softmax(O_b.T / float(tau_ocf), dim=1)

            opt.zero_grad(set_to_none=True)
            loss_tot = 0.0
            scale = model.logit_scale.exp().clamp(max=50.0)
            for s in range(S):
                jy = torch.randint(-1, 2, (bs,), device=device).float()
                jx = torch.randint(-1, 2, (bs,), device=device).float()
                xb_v = fe_dog(warp_raw_bicubic(rb, sh_t[s, 0] + jy, sh_t[s, 1] + jx))

                nr = nr_t[idx]; r1 = (torch.rand(bs, device=device) * nr).long().clamp(max=R - 1)
                r2 = (r1 + 1 + (torch.rand(bs, device=device) * (nr - 1)).long()) % nr.long()
                xn1 = X_t[s, idx, r1]
                an1 = A_t[s, idx, r1]
                # 25% of steps average 2 repeats so tower is also calibrated for multi-repeat T2!
                if rng.random() < 0.25:
                    xn1 = 0.5 * (xn1 + X_t[s, idx, r2])
                    an1 = 0.5 * (an1 + A_t[s, idx, r2])
                s_use = None if (rng.random() < sess_drop_prob) else s

                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    zv = model.encode_visual(xb_v)
                    zn1 = model.encode_neural(xn1, an1, sess_idx=s_use)
                logits = scale * (zn1.float() @ zv.float().T)
                l_n2v = -(tgt_n2v * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
                l_v2n = -(tgt_v2n * F.log_softmax(logits.T, dim=1)).sum(dim=1).mean()
                l_s = 0.5 * (l_n2v + l_v2n)

                if n2n_weight > 0.0 and R >= 2:
                    xn2 = X_t[s, idx, r2]
                    an2 = A_t[s, idx, r2]
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        zn2 = model.encode_neural(xn2, an2, sess_idx=s_use)
                    l_nn = scale * (zn1.float() @ zn2.float().T)
                    l_cons = 0.5 * (
                        -(tgt_n2v * F.log_softmax(l_nn, dim=1)).sum(dim=1).mean()
                        - (tgt_v2n * F.log_softmax(l_nn.T, dim=1)).sum(dim=1).mean()
                    )
                    l_s = l_s + n2n_weight * l_cons
                loss_tot = loss_tot + l_s / float(S)

            loss = loss_tot + model.reg_loss()
            _sc.scale(loss).backward(); _sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            _sc.step(opt); _sc.update()
            sched.step()
            if ep >= ema_start:
                with torch.no_grad():
                    if ema_p is None:
                        ema_p = [p.detach().clone() for p in model.parameters()]
                    else:
                        for e_p, p in zip(ema_p, model.parameters()):
                            e_p.mul_(0.992).add_(p.detach(), alpha=0.008)

    if ema_p is not None:
        with torch.no_grad():
            for p, e_p in zip(model.parameters(), ema_p):
                p.copy_(e_p)
            # Clean BN refresh (apply_aug=False so BN tracks clean uncorrupted feature stats across repeats & sess modes)
            model.train()
            for mod in model.modules():
                if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    mod.reset_running_stats()
                    mod.momentum = None
            for s in range(S):
                for st in range(0, N, 256):
                    rb = raw_t[st : st + 256]
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        _ = model.encode_visual(fe_dog(warp_raw_bicubic(rb, sh_t[s, 0], sh_t[s, 1])))
                        for r_i in range(min(R, 4)):
                            _ = model.encode_neural(X_t[s, st : st + 256, r_i], A_t[s, st : st + 256, r_i], sess_idx=s, apply_aug=False)
                        _ = model.encode_neural(X_t[s, st : st + 256, 0], A_t[s, st : st + 256, 0], sess_idx=None, apply_aug=False)
    model.eval()
    del raw_t, X_t, A_t, O_t
    return model