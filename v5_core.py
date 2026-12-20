"""Self-contained shared helpers for our v5 Task 2 & Task 3 pipeline & experiments.
Independent of external edits to colab_kaggle_submission.py!
"""
from functools import lru_cache
import numpy as np
from scipy.fft import fft, next_fast_len, rfft
from scipy.ndimage import gaussian_filter1d
import torch
import torch.nn as nn
import torch.nn.functional as F

DIRECTIONS = tuple(np.arange(4) * np.pi / 4)


def zrow(S: np.ndarray) -> np.ndarray:
    return (S - S.mean(axis=1, keepdims=True)) / np.maximum(S.std(axis=1, keepdims=True), 1e-6)


def sinkhorn_log(sim: np.ndarray, beta: float = 3.0, n_iter: int = 80, device=None) -> np.ndarray:
    dev = device if device is not None else torch.device("cpu")
    with torch.no_grad():
        x = torch.as_tensor(sim, dtype=torch.float32, device=dev) * float(beta)
        n_rows, n_cols = x.shape
        log_col_offset = float(np.log(n_rows / n_cols))
        log_p = x - x.max()
        for _ in range(n_iter):
            log_p = log_p - torch.logsumexp(log_p, dim=1, keepdim=True)
            log_p = log_p - (torch.logsumexp(log_p, dim=0, keepdim=True) - log_col_offset)
        log_p = log_p - torch.logsumexp(log_p, dim=1, keepdim=True)
        return torch.exp(log_p).cpu().numpy().astype(np.float32)


def build_psth(counts_5ms: np.ndarray):
    N, R, U, _ = counts_5ms.shape
    c250 = np.log1p(counts_5ms.sum(axis=-1))
    c50 = np.log1p(counts_5ms.reshape(N, R, U, 5, 10).sum(axis=-1))
    c10 = counts_5ms.reshape(N, R, U, 25, 2).sum(axis=-1)
    psth_15 = np.log1p(gaussian_filter1d(c10, sigma=1.5, axis=-1))
    psth_30 = np.log1p(gaussian_filter1d(c10, sigma=3.0, axis=-1))[:, :, :, 2::3]
    flat = np.concatenate([c250.reshape(N, R, -1), c50.reshape(N, R, -1), psth_30.reshape(N, R, -1)], axis=-1).astype(np.float32)
    return flat, psth_15.astype(np.float32)


def build_psth_from_avg(counts_avg_3d: np.ndarray):
    fl, sq = build_psth(counts_avg_3d[:, None, :, :])
    return fl[:, 0], sq[:, 0]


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
    height, width = image.shape[-2:]
    radius = int(4 * sigma + 0.5)
    shape = (next_fast_len(height + 2 * radius, real=True), next_fast_len(width + 2 * radius, real=True))
    freq = torch.fft.rfft2(image, s=shape)
    dev_str = str(image.device)
    comps = []
    for dy, dx in ((0, 2), (2, 0), (1, 1)):
        k = _kernel_spectrum_tensor(*shape, sigma, dy, dx, dev_str)
        filt = torch.fft.irfft2(freq * k, s=shape)
        comps.append(filt[..., radius:radius + height, radius:radius + width])
    gxx, gyy, gxy = comps
    return torch.stack([
        float(np.cos(th) ** 2) * gxx + float(np.sin(th) ** 2) * gyy + float(2 * np.sin(th) * np.cos(th)) * gxy
        for th in DIRECTIONS
    ], dim=1)


@torch.no_grad()
def compute_visual_targets(bin_np: np.ndarray, device: torch.device, batch_size: int = 512):
    descs, quads, p4s, lays, dnorms = [], [], [], [], []
    coords = torch.linspace(-1.0, 1.0, 64, device=device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    eps = 1e-5
    for s in range(0, len(bin_np), batch_size):
        x = torch.as_tensor(bin_np[s:s + batch_size], dtype=torch.float32, device=device)
        N = x.shape[0]
        d1, d2, d4 = directional_fields(x, 1), directional_fields(x, 2), directional_fields(x, 4)
        p0 = F.avg_pool2d(x[:, None], 4, 4).reshape(N, -1)
        f1, f2, f4 = F.avg_pool2d(d1, 4, 4).reshape(N, -1), F.avg_pool2d(d2, 4, 4).reshape(N, -1), F.avg_pool2d(d4, 4, 4).reshape(N, -1)
        descs.append(torch.cat([p0, f1, f2, f4], dim=1).cpu())
        dnorms.append(F.normalize(torch.cat([f1, f2, f4], dim=1), dim=1).cpu())
        q_ink = F.avg_pool2d(x[:, None], 32, 32)
        quads.append(torch.cat([q_ink, F.avg_pool2d(d1.square(), 32, 32), F.avg_pool2d(d2.square(), 32, 32), F.avg_pool2d(d4.square(), 32, 32)], dim=1).reshape(N, -1).cpu())
        p4s.append(torch.cat([F.avg_pool2d(x[:, None], 16, 16), F.avg_pool2d(d2, 16, 16), F.avg_pool2d(d2.square(), 16, 16)], dim=1).cpu())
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
        lays.append(torch.stack([mass, (lm-rm)/(lm+rm+eps), (tm-bm)/(tm+bm+eps), (cm-mass)/(mass+eps), cy, cx, sy, sx, (eh-ev)/(eh+ev+eps), (ed1-ed3)/(ed1+ed3+eps)], dim=1).cpu())
    return torch.cat(descs), torch.cat(quads), torch.cat(p4s), torch.cat(lays), torch.cat(dnorms)


def compute_o_fast_gpu(dir_norm: torch.Tensor, device: torch.device) -> np.ndarray:
    with torch.no_grad():
        d = dir_norm.to(device)
        return (d @ d.T).clamp_min(0.0).cpu().numpy().astype(np.float32)


class FastDilatedConv1d(nn.Module):
    def __init__(self, c_in: int, c_out: int, dilation: int = 1):
        super().__init__()
        self.dilation = dilation
        self.proj = nn.Linear(c_in * 3, c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d, T = self.dilation, x.shape[-1]
        xp = F.pad(x, (d, d))
        taps = torch.cat([xp[:, :, :T], xp[:, :, d:d+T], xp[:, :, 2*d:2*d+T]], dim=1)
        return self.proj(taps.transpose(1, 2)).transpose(1, 2)


class MultiTaskBrainCLIP(nn.Module):
    def __init__(self, n_units: int, flat_dim: int, img_dim: int, arch: str = "dilated",
                 n_sessions: int = 4, emb_dim: int = 256, use_session_adapter: bool = True):
        super().__init__()
        self.arch, self.n_units, self.use_session_adapter = arch, n_units, use_session_adapter
        if use_session_adapter:
            self.s_scale_f = nn.Parameter(torch.ones(n_sessions, flat_dim))
            self.s_bias_f = nn.Parameter(torch.zeros(n_sessions, flat_dim))
            self.s_scale_q = nn.Parameter(torch.ones(n_sessions, n_units, 1))
            self.s_bias_q = nn.Parameter(torch.zeros(n_sessions, n_units, 1))
            self.s_emb = nn.Embedding(n_sessions, 32)
            mlp_in = flat_dim + 32
        else:
            mlp_in = flat_dim
        if arch == "dilated":
            self.c1 = FastDilatedConv1d(n_units, 192, dilation=1)
            self.c2 = FastDilatedConv1d(192, 192, dilation=2)
            self.c3 = FastDilatedConv1d(192, 192, dilation=4)
            self.gn1, self.gn2, self.gn3 = nn.GroupNorm(8, 192), nn.GroupNorm(8, 192), nn.GroupNorm(8, 192)
            self.attn = nn.Linear(192, 1)
            t_out = 384
        else:
            self.tconv = nn.Sequential(
                nn.Dropout(0.20), nn.Conv1d(n_units, 160, 5, padding=2), nn.GroupNorm(8, 160), nn.GELU(),
                nn.Conv1d(160, 160, 3, padding=1), nn.GroupNorm(8, 160), nn.GELU(),
            )
            t_out = 320
        self.mlp = nn.Sequential(
            nn.Dropout(0.30), nn.Linear(mlp_in, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(0.40), nn.Linear(512, 384), nn.LayerNorm(384), nn.GELU(),
        )
        trunk_dim = 384 + t_out
        self.clip_head = nn.Sequential(nn.Dropout(0.30), nn.Linear(trunk_dim, emb_dim))
        self.quad_head = nn.Sequential(nn.Dropout(0.25), nn.Linear(trunk_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 52))
        self.patch4_head = nn.Sequential(nn.Dropout(0.25), nn.Linear(trunk_dim, 384), nn.LayerNorm(384), nn.GELU(), nn.Linear(384, 144))
        self.layout_head = nn.Sequential(nn.Dropout(0.20), nn.Linear(trunk_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 10))
        self.img_enc = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(img_dim, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(0.25), nn.Linear(512, emb_dim),
        )
        self.log_temp = nn.Parameter(torch.tensor(np.log(14.0), dtype=torch.float32))

    def encode_trunk(self, xf, xs, sid=None):
        if self.use_session_adapter:
            xf_a = xf * self.s_scale_f[sid] + self.s_bias_f[sid]
            xs_a = xs * self.s_scale_q[sid] + self.s_bias_q[sid]
            hf = self.mlp(torch.cat([xf_a, self.s_emb(sid)], dim=-1))
        else:
            xs_a = xs
            hf = self.mlp(xf)
        if self.arch == "dilated":
            h = F.gelu(self.gn1(self.c1(F.dropout(xs_a, 0.20, self.training))))
            h = h + F.gelu(self.gn2(self.c2(F.dropout(h, 0.25, self.training))))
            h = h + F.gelu(self.gn3(self.c3(F.dropout(h, 0.25, self.training))))
            w = F.softmax(self.attn(h.transpose(1, 2)), dim=1)
            ht = torch.cat([(h * w.transpose(1, 2)).sum(dim=-1), h.mean(dim=-1)], dim=-1)
        else:
            h = self.tconv(xs_a)
            ht = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return torch.cat([hf, ht], dim=-1)

    def encode_brain_all(self, xf, xs, sid=None):
        tr = self.encode_trunk(xf, xs, sid)
        return F.normalize(self.clip_head(tr), dim=-1), self.quad_head(tr), self.patch4_head(tr), self.layout_head(tr)

    def encode_brain(self, xf, xs, sid=None):
        return F.normalize(self.clip_head(self.encode_trunk(xf, xs, sid)), dim=-1)

    def encode_img(self, x_img):
        return F.normalize(self.img_enc(x_img), dim=-1)


def apply_cross_day_drift_aug(xf: torch.Tensor, xs: torch.Tensor, n_units: int, drop_p: float = 0.08):
    B, dev = xf.shape[0], xf.device
    keep = (torch.rand(B, n_units, device=dev) >= drop_p).float() / (1.0 - drop_p)
    gain = torch.empty(B, n_units, device=dev).uniform_(0.85, 1.15)
    bias = torch.randn(B, n_units, device=dev) * 0.15
    gain_f = torch.cat([gain, gain.repeat_interleave(5, 1), gain.repeat_interleave(8, 1)], dim=1)
    bias_f = torch.cat([bias, bias.repeat_interleave(5, 1), bias.repeat_interleave(8, 1)], dim=1)
    keep_f = torch.cat([keep, keep.repeat_interleave(5, 1), keep.repeat_interleave(8, 1)], dim=1)
    return (xf * gain_f + bias_f) * keep_f, (xs * gain[:, :, None] + bias[:, :, None]) * keep[:, :, None]


def train_clip_model(
    n_units: int, tr_fl_avg, tr_sq_avg, tr_fl_s, tr_sq_s,
    img_desc_tr, quad_tr, p4_tr, lay_tr,
    arch: str, seed: int, epochs: int, device: torch.device,
    use_session_adapter: bool = True, cross_day_aug: bool = False,
    weight_decay: float = 0.10, noise_avg: float = 0.25, noise_single: float = 0.35,
):
    torch.manual_seed(seed); np.random.seed(seed)
    flat_dim = tr_fl_avg[0].shape[-1]
    n_sess = len(tr_fl_avg)
    n_samples = len(img_desc_tr)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    m = MultiTaskBrainCLIP(n_units, flat_dim, img_desc_tr.shape[1], arch=arch,
                           n_sessions=n_sess, emb_dim=256, use_session_adapter=use_session_adapter).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    for ep in range(1, epochs + 1):
        m.train()
        for sid_int in np.random.default_rng(seed + ep).permutation(n_sess):
            sid_int = int(sid_int)
            perm = torch.randperm(n_samples, device=device)
            use_avg = (ep % 2 == 0) if not cross_day_aug else (ep % 3 != 1)
            r_choice = torch.randint(0, tr_fl_s[sid_int].shape[1], (n_samples,), device=device)
            for s in range(0, n_samples, 256):
                c = perm[s:s + 256]
                if len(c) < 2: continue
                if use_avg:
                    xf = tr_fl_avg[sid_int][c] + noise_avg * torch.randn(len(c), flat_dim, device=device)
                    xs = tr_sq_avg[sid_int][c] + noise_avg * torch.randn(len(c), n_units, 25, device=device)
                else:
                    xf = tr_fl_s[sid_int][c, r_choice[c]] + noise_single * torch.randn(len(c), flat_dim, device=device)
                    xs = tr_sq_s[sid_int][c, r_choice[c]] + noise_single * torch.randn(len(c), n_units, 25, device=device)
                if cross_day_aug:
                    xf, xs = apply_cross_day_drift_aug(xf, xs, n_units, drop_p=0.08)
                sid_t = torch.full((len(c),), sid_int, dtype=torch.long, device=device) if use_session_adapter else None
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    u, qp, pp, lp = m.encode_brain_all(xf, xs, sid_t)
                    v = m.encode_img(img_desc_tr[c])
                lg = m.log_temp.exp().clamp(max=50.0) * (u.float() @ v.float().T)
                lb = torch.arange(len(c), device=device)
                loss = 0.5 * (F.cross_entropy(lg, lb) + F.cross_entropy(lg.T, lb))
                loss += 0.25 * F.mse_loss(qp.float(), quad_tr[c]) + 0.25 * F.mse_loss(pp.float(), p4_tr[c]) + 0.20 * F.mse_loss(lp.float(), lay_tr[c])
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sch.step()
    m.eval()
    return m
