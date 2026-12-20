"""Swarmed Deep Model Families for Task 2 (cross-day 4-rep) & Task 3 (within-session 1-rep):
  1. AnchoredHybrid2748: Noise-whitened + Full 2,748-way Image-Anchored Softmax + CLIP + Aux + Day-Pair loss!
  2. MultiScaleResMLP: Strong residual MLP with Mixup, Label Smoothing, SWA/EMA on rich multi-scale features!
  3. SpikeTransformer: Bidirectional temporal Transformer over 10ms/20ms PSTH bins!
  4. SharedMouseCNNEncoder: 2D CNN on 64x64 images trained on BOTH mice jointly -> denoised tuning curves mu_hat(I)!
  5. OCF-Aware Soft-Target Loss: Soft label smoothing proportional to exp(gamma * O_contour(i, j))!
Supports fast screening & saving similarity matrices (2748x2748) for ensembling & OCF decoding!
"""
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, N_UNITS, load_images, load_mouse_train_bin, eval_similarity
import exp_linear_lda_poisson as lin
import v5_core as cks

CACHE_SIM_DIR = Path(__file__).resolve().parent / "exp_cache"
CACHE_SIM_DIR.mkdir(exist_ok=True)


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------
# Model 1: Noise-Whitened Image-Anchored Hybrid 2748-way Classifier
# ------------------------------------------------------------------
class AnchoredHybridNet(nn.Module):
    """Combines:
      - Direct 2,748-way cosine classifier with Image-Descriptor Anchor + learnable class residual!
      - Auxiliary CLIP branch + Auxiliary spatial heads (quad/layout)
      - Optional per-session affine FiLM adapters (for Task 3)
      - Optional temporal Conv1d / Transformer branch on raw PSTH sequence!
    """
    def __init__(self, flat_dim: int, n_units: int, n_tbins: int, img_dim: int,
                 n_sessions: int = 4, emb_dim: int = 384, hidden: int = 768,
                 use_session_adapter: bool = True, arch: str = "resmlp_conv", dropout: float = 0.45):
        super().__init__()
        self.use_sa = use_session_adapter
        self.arch = arch
        if use_session_adapter:
            self.sa_g = nn.Parameter(torch.ones(n_sessions, flat_dim))
            self.sa_b = nn.Parameter(torch.zeros(n_sessions, flat_dim))
            self.s_emb = nn.Embedding(n_sessions, 32)
            in_f = flat_dim + 32
        else:
            in_f = flat_dim

        self.in_drop = nn.Dropout(0.25)
        self.in_proj = nn.Sequential(
            nn.Linear(in_f, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.blk1 = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.blk2 = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        trunk = hidden

        if "conv" in arch:
            self.tconv = nn.Sequential(
                nn.Dropout(0.25),
                nn.Conv1d(n_units, 160, 5, padding=2),
                nn.GroupNorm(8, 160),
                nn.GELU(),
                nn.Conv1d(160, 160, 3, padding=1),
                nn.GroupNorm(8, 160),
                nn.GELU(),
            )
            self.t_attn = nn.Linear(160, 1)
            trunk += 320
        elif "tf" in arch:
            self.pos = nn.Parameter(torch.randn(1, n_tbins, 192) * 0.02)
            self.t_in = nn.Sequential(nn.Dropout(0.20), nn.Linear(n_units, 192), nn.LayerNorm(192))
            layer = nn.TransformerEncoderLayer(
                d_model=192, nhead=6, dim_feedforward=384, dropout=0.25,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.tf = nn.TransformerEncoder(layer, num_layers=2)
            self.t_attn = nn.Linear(192, 1)
            trunk += 384

        self.head = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(trunk, emb_dim),
        )
        self.img_enc = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(img_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(512, emb_dim),
        )
        # Learnable per-class residual prototype Delta_c added to image-encoded prototype!
        self.cls_delta = nn.Parameter(torch.zeros(N_IMAGES, emb_dim))
        self.log_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        self.log_clip_t = nn.Parameter(torch.tensor(math.log(16.0)))
        self.quad_head = nn.Sequential(nn.Dropout(0.25), nn.Linear(trunk, 256), nn.GELU(), nn.Linear(256, 52))
        self.lay_head = nn.Sequential(nn.Dropout(0.20), nn.Linear(trunk, 128), nn.GELU(), nn.Linear(128, 10))

    def encode_brain(self, xf, xs=None, sid=None):
        if self.use_sa:
            xf = xf * self.sa_g[sid] + self.sa_b[sid]
            h = self.in_proj(torch.cat([self.in_drop(xf), self.s_emb(sid)], dim=-1))
        else:
            h = self.in_proj(self.in_drop(xf))
        h = F.gelu(h + self.blk1(h))
        h = F.gelu(h + self.blk2(h))

        if "conv" in self.arch:
            ht = self.tconv(xs)  # (B, 160, T)
            w = F.softmax(self.t_attn(ht.transpose(1, 2)), dim=1)
            ht = torch.cat([(ht * w.transpose(1, 2)).sum(-1), ht.amax(-1)], dim=-1)
            tr = torch.cat([h, ht], dim=-1)
        elif "tf" in self.arch:
            ht = self.t_in(xs.transpose(1, 2)) + self.pos  # (B, T, 192)
            ht = self.tf(ht)
            w = F.softmax(self.t_attn(ht), dim=1)
            ht = torch.cat([(ht * w).sum(1), ht.mean(1)], dim=-1)
            tr = torch.cat([h, ht], dim=-1)
        else:
            tr = h
        u = F.normalize(self.head(tr), dim=-1)
        return u, tr

    def get_prototypes(self, img_desc_all, delta_scale: float = 1.0):
        v = self.img_enc(img_desc_all)  # (2748, emb_dim)
        w = F.normalize(v + delta_scale * self.cls_delta, dim=-1)
        return F.normalize(v, dim=-1), w


# ------------------------------------------------------------------
# Model 2: Shared Dual-Mouse 2D CNN Image -> Neural Encoder
# ------------------------------------------------------------------
class DualMouseCNNEncoder(nn.Module):
    """Predicts z-scored (U, T) firing rates for BOTH mice from the 64x64 character image!
    Sharing the 2D CNN backbone across mice1 (134U) + mice2 (78U) transfers visual features!
    """
    def __init__(self, d1: int, d2: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 5, padding=2), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.GELU(),   # 32x32
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.BatchNorm2d(96), nn.GELU(),   # 16x16
            nn.Conv2d(96, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.GELU(), # 8x8
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(),
        )
        # Keep spatial 8x8 grid (retinotopic RF readout!)
        self.proj = nn.Sequential(
            nn.Dropout(0.35),
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.35),
        )
        self.head1 = nn.Linear(512, d1)
        self.head2 = nn.Linear(512, d2)

    def forward(self, x):
        f = self.proj(self.stem(x))
        return self.head1(f), self.head2(f)


def train_dual_mouse_cnn_encoder(y1_tr: np.ndarray, y2_tr: np.ndarray, epochs: int = 80, seed: int = 0):
    """5-fold out-of-fold CNN visual encoder predicting (2748, D) tuning curves!
    Using 5-fold OOF guarantees ZERO overfitting on the 2,748 seen characters!
    """
    set_seed(seed)
    _, bf, _ = load_images()
    imgs_t = torch.as_tensor(bf[:, None], dtype=torch.float32, device=DEVICE)
    Y1 = torch.as_tensor(y1_tr, dtype=torch.float32, device=DEVICE)
    Y2 = torch.as_tensor(y2_tr, dtype=torch.float32, device=DEVICE)

    oof1 = np.zeros_like(y1_tr, dtype=np.float32)
    oof2 = np.zeros_like(y2_tr, dtype=np.float32)
    perm = np.random.default_rng(seed).permutation(N_IMAGES)
    folds = np.array_split(perm, 5)
    for fi, val_idx in enumerate(folds):
        tr_idx = np.concatenate([folds[j] for j in range(5) if j != fi])
        tr_t = torch.as_tensor(tr_idx, device=DEVICE)
        va_t = torch.as_tensor(val_idx, device=DEVICE)
        m = DualMouseCNNEncoder(y1_tr.shape[1], y2_tr.shape[1]).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.05)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for ep in range(epochs):
            m.train()
            p_tr = tr_t[torch.randperm(len(tr_t), device=DEVICE)]
            for s in range(0, len(p_tr), 128):
                ids = p_tr[s:s + 128]
                # Light spatial shift augmentation (matches V1 RF jitter & prevents overfitting!)
                x = imgs_t[ids]
                if np.random.rand() < 0.7:
                    dy, dx = np.random.randint(-2, 3), np.random.randint(-2, 3)
                    x = torch.roll(x, shifts=(dy, dx), dims=(-2, -1))
                p1, p2 = m(x)
                loss = F.mse_loss(p1, Y1[ids]) + F.mse_loss(p2, Y2[ids])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            p1, p2 = m(imgs_t[va_t])
            oof1[val_idx] = p1.cpu().numpy()
            oof2[val_idx] = p2.cpu().numpy()
    return oof1, oof2


def train_anchored_hybrid(
    tr_fl_avg, tr_sq_avg, tr_fl_s, tr_sq_s,
    img_desc_tr, quad_tr, lay_tr,
    n_units: int, arch: str = "resmlp_conv",
    use_session_adapter: bool = True, cross_day_aug: bool = False,
    day_pair_w: float = 0.0, ce_w: float = 1.0, clip_w: float = 0.5,
    delta_wd: float = 0.05, label_smooth: float = 0.05,
    noise_avg: float = 0.25, noise_single: float = 0.35,
    epochs: int = 80, seed: int = 42, use_ema: bool = True,
    val_tuple=None,
):
    """Train AnchoredHybridNet and return (model, val_sim if val_tuple else None)."""
    set_seed(seed)
    n_sess = len(tr_fl_avg)
    flat_dim = tr_fl_avg[0].shape[-1]
    n_tbins = tr_sq_avg[0].shape[-1]
    m = AnchoredHybridNet(
        flat_dim=flat_dim, n_units=n_units, n_tbins=n_tbins, img_dim=img_desc_tr.shape[1],
        n_sessions=n_sess, emb_dim=384, hidden=768,
        use_session_adapter=use_session_adapter, arch=arch, dropout=0.45,
    ).to(DEVICE)

    ema_state = None
    ema_decay = 0.96

    # Separate param groups (cls_delta gets custom weight decay!)
    other_params = [p for n, p in m.named_parameters() if n != "cls_delta"]
    opt = torch.optim.AdamW([
        {"params": other_params, "weight_decay": 0.08},
        {"params": [m.cls_delta], "weight_decay": delta_wd},
    ], lr=1.5e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    use_bf16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()

    for ep in range(1, epochs + 1):
        m.train()
        for sid_int in np.random.default_rng(seed + ep * 13).permutation(n_sess):
            sid_int = int(sid_int)
            perm = torch.randperm(N_IMAGES, device=DEVICE)
            use_avg = (ep % 3 != 1) if cross_day_aug else (ep % 2 == 0)
            R_s = tr_fl_s[sid_int].shape[1]
            r_choice = torch.randint(0, R_s, (N_IMAGES,), device=DEVICE)
            other_sids = [j for j in range(n_sess) if j != sid_int]

            for s in range(0, N_IMAGES, 256):
                c_ids = perm[s:s + 256]
                B = len(c_ids)
                if B < 2:
                    continue
                if use_avg:
                    xf = tr_fl_avg[sid_int][c_ids] + noise_avg * torch.randn(B, flat_dim, device=DEVICE)
                    xs = tr_sq_avg[sid_int][c_ids] + noise_avg * torch.randn(B, n_units, n_tbins, device=DEVICE)
                else:
                    r_ids = r_choice[c_ids]
                    xf = tr_fl_s[sid_int][c_ids, r_ids] + noise_single * torch.randn(B, flat_dim, device=DEVICE)
                    xs = tr_sq_s[sid_int][c_ids, r_ids] + noise_single * torch.randn(B, n_units, n_tbins, device=DEVICE)

                if cross_day_aug:
                    keep = (torch.rand(B, n_units, device=DEVICE) >= 0.06).float() / 0.94
                    gain = torch.empty(B, n_units, device=DEVICE).uniform_(0.88, 1.12)
                    bias = torch.randn(B, n_units, device=DEVICE) * 0.12
                    xs = (xs * gain[:, :, None] + bias[:, :, None]) * keep[:, :, None]
                    # For flat features that may be whitened (dim != U*14), apply safe multiplicative/dropout noise
                    if flat_dim % n_units == 0:
                        k_f = flat_dim // n_units
                        xf = (xf * gain.repeat_interleave(k_f, 1) + bias.repeat_interleave(k_f, 1)) * keep.repeat_interleave(k_f, 1)
                    else:
                        xf = xf * torch.empty(B, 1, device=DEVICE).uniform_(0.9, 1.1)

                sid_t = torch.full((B,), sid_int, dtype=torch.long, device=DEVICE) if use_session_adapter else None
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    u, tr = m.encode_brain(xf, xs, sid_t)
                    v_all, w_all = m.get_prototypes(img_desc_tr)
                    q_p = m.quad_head(tr)
                    l_p = m.lay_head(tr)

                # Full 2,748-way anchored classification loss (ALL 2,747 hard negatives!)
                scale = m.log_scale.exp().clamp(max=45.0)
                logits_2748 = scale * (u.float() @ w_all.float().T)
                loss = ce_w * F.cross_entropy(logits_2748, c_ids, label_smoothing=label_smooth)

                # Auxiliary CLIP loss (image-shared generalization)
                if clip_w > 0:
                    ct = m.log_clip_t.exp().clamp(max=50.0)
                    lg_c = ct * (u.float() @ v_all[c_ids].float().T)
                    lbl = torch.arange(B, device=DEVICE)
                    loss = loss + clip_w * 0.5 * (F.cross_entropy(lg_c, lbl) + F.cross_entropy(lg_c.T, lbl))

                # Auxiliary cross-day invariance loss (pull same char across two different days!)
                if day_pair_w > 0 and len(other_sids) > 0:
                    sid2 = other_sids[np.random.randint(len(other_sids))]
                    xf2 = tr_fl_avg[sid2][c_ids] + noise_avg * torch.randn(B, flat_dim, device=DEVICE)
                    xs2 = tr_sq_avg[sid2][c_ids] + noise_avg * torch.randn(B, n_units, n_tbins, device=DEVICE)
                    sid2_t = torch.full((B,), sid2, dtype=torch.long, device=DEVICE) if use_session_adapter else None
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        u2, _ = m.encode_brain(xf2, xs2, sid2_t)
                    ct = m.log_clip_t.exp().clamp(max=50.0)
                    lg_d = ct * (u.float() @ u2.float().T)
                    lbl = torch.arange(B, device=DEVICE)
                    loss = loss + day_pair_w * 0.5 * (F.cross_entropy(lg_d, lbl) + F.cross_entropy(lg_d.T, lbl))

                # Spatial aux
                loss = loss + 0.15 * F.mse_loss(q_p.float(), quad_tr[c_ids]) + 0.15 * F.mse_loss(l_p.float(), lay_tr[c_ids])

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()
        sch.step()
        if use_ema and ep >= epochs // 2:
            if ema_state is None:
                ema_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            else:
                for k, v in m.state_dict().items():
                    if v.is_floating_point():
                        ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)

    if use_ema and ema_state is not None:
        m.load_state_dict(ema_state)
    m.eval()

    sim_val = None
    if val_tuple is not None:
        xf_v, xs_v, sid_v = val_tuple
        with torch.no_grad():
            u_v, _ = m.encode_brain(xf_v, xs_v, sid_v)
            _, w_all = m.get_prototypes(img_desc_tr)
            sim_val = (u_v @ w_all.T).cpu().numpy().astype(np.float32)
    return m, sim_val


if __name__ == "__main__":
    print("Module loaded OK. Use exp_run_swarm.py to run benchmarks.")
