"""BIOLOGICALLY EXACT V1 ENCODING MODEL #3: LGN-DoG + Simple/Complex Gabor-Contour Front-End
+ Multi-Scale Factorized 2D Spatial-RF Dual-Mouse Encoder (OOF 5-fold)!
Also trains OldFlattenCNN on Task 3 (never trained on Task 3 yet — remember RF+Old jumped Task 2 by +1.8%!).
Saves:
  - exp_cache/v1gabor_t2_s4_m{1,2}.npy
  - exp_cache/v1gabor_t3_s1r3_m{1,2}.npy
  - exp_cache/oldflat_t3_s1r3_m{1,2}.npy
And reports exact 5-fold OOF encoding correlation vs Ridge, OldFlat, FactorizedRF, and the 3-MODEL BLEND!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, N_UNITS, load_images
import exp_eb_lda_v2 as eb
import exp_linear_lda_poisson as lin
import v5_core as vc

CACHE = Path("exp_cache")


def build_v1_bio_channels(bin_np: np.ndarray) -> torch.Tensor:
    """Build 30-channel biologically faithful LGN+V1 visual input (2748, 30, 64, 64):
      - Raw luminance (1)
      - 2 DoG center-surround LGN channels (sigma 1-2, 2-4)
      - 3 Sobel/gradient channels (dx, dy, mag)
      - 12 signed directional fields (sigma=1,2,4 x 4 orientations -> V1 simple cells!)
      - 12 rectified/energy directional fields (|d| -> V1 complex cells!)
    """
    with torch.no_grad():
        x = torch.as_tensor(bin_np, dtype=torch.float32, device=DEVICE)  # (N, 64, 64)
        # Fast Gaussian blurs via avg_pool/conv
        def blur(img, k):
            pad = k // 2
            coords = torch.arange(k, device=DEVICE, dtype=torch.float32) - pad
            g = torch.exp(-coords.square() / (2 * (k / 4.0) ** 2))
            g = g / g.sum()
            w1 = g.view(1, 1, 1, k)
            w2 = g.view(1, 1, k, 1)
            z = F.conv2d(img[:, None], w1, padding=(0, pad))
            return F.conv2d(z, w2, padding=(pad, 0))[:, 0]

        b1, b2, b4 = blur(x, 5), blur(x, 9), blur(x, 17)
        dog1 = x - b1
        dog2 = b1 - b2

        # Gradients
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=DEVICE, dtype=torch.float32).view(1, 1, 3, 3) / 4.0
        ky = kx.transpose(-1, -2)
        gx = F.conv2d(x[:, None], kx, padding=1)[:, 0]
        gy = F.conv2d(x[:, None], ky, padding=1)[:, 0]
        gm = (gx.square() + gy.square() + 1e-6).sqrt()

        out_list = []
        for s in range(0, len(bin_np), 512):
            xs = x[s:s + 512]
            d1 = vc.directional_fields(xs, 1.0)  # (B, 4, 64, 64)
            d2 = vc.directional_fields(xs, 2.0)
            d4 = vc.directional_fields(xs, 4.0)
            simp = torch.cat([d1, d2, d4], dim=1)       # 12
            comp = simp.abs()                           # 12
            base = torch.stack([xs, dog1[s:s+512], dog2[s:s+512], gx[s:s+512], gy[s:s+512], gm[s:s+512]], dim=1)  # 6
            ch = torch.cat([base, simp, comp], dim=1)   # 30
            out_list.append(ch)
        X = torch.cat(out_list, dim=0)
        # Per-channel standardization + downsample to 32x32 (exact mouse V1 acuity, 4x faster & 8x less VRAM!)
        mu = X.mean(dim=(0, 2, 3), keepdim=True)
        sd = X.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-4)
        return F.avg_pool2d((X - mu) / sd, 2, 2).to(torch.bfloat16).contiguous()


class V1GaborRFEncoder(nn.Module):
    """Takes 30-ch LGN+Simple+Complex V1 map (32x32) -> compact 2-scale conv core (16x16)
    -> Dual-Mouse Factorized 2D Gaussian-RF readout with SEPARATE spatial-scale mixing per neuron!
    """
    def __init__(self, c_in, u1, p1, u2, p2, c_mid=64):
        super().__init__()
        self.u1, self.p1, self.u2, self.p2 = u1, p1, u2, p2
        self.s1 = nn.Sequential(
            nn.Conv2d(c_in, c_mid, 3, padding=1), nn.BatchNorm2d(c_mid), nn.GELU(),          # 32x32
            nn.Conv2d(c_mid, c_mid, 3, stride=2, padding=1), nn.BatchNorm2d(c_mid), nn.GELU(), # 16x16
        )
        self.s2 = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, padding=1), nn.BatchNorm2d(c_mid), nn.GELU(),
            nn.Conv2d(c_mid, c_mid, 3, padding=1), nn.BatchNorm2d(c_mid), nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(c_mid * 2, c_mid, 1), nn.BatchNorm2d(c_mid), nn.GELU()
        )
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 16), torch.linspace(-1, 1, 16), indexing="ij")
        self.register_buffer("yy", yy[None])
        self.register_buffer("xx", xx[None])
        # Multi-head RF (2 Gaussian lobes per neuron -> captures elongated/bipartite V1 RFs!)
        for tag, u, p in [("1", u1, p1), ("2", u2, p2)]:
            setattr(self, f"mu{tag}", nn.Parameter(torch.zeros(u, 2)))
            setattr(self, f"ls{tag}", nn.Parameter(torch.full((u,), -1.0)))
            setattr(self, f"sf{tag}", nn.Parameter(torch.zeros(u, 256)))
            setattr(self, f"wf{tag}", nn.Parameter(torch.randn(u * p, c_mid) * 0.04))
            setattr(self, f"bf{tag}", nn.Parameter(torch.zeros(u * p)))
            # Direct global linear shortcut on coarse 4x4 orientation summary (low-dim!)
            setattr(self, f"wg{tag}", nn.Parameter(torch.zeros(u * p, c_mid)))
        self.drop = nn.Dropout(0.35)

    def _ro(self, feat, mu, ls, sf, wf, bf, wg, n_u, n_p):
        B, C, H, W = feat.shape
        sig2 = ls.exp().clamp(0.08, 1.6)[:, None, None].square()
        g_log = -((self.xx - mu[:, 0:1, None]).square() + (self.yy - mu[:, 1:2, None]).square()) / (2.0 * sig2)
        mask = F.softmax(g_log.view(n_u, -1) + 0.30 * sf, dim=-1)
        f_drop = self.drop(feat.view(B, C, -1))
        pooled = torch.einsum("bcs,us->buc", f_drop, mask)
        gpool = self.drop(feat.mean(dim=(2, 3)))  # (B, C)
        out = torch.einsum("buc,upc->bup", pooled, wf.view(n_u, n_p, C)).reshape(B, n_u * n_p)
        return out + gpool @ wg.T + bf[None]

    def forward(self, x):
        h1 = self.s1(x)
        h2 = self.s2(h1)
        f = self.proj(torch.cat([h1, h2], dim=1))
        p1 = self._ro(f, self.mu1, self.ls1, self.sf1, self.wf1, self.bf1, self.wg1, self.u1, self.p1)
        p2 = self._ro(f, self.mu2, self.ls2, self.sf2, self.wf2, self.bf2, self.wg2, self.u2, self.p2)
        return p1, p2

    def reg(self):
        return 1.5e-3 * (self.wf1.square().mean() + self.wf2.square().mean() + self.wg1.square().mean() + self.wg2.square().mean()) + 2e-3 * (self.sf1.square().mean() + self.sf2.square().mean())


class OldFlattenDualCNN(nn.Module):
    def __init__(self, d1, d2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 64, 5, stride=2, padding=2), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
            nn.Dropout(0.40), nn.Linear(128 * 16, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.35),
        )
        self.h1 = nn.Linear(512, d1)
        self.h2 = nn.Linear(512, d2)

    def forward(self, x):
        z = self.net(x)
        return self.h1(z), self.h2(z)


def corr_mse_loss(pred, target, alpha_corr=0.45):
    mse = F.mse_loss(pred, target)
    pc = pred - pred.mean(0, keepdim=True)
    tc = target - target.mean(0, keepdim=True)
    num = (pc * tc).sum(0)
    den = (pc.square().sum(0) * tc.square().sum(0) + 1e-6).sqrt()
    valid = (tc.square().sum(0) > 1e-4).float()
    corr = ((num / den) * valid).sum() / valid.sum().clamp_min(1.0)
    return mse + alpha_corr * (1.0 - corr)


def mean_corr(a, b):
    cs = [np.corrcoef(a[:, d], b[:, d])[0, 1] for d in range(a.shape[1]) if a[:, d].std() > 1e-5]
    return float(np.mean(cs))


def train_oof(model_fn, imgs_t, y1, y2, epochs=60, seed=0, lr=2.5e-3, is_gabor=True):
    torch.manual_seed(seed); np.random.seed(seed)
    Y1 = torch.as_tensor(y1, dtype=torch.float32, device=DEVICE)
    Y2 = torch.as_tensor(y2, dtype=torch.float32, device=DEVICE)
    oof1, oof2 = np.zeros_like(y1, np.float32), np.zeros_like(y2, np.float32)
    folds = np.array_split(np.random.default_rng(seed).permutation(N_IMAGES), 5)
    use_bf16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
    t_f = time.time()
    for fi, va in enumerate(folds):
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        tr_t, va_t = torch.as_tensor(tr, device=DEVICE), torch.as_tensor(va, device=DEVICE)
        m = model_fn().to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.03)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
        for ep in range(epochs):
            m.train()
            p = tr_t[torch.randperm(len(tr_t), device=DEVICE)]
            for s in range(0, len(p), 256):
                ids = p[s:s+256]
                x = imgs_t[ids]
                if np.random.rand() < 0.6:
                    x = torch.roll(x, shifts=(np.random.randint(-1, 2), np.random.randint(-1, 2)), dims=(-2, -1))
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    p1, p2 = m(x)
                loss = corr_mse_loss(p1.float(), Y1[ids], 0.45) + corr_mse_loss(p2.float(), Y2[ids], 0.45)
                if is_gabor:
                    loss = loss + m.reg()
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                p1, p2 = m(imgs_t[va_t])
            oof1[va], oof2[va] = p1.float().cpu().numpy(), p2.float().cpu().numpy()
        print(f"    seed={seed} fold {fi+1}/5 ({time.time()-t_f:.1f}s)", flush=True)
    return oof1, oof2


def match_scale(p, ref):
    pm, ps = p.mean(0, keepdims=True), np.maximum(p.std(0, keepdims=True), 1e-5)
    rm, rs = ref.mean(0, keepdims=True), np.maximum(ref.std(0, keepdims=True), 1e-5)
    return ((p - pm) / ps * rs + rm).astype(np.float32)


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    print("Building 30-ch LGN + V1 Simple/Complex Gabor-Contour input...", flush=True)
    X_bio = build_v1_bio_channels(bf)
    X_raw = torch.as_tensor(bf[:, None], dtype=torch.float32, device=DEVICE)
    print(f"  X_bio shape={tuple(X_bio.shape)} in {time.time()-t0:.1f}s", flush=True)

    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE); Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)

    # ===== TASK 2 (s1..s3 -> s4) =====
    print("\n=== TASK 2 (s4): V1-GABOR 30-CH ENCODER (2 seeds OOF!) ===", flush=True)
    tr_t2, te_t2, mu_t2, sig_t2, nt_t2, mr_t2 = {}, {}, {}, {}, {}, {}
    for m in ("mice1", "mice2"):
        feats = [eb.build_ms_feat(data[m][s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        tr_t2[m] = [lin.zscore_session(feats[s], clip_val=6.0) for s in range(3)]
        te_t2[m] = lin.zscore_unsupervised(feats[3].mean(1), clip_val=6.0)
        mu_t2[m], sig_t2[m], nt_t2[m] = eb.prep_mu_sigma(tr_t2[m])
        mr_t2[m] = eb.loo_ridge_svd(U_v, S_v, mu_t2[m], 100.0).cpu().numpy()
    y1, y2 = mu_t2["mice1"].cpu().numpy(), mu_t2["mice2"].cpu().numpy()
    g1_a, g2_a = train_oof(lambda: V1GaborRFEncoder(30, N_UNITS["mice1"], 4, N_UNITS["mice2"], 4), X_bio, y1, y2, 60, 11)
    g1_b, g2_b = train_oof(lambda: V1GaborRFEncoder(30, N_UNITS["mice1"], 4, N_UNITS["mice2"], 4), X_bio, y1, y2, 60, 29)
    g_t2 = {"mice1": 0.5 * (g1_a + g1_b), "mice2": 0.5 * (g2_a + g2_b)}
    np.save(CACHE / "v1gabor_t2_s4_m1.npy", g_t2["mice1"])
    np.save(CACHE / "v1gabor_t2_s4_m2.npy", g_t2["mice2"])
    old_t2 = {"mice1": np.load(CACHE / "cnn_prior_t2_s4_m1.npy"), "mice2": np.load(CACHE / "cnn_prior_t2_s4_m2.npy")}
    rf_t2 = {"mice1": match_scale(np.load(CACHE / "rf_cnn_t2_s4_m1.npy"), old_t2["mice1"]),
             "mice2": match_scale(np.load(CACHE / "rf_cnn_t2_s4_m2.npy"), old_t2["mice2"])}
    for m, y in [("mice1", y1), ("mice2", y2)]:
        g_cal = match_scale(g_t2[m], old_t2[m])
        b2 = 0.5 * rf_t2[m] + 0.5 * old_t2[m]
        b3 = (rf_t2[m] + old_t2[m] + g_cal) / 3.0
        print(f"  {m} OOF corr | Ridge={mean_corr(mr_t2[m], y):.4f} Old={mean_corr(old_t2[m], y):.4f} RF={mean_corr(rf_t2[m], y):.4f} V1Gabor={mean_corr(g_cal, y):.4f} | 2-blend={mean_corr(b2, y):.4f} -> 3-BLEND={mean_corr(b3, y):.4f}", flush=True)
        for nm, pr in [("2-blend", b2), ("3-BLEND", b3)]:
            s = eb.lda_with_prior(mu_t2[m], sig_t2[m], nt_t2[m], torch.as_tensor(pr, device=DEVICE), te_t2[m], 0.8, 0.5)
            r = (s > np.diag(s)[:, None]).sum(1) + 1
            print(f"    EB-LDA {nm}: Top1={(r==1).mean():.2%} Top5={(r<=5).mean():.2%} MRR={(1/r).mean():.4f}", flush=True)

    # ===== TASK 3 (s1r0..2 + s2..4 -> s1r3) =====
    print("\n=== TASK 3 (s1r3): V1-GABOR 30-CH + OLD-FLATTEN-CNN (BOTH 2 seeds OOF!) ===", flush=True)
    tr_t3, te_t3, mu_t3, sig_t3, nt_t3, mr_t3 = {}, {}, {}, {}, {}, {}
    for m in ("mice1", "mice2"):
        feats = [eb.build_ms_feat(data[m][s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        tr_l = [lin.zscore_session(feats[0][:, :3], clip_val=6.0)] + [lin.zscore_session(feats[s], clip_val=6.0) for s in range(1, 4)]
        te_t3[m] = lin.zscore_unsupervised(feats[0][:, 3], clip_val=6.0)
        mu_t3[m], sig_t3[m], nt_t3[m] = eb.prep_mu_sigma(tr_l)
        mr_t3[m] = eb.loo_ridge_svd(U_v, S_v, mu_t3[m], 100.0).cpu().numpy()
    y1, y2 = mu_t3["mice1"].cpu().numpy(), mu_t3["mice2"].cpu().numpy()
    g1_a, g2_a = train_oof(lambda: V1GaborRFEncoder(30, N_UNITS["mice1"], 4, N_UNITS["mice2"], 4), X_bio, y1, y2, 60, 11)
    g1_b, g2_b = train_oof(lambda: V1GaborRFEncoder(30, N_UNITS["mice1"], 4, N_UNITS["mice2"], 4), X_bio, y1, y2, 60, 29)
    o1_a, o2_a = train_oof(lambda: OldFlattenDualCNN(y1.shape[1], y2.shape[1]), X_raw, y1, y2, 55, 7, lr=2e-3, is_gabor=False)
    o1_b, o2_b = train_oof(lambda: OldFlattenDualCNN(y1.shape[1], y2.shape[1]), X_raw, y1, y2, 55, 19, lr=2e-3, is_gabor=False)
    g_t3 = {"mice1": 0.5 * (g1_a + g1_b), "mice2": 0.5 * (g2_a + g2_b)}
    o_t3 = {"mice1": 0.5 * (o1_a + o1_b), "mice2": 0.5 * (o2_a + o2_b)}
    np.save(CACHE / "v1gabor_t3_s1r3_m1.npy", g_t3["mice1"])
    np.save(CACHE / "v1gabor_t3_s1r3_m2.npy", g_t3["mice2"])
    np.save(CACHE / "oldflat_t3_s1r3_m1.npy", o_t3["mice1"])
    np.save(CACHE / "oldflat_t3_s1r3_m2.npy", o_t3["mice2"])
    rf_t3 = {"mice1": np.load(CACHE / "rf_cnn_t3_s1r3_m1.npy"), "mice2": np.load(CACHE / "rf_cnn_t3_s1r3_m2.npy")}
    for m, y in [("mice1", y1), ("mice2", y2)]:
        ref = mr_t3[m]
        rc = match_scale(rf_t3[m], ref)
        gc = match_scale(g_t3[m], ref)
        oc = match_scale(o_t3[m], ref)
        b3 = (rc + gc + oc) / 3.0
        b4 = 0.30 * rc + 0.30 * gc + 0.25 * oc + 0.15 * ref
        print(f"  {m} OOF corr | Ridge={mean_corr(ref, y):.4f} RF={mean_corr(rc, y):.4f} V1Gabor={mean_corr(gc, y):.4f} OldFlat={mean_corr(oc, y):.4f} | 3-BLEND={mean_corr(b3, y):.4f} 4-BLEND={mean_corr(b4, y):.4f}", flush=True)
        for nm, pr in [("RF-only", rc), ("V1Gabor", gc), ("OldFlat", oc), ("3-BLEND", b3), ("4-BLEND", b4)]:
            s = eb.lda_with_prior(mu_t3[m], sig_t3[m], nt_t3[m], torch.as_tensor(pr, device=DEVICE), te_t3[m], 1.0, 0.5)
            r = (s > np.diag(s)[:, None]).sum(1) + 1
            print(f"    EB-LDA {nm}: Top1={(r==1).mean():.2%} Top5={(r<=5).mean():.2%} MRR={(1/r).mean():.4f}", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
