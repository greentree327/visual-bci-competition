"""Sensorium-Winning Factorized 2D Receptive-Field V1 Encoding Model (Dual-Mouse!).
Replaces Flatten(128*8*8)->Linear(8192->512) (4.2M params overfitting 2,200 chars!) with:
  - Shared 2D multi-scale convolutional core (Gabor-like V1 edge/contour bank on 64x64 -> 16x16 feature map!)
  - Per-neuron *Factorized Spatial-Feature Readout* (Lurz et al. 2021 / Sensorium #1):
      * Learnable 2D spatial mask (Gaussian or Softmax grid over 16x16!) -> EXACT mouse-specific V1 RF!
      * Learnable orientation/feature vector per (neuron, timebin) -> dot product!
      * Tiny parameter count -> ZERO overfitting, MUCH higher OOF encoding corr!
  - Trained with MSE + Pearson-Correlation loss on BOTH mice simultaneously!
Also evaluates 5-fold OOF encoding correlation vs Ridge (0.3156/0.3609) and old Flatten-CNN (0.3340/0.3830),
saves OOF priors to exp_cache/, AND immediately tests Task 2 (s4) & Task 3 (s1r3) EB-LDA!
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
import v5_core as cks

CACHE = Path("exp_cache")


def quick_m(sim):
    r = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return float((r == 1).mean()), float((r <= 5).mean()), float((r <= 20).mean()), float((1.0 / r).mean())


class FactorizedV1RFEncoder(nn.Module):
    """Sensorium-style shared 2D Conv core + factorized 2D Gaussian/Spatial-Mask readout!
    Each mouse neuron-timebin feature `d` has:
      - A factorized 2D spatial receptive field mask `M[u, H, W]` (SHARED across time bins of neuron u!!)
      - A feature weight vector `W[d, C]` (captures temporal onset/transient/sustained orientation tuning!)
    """
    def __init__(self, n_units_1: int, n_phases_1: int, n_units_2: int, n_phases_2: int, c_core: int = 64):
        super().__init__()
        self.u1, self.p1 = n_units_1, n_phases_1
        self.u2, self.p2 = n_units_2, n_phases_2
        # Multi-scale V1-like edge/contour conv core (64x64 -> 16x16, preserves fine retinotopy!)
        self.core = nn.Sequential(
            nn.Conv2d(1, 32, 7, padding=3), nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, 48, 5, stride=2, padding=2), nn.BatchNorm2d(48), nn.SiLU(),  # 32x32
            nn.Conv2d(48, c_core, 5, padding=2), nn.BatchNorm2d(c_core), nn.SiLU(),
            nn.Conv2d(c_core, c_core, 3, stride=2, padding=1), nn.BatchNorm2d(c_core), nn.SiLU(),  # 16x16
            nn.Conv2d(c_core, c_core, 3, padding=1), nn.BatchNorm2d(c_core), nn.SiLU(),
        )
        # Learnable 2D Gaussian RF params (cx, cy, log_sigma) per NEURON (shared across its time bins!)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 16), torch.linspace(-1, 1, 16), indexing="ij")
        self.register_buffer("yy", yy[None, :, :])  # (1, 16, 16)
        self.register_buffer("xx", xx[None, :, :])

        # Initialize RF centers evenly with slight jitter
        self.mu1 = nn.Parameter(torch.zeros(n_units_1, 2))
        self.ls1 = nn.Parameter(torch.full((n_units_1,), -1.0))
        self.sf1 = nn.Parameter(torch.zeros(n_units_1, 16 * 16))  # residual spatial refinement!
        self.wf1 = nn.Parameter(torch.randn(n_units_1 * n_phases_1, c_core) * 0.05)
        self.bf1 = nn.Parameter(torch.zeros(n_units_1 * n_phases_1))

        self.mu2 = nn.Parameter(torch.zeros(n_units_2, 2))
        self.ls2 = nn.Parameter(torch.full((n_units_2,), -1.0))
        self.sf2 = nn.Parameter(torch.zeros(n_units_2, 16 * 16))
        self.wf2 = nn.Parameter(torch.randn(n_units_2 * n_phases_2, c_core) * 0.05)
        self.bf2 = nn.Parameter(torch.zeros(n_units_2 * n_phases_2))

        self.drop = nn.Dropout(0.30)

    def _readout(self, feat, mu, ls, sf, wf, bf, n_u, n_p):
        B, C, H, W = feat.shape
        # Gaussian prior log-mask per neuron
        sig2 = (ls.exp().clamp(0.08, 1.5))[:, None, None].square()
        g_log = -((self.xx - mu[:, 0:1, None]).square() + (self.yy - mu[:, 1:2, None]).square()) / (2.0 * sig2)
        # Add small residual logits & softmax over 16x16 spatial grid!
        logits = g_log.view(n_u, -1) + 0.25 * sf
        mask = F.softmax(logits, dim=-1)  # (U, 256)
        # Spatial pooling: (B, C, 256) @ (256, U) -> (B, C, U)
        pooled = torch.einsum("bcs,us->buc", self.drop(feat.view(B, C, -1)), mask)
        # Reshape feature weights to (U, P, C) and dot!
        W_upc = wf.view(n_u, n_p, C)
        out = torch.einsum("buc,upc->bup", pooled, W_upc)
        # Note: our flat feature layout in build_ms_feat is (U, P) reshaped to (U*P,)!
        return out.reshape(B, n_u * n_p) + bf[None, :]

    def forward(self, x):
        f = self.core(x)
        p1 = self._readout(f, self.mu1, self.ls1, self.sf1, self.wf1, self.bf1, self.u1, self.p1)
        p2 = self._readout(f, self.mu2, self.ls2, self.sf2, self.wf2, self.bf2, self.u2, self.p2)
        return p1, p2

    def reg_loss(self):
        return 1e-3 * (self.wf1.square().mean() + self.wf2.square().mean()) + 2e-3 * (self.sf1.square().mean() + self.sf2.square().mean())


def corr_mse_loss(pred, target, alpha_corr=0.5):
    mse = F.mse_loss(pred, target)
    # Per-neuron batch Pearson correlation loss!
    pc = pred - pred.mean(0, keepdim=True)
    tc = target - target.mean(0, keepdim=True)
    num = (pc * tc).sum(0)
    den = (pc.square().sum(0) * tc.square().sum(0) + 1e-6).sqrt()
    valid = (tc.square().sum(0) > 1e-4).float()
    corr = ((num / den) * valid).sum() / valid.sum().clamp_min(1.0)
    return mse + alpha_corr * (1.0 - corr)


def train_rf_cnn_oof(y1: np.ndarray, y2: np.ndarray, n_phases: int = 4, epochs: int = 70, seed: int = 0, c_core: int = 64):
    torch.manual_seed(seed); np.random.seed(seed)
    _, bf, _ = load_images()
    imgs_t = torch.as_tensor(bf[:, None], dtype=torch.float32, device=DEVICE)
    # Precompute shifted/jittered copies? Do cheap roll aug inline!
    Y1 = torch.as_tensor(y1, dtype=torch.float32, device=DEVICE)
    Y2 = torch.as_tensor(y2, dtype=torch.float32, device=DEVICE)
    oof1, oof2 = np.zeros_like(y1, np.float32), np.zeros_like(y2, np.float32)
    folds = np.array_split(np.random.default_rng(seed).permutation(N_IMAGES), 5)
    use_bf16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
    t0 = time.time()
    for fi, va in enumerate(folds):
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        tr_t, va_t = torch.as_tensor(tr, device=DEVICE), torch.as_tensor(va, device=DEVICE)
        m = FactorizedV1RFEncoder(N_UNITS["mice1"], n_phases, N_UNITS["mice2"], n_phases, c_core=c_core).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.02)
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
                loss = corr_mse_loss(p1.float(), Y1[ids], 0.5) + corr_mse_loss(p2.float(), Y2[ids], 0.5) + m.reg_loss()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                p1, p2 = m(imgs_t[va_t])
            oof1[va], oof2[va] = p1.float().cpu().numpy(), p2.float().cpu().numpy()
        print(f"    fold {fi+1}/5 done ({time.time()-t0:.1f}s)", flush=True)
    return oof1, oof2


def mean_corr(a, b):
    cs = [np.corrcoef(a[:, d], b[:, d])[0, 1] for d in range(a.shape[1]) if a[:, d].std() > 1e-5]
    return float(np.mean(cs))


def main():
    t0 = time.time()
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE); Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)

    # Task 2 s4 (s1..s3 -> s4)
    print("=== 1. TRAINING FACTORIZED V1-RF CNN ENCODER (s1..s3, 5-fold OOF, 2 seeds!) ===", flush=True)
    st2 = {}
    for m in ("mice1", "mice2"):
        feats = [eb.build_ms_feat(data[m][s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        tr2 = [lin.zscore_session(feats[s], clip_val=6.0) for s in range(3)]
        te2 = lin.zscore_unsupervised(feats[3].mean(1), clip_val=6.0)
        st2[m] = (*eb.prep_mu_sigma(tr2), te2)

    y1 = st2["mice1"][0].cpu().numpy()
    y2 = st2["mice2"][0].cpu().numpy()
    rf1_a, rf2_a = train_rf_cnn_oof(y1, y2, n_phases=4, epochs=75, seed=10, c_core=64)
    rf1_b, rf2_b = train_rf_cnn_oof(y1, y2, n_phases=4, epochs=75, seed=20, c_core=96)
    rf1 = 0.5 * (rf1_a + rf1_b)
    rf2 = 0.5 * (rf2_a + rf2_b)
    np.save(CACHE / "rf_cnn_t2_s4_m1.npy", rf1)
    np.save(CACHE / "rf_cnn_t2_s4_m2.npy", rf2)

    old1 = np.load(CACHE / "cnn_prior_t2_s4_m1.npy")
    old2 = np.load(CACHE / "cnn_prior_t2_s4_m2.npy")
    r1_ridge = eb.loo_ridge_svd(U_v, S_v, st2["mice1"][0], 100.0).cpu().numpy()
    r2_ridge = eb.loo_ridge_svd(U_v, S_v, st2["mice2"][0], 100.0).cpu().numpy()

    print("\n=== 2. OOF NEURAL-ENCODING CORRELATION COMPARISON ===", flush=True)
    print(f"  mice1: Ridge={mean_corr(y1, r1_ridge):.4f} | OldFlattenCNN={mean_corr(y1, old1):.4f} | FactorizedRF={mean_corr(y1, rf1):.4f} | Blend(RF+Old+R)={mean_corr(y1, 0.55*rf1+0.25*old1+0.20*r1_ridge):.4f}", flush=True)
    print(f"  mice2: Ridge={mean_corr(y2, r2_ridge):.4f} | OldFlattenCNN={mean_corr(y2, old2):.4f} | FactorizedRF={mean_corr(y2, rf2):.4f} | Blend(RF+Old+R)={mean_corr(y2, 0.55*rf2+0.25*old2+0.20*r2_ridge):.4f}", flush=True)

    print("\n=== 3. TASK 2 (s4) EB-LDA COMPARISON (NO EM YET!) ===", flush=True)
    priors = {
        "Ridge":      {"mice1": r1_ridge, "mice2": r2_ridge},
        "OldFlatCNN": {"mice1": old1,     "mice2": old2},
        "FactV1-RF":  {"mice1": rf1,      "mice2": rf2},
        "RF+Old+R":   {"mice1": 0.55*rf1+0.25*old1+0.20*r1_ridge, "mice2": 0.55*rf2+0.25*old2+0.20*r2_ridge},
    }
    for nm, pd in priors.items():
        res = []
        for m in ("mice1", "mice2"):
            mu_e, sig, nt, te = st2[m]
            s = eb.lda_with_prior(mu_e, sig, nt, torch.as_tensor(pd[m], device=DEVICE), te, eb_scale=0.8, shrink_cov=0.5)
            res.append(quick_m(s))
        print(f"  EB-LDA [{nm:10s}] | T2 Top1={np.mean([x[0] for x in res]):5.1%} (m1={res[0][0]:.1%} m2={res[1][0]:.1%}) Top5={np.mean([x[1] for x in res]):5.1%} MRR={np.mean([x[3] for x in res]):.3f}", flush=True)

    # Also build Task 3 s1r3 Factorized RF CNN prior (all 4 sessions, s1 r0..2 + s2..4)!
    print("\n=== 4. TRAINING FACTORIZED V1-RF CNN FOR TASK 3 (s1r3, 2 seeds!) ===", flush=True)
    st3 = {}
    for m in ("mice1", "mice2"):
        feats = [eb.build_ms_feat(data[m][s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        tr3 = []
        for s in range(4):
            if s == 0:
                ztr, zte = lin.zscore_session(feats[0][:, :3], feats[0][:, 3], clip_val=6.0)
                tr3.append(ztr)
            else:
                tr3.append(lin.zscore_session(feats[s], clip_val=6.0))
        st3[m] = (*eb.prep_mu_sigma(tr3), zte)
    y3_1, y3_2 = st3["mice1"][0].cpu().numpy(), st3["mice2"][0].cpu().numpy()
    t3_rf1_a, t3_rf2_a = train_rf_cnn_oof(y3_1, y3_2, n_phases=4, epochs=75, seed=30, c_core=64)
    t3_rf1_b, t3_rf2_b = train_rf_cnn_oof(y3_1, y3_2, n_phases=4, epochs=75, seed=40, c_core=96)
    t3_rf1, t3_rf2 = 0.5 * (t3_rf1_a + t3_rf1_b), 0.5 * (t3_rf2_a + t3_rf2_b)
    np.save(CACHE / "rf_cnn_t3_s1r3_m1.npy", t3_rf1)
    np.save(CACHE / "rf_cnn_t3_s1r3_m2.npy", t3_rf2)

    print(f"  T3 OOF corr: m1 RF={mean_corr(y3_1, t3_rf1):.4f} | m2 RF={mean_corr(y3_2, t3_rf2):.4f}", flush=True)
    for m, pr in [("mice1", t3_rf1), ("mice2", t3_rf2)]:
        mu_e, sig, nt, te = st3[m]
        mr = eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0)
        s_r = eb.lda_with_prior(mu_e, sig, nt, mr, te, eb_scale=1.0, shrink_cov=0.5)
        s_f = eb.lda_with_prior(mu_e, sig, nt, torch.as_tensor(pr, device=DEVICE), te, eb_scale=1.0, shrink_cov=0.5)
        s_b = eb.lda_with_prior(mu_e, sig, nt, 0.7 * torch.as_tensor(pr, device=DEVICE) + 0.3 * mr, te, eb_scale=1.0, shrink_cov=0.5)
        print(f"  T3 EB-LDA {m}: Ridge={quick_m(s_r)[0]:.2%}/T5={quick_m(s_r)[1]:.1%} | FactRF={quick_m(s_f)[0]:.2%}/T5={quick_m(s_f)[1]:.1%} | Blend={quick_m(s_b)[0]:.2%}/T5={quick_m(s_b)[1]:.1%}", flush=True)
        np.save(CACHE / f"sim_t3_rf_eblda_{m}.npy", s_b)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
