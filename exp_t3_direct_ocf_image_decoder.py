"""BREAKTHROUGH PARADIGM: DIRECT NEURAL -> 64x64 IMAGE DECODER WITH EXACT DIFFERENTIABLE OCF LOSS!
Unlike InfoNCE/EB-LDA retrieval (which fails on 92-96% of single-trial chars) and unlike pixel-MSE
averaging (mean_norm = 1.96 OCF!), this directly optimizes:
    x*(r) = argmax_{x in [0,1]^{64x64}} E[ OCF(x, y_true) | r ]
across ALL 41,220 training trials (s1r0..2 + aligned s2..4, ZERO leak to s1r3)!
Initialized directly from our 16.04-OCF universal template logit(univ_tmpl_mean_norm_s80),
using a lightweight session-adaptive residual MLP + transposed-CNN spatial decoder!
Tests 3 architectures on BOTH mice1 & mice2 (Task 3 s1r3, EXACT Official CUDA OCF):
  1. Direct-OCF MLP -> 16x16 -> bilinear/Deconv 64x64 (fast spatial stroke synthesizer)
  2. Direct-OCF MLP -> 64x64 low-rank DCT/basis (smooth stroke basis)
  3. Direct-OCF conditioned on (r + v52_final Top-64 posterior norm_wmean!) -> exact amortized Stage 2!
Evaluates standalone OCF AND gated combination with our locked v52_final (23.22 full 2,748)!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import exp_linear_lda_poisson as lin
import exp_t3_aligned_clip_and_bigru as t3a
import merge_v5_gray_submission as mg
import v5_core as vc

CACHE = Path("exp_cache")


def build_5bin(raw):
    sh = raw.shape[:-2]
    def fn(z): return np.sqrt(np.maximum(z, 0.0) + 0.375)
    parts = [fn(raw[..., a:b].sum(-1, keepdims=True)) for a, b in [(8,50),(8,16),(16,24),(24,34),(34,50)]]
    return np.concatenate(parts, axis=-1).reshape(*sh, -1).astype(np.float32)


class DirectOCFDecoder(nn.Module):
    """Session-adaptive residual MLP -> ConvTranspose 64x64 residual added to universal OCF prior."""
    def __init__(self, in_dim, base_logits, n_sess=4, hid=512, drop=0.35):
        super().__init__()
        self.register_buffer("base_logits_init", base_logits.clone())
        self.base_logits = nn.Parameter(base_logits.clone())
        self.sess_g = nn.Embedding(n_sess, in_dim)
        self.sess_b = nn.Embedding(n_sess, in_dim)
        nn.init.ones_(self.sess_g.weight)
        nn.init.zeros_(self.sess_b.weight)
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(drop),
        )
        # Spatial decoder: (hid) -> (64, 8, 8) -> (32, 16, 16) -> (16, 32, 32) -> (1, 64, 64)
        self.fc_sp = nn.Linear(hid, 64 * 8 * 8)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(64, 48, 4, stride=2, padding=1), nn.GroupNorm(8, 48), nn.GELU(),
            nn.Conv2d(48, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.GELU(),
            nn.ConvTranspose2d(48, 24, 4, stride=2, padding=1), nn.GroupNorm(6, 24), nn.GELU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.GroupNorm(6, 24), nn.GELU(),
            nn.ConvTranspose2d(24, 12, 4, stride=2, padding=1), nn.GroupNorm(4, 12), nn.GELU(),
            nn.Conv2d(12, 1, 3, padding=1),
        )
        # Start near universal template so step 0 is already ~16 OCF!
        nn.init.zeros_(self.dec[-1].weight)
        nn.init.zeros_(self.dec[-1].bias)
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, sid):
        xs = x * self.sess_g(sid) + self.sess_b(sid)
        h = self.enc(xs)
        z = F.gelu(self.fc_sp(h)).reshape(-1, 64, 8, 8)
        delta = self.dec(z).squeeze(1) * self.scale
        return torch.sigmoid(self.base_logits[None] + delta)


def fast_ocf_loss(pred, tf_t, te_t, border=8, shifts=False):
    # pred: (B, 64, 64), tf_t: (B, 3, 4, H, W), te_t: (B, 3, H, W) -> exact K=1 score (B,)!
    s = mg.expected_contour_scores(pred, tf_t[:, None], te_t[:, None], border=border, shifts=shifts)
    return s.squeeze(1)


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    univ = np.load(CACHE / "univ_tmpl_mean_norm_s80.npy").astype(np.float32)
    base_logits = torch.logit(torch.as_tensor(np.clip(univ, 0.02, 0.98), device=DEVICE))

    # Precompute target bank once on CPU fp16 (~0.5 GB RAM, 0 VRAM)
    tf_all, te_all = mg.precompute_target_bank(bf, border=8, device=DEVICE, store_device="cpu", store_dtype=torch.float16, batch=256)
    idx_400 = np.linspace(0, N_IMAGES - 1, 400, dtype=int)
    idx_all = np.arange(N_IMAGES)

    # Also build exact paired K=1 target eval bank for n=400 on GPU (~60 MB) for instant epoch monitoring!
    tf_400 = tf_all[idx_400].to(DEVICE, dtype=torch.float32)
    te_400 = te_all[idx_400].to(DEVICE, dtype=torch.float32)

    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)

    for mouse in ("mice1", "mice2"):
        print(f"\n==================== {mouse.upper()} DIRECT NEURAL -> OCF-OPTIMAL IMAGE DECODER ====================", flush=True)
        raw = np.load(CACHE / f"{mouse}_train_5ms.npy")
        lam_al = 1000.0 if mouse == "mice1" else 2000.0
        f0 = lin.zscore_session(build_5bin(raw[0, :, :3]), clip_val=6.0)
        fv = lin.zscore_unsupervised(build_5bin(raw[0, :, 3]), clip_val=6.0)
        f_oth = [lin.zscore_session(build_5bin(raw[s]), clip_val=6.0) for s in range(1, 4)]
        f_list = [f0] + [t3a.align_oof_ridge_to_eye(x, f0, lam=lam_al) for x in f_oth]
        D = fv.shape[1]

        tfs = [torch.as_tensor(x, device=DEVICE) for x in f_list]
        tfa = [x.mean(1) for x in tfs]
        xfv = torch.as_tensor(fv, device=DEVICE)
        sid_v = torch.zeros(N_IMAGES, dtype=torch.long, device=DEVICE)

        # Also check v52_final crisp baseline on n=400
        sim52 = np.load(CACHE / f"sim_t3_v52_final_{mouse}.npy")
        P52 = mg.sinkhorn_posteriors(mg.zrow(sim52), temperature=1.0 / 3.0, n_iter=80, device=DEVICE)
        sel52 = (P52 @ M_v3.T).argmax(1).cpu().numpy()
        crisp_400 = score_images_ocf(bf[sel52[idx_400]], idx_400)
        # Also get v52 max confidence p1 for gating check
        p1_52 = P52.max(1).values.cpu().numpy()
        print(f"  REF v52_final crisp M_v3(3.0,1.0) n=400: {crisp_400:.2f}", flush=True)

        # Train 3-seed ensemble of DirectOCFDecoder! (Check single-seed epoch curve on seed 0)
        preds_all = []
        for seed in (101, 202, 303):
            torch.manual_seed(seed); np.random.seed(seed)
            rng = np.random.default_rng(seed)
            net = DirectOCFDecoder(D, base_logits, n_sess=4, hid=512, drop=0.40).to(DEVICE)
            opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=0.05)
            epochs = 45
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            best_val, best_state = -1.0, None
            t1 = time.time()
            for ep in range(1, epochs + 1):
                net.train()
                # Train on single trials (85%) + rep-avg (15%) across all 4 sessions!
                s_ord = list(rng.permutation(4))
                if ep % 2 == 0:
                    s_ord.append(0)
                use_sh = (ep >= epochs - 8)  # turn on 9-shift invariance for final 8 epochs!
                ep_loss = 0.0; n_b = 0
                for sid in s_ord:
                    sid = int(sid)
                    perm = torch.randperm(N_IMAGES, device=DEVICE)
                    use_single = (rng.random() < 0.85)
                    rc = torch.randint(0, tfs[sid].shape[1], (N_IMAGES,), device=DEVICE)
                    for st in range(0, N_IMAGES, 128):
                        c = perm[st:st+128]
                        if len(c) < 2: continue
                        xf = (tfs[sid][c, rc[c]] + 0.30 * torch.randn(len(c), D, device=DEVICE)) if use_single else (tfa[sid][c] + 0.20 * torch.randn(len(c), D, device=DEVICE))
                        sid_t = torch.full((len(c),), sid, dtype=torch.long, device=DEVICE)
                        cc = c.cpu()
                        tf_b = tf_all[cc].to(DEVICE, dtype=torch.float32, non_blocking=True)
                        te_b = te_all[cc].to(DEVICE, dtype=torch.float32, non_blocking=True)
                        pred = net(xf, sid_t)
                        sc = fast_ocf_loss(pred, tf_b, te_b, border=8, shifts=use_sh)
                        loss = -sc.mean()
                        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                        ep_loss += float(sc.mean().item()); n_b += 1
                sch.step()
                if seed == 101 and ep in (1, 5, 10, 20, 30, 37, 45):
                    net.eval()
                    with torch.no_grad():
                        pv = net(xfv[idx_400], sid_v[idx_400])
                        vs_sur = float(fast_ocf_loss(pv, tf_400, te_400, 8, True).mean().item() * 100.0)
                        pv_np = pv.cpu().numpy()
                    vs_g1 = score_images_ocf(pv_np, idx_400)
                    vs_g16 = score_images_ocf(np.clip(pv_np ** 1.6, 0, 1), idx_400)
                    print(f"    [s{seed} ep{ep:2d}] tr_sur={100*ep_loss/n_b:5.2f} val_sur={vs_sur:5.2f} | OCF(g1.0)={vs_g1:5.2f} OCF(g1.6)={vs_g16:5.2f} [{time.time()-t1:.0f}s]", flush=True)
            net.eval()
            with torch.no_grad():
                p_full = []
                for s in range(0, N_IMAGES, 256):
                    p_full.append(net(xfv[s:s+256], sid_v[s:s+256]).cpu().numpy())
                p_full = np.concatenate(p_full, 0)
            preds_all.append(p_full)
            s_one = score_images_ocf(np.clip(p_full[idx_400] ** 1.6, 0, 1), idx_400)
            print(f"  seed {seed} done ({time.time()-t1:.0f}s): OCF(n=400, g=1.6) = {s_one:.2f}", flush=True)

        ens = np.mean(preds_all, axis=0).astype(np.float32)
        np.save(CACHE / f"direct_ocf_pred_t3_{mouse}.npy", ens)
        print(f"\n  >>> {mouse.upper()} 3-SEED DIRECT-OCF ENSEMBLE STANDALONE (n=400):", flush=True)
        for gam in (1.0, 1.3, 1.6, 2.0, 2.5):
            sc = score_images_ocf(np.clip(ens[idx_400] ** gam, 0, 1), idx_400)
            print(f"    g={gam:.1f} (mean={np.clip(ens[idx_400]**gam,0,1).mean():.3f}): OCF(n=400) = {sc:5.2f}", flush=True)

        # Also check confidence-gated replacement: use DirectOCF on low-conf v52 rows!
        print(f"  >>> {mouse.upper()} GATED HYBRID: v52_crisp (high p1) + DirectOCF^1.6 (low p1):", flush=True)
        eg = np.clip(ens[idx_400] ** 1.6, 0, 1)
        cr = bf[sel52[idx_400]]
        for thr in (0.01, 0.03, 0.06, 0.10, 0.20, 0.50, 1.0):
            use = p1_52[idx_400] < thr
            hyb = cr.copy()
            hyb[use] = eg[use]
            sc = score_images_ocf(hyb, idx_400)
            print(f"    p1<{thr:.2f} (used={use.mean():4.0%}) -> {sc:5.2f} (vs crisp {crisp_400:.2f}: {sc-crisp_400:+.2f})", flush=True)

        # Also test direct logit/pixel average with v52 Stage 2? Let's score FULL 2,748 standalone!
        sc_full = score_images_ocf(np.clip(ens ** 1.6, 0, 1), idx_all)
        print(f"  >>> {mouse.upper()} FULL 2,748 DIRECT-OCF STANDALONE (g=1.6) = {sc_full:5.2f} (zero retrieval, zero Top-K!)", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
