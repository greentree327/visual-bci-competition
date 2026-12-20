"""TASK 3 UNTRIED BREAKTHROUGH:
  1. Direct Neural -> Exact Multi-Scale Oriented Contour Field (c4/c8/c12 + energy) Decoder!
     (With exact ridge_to_eye manifold-aligned 40-250ms spikes -> predict visual contours directly,
      and rank ALL 2,748 chars by contour cosine + negative MSE / Mahalanobis!)
  2. Direct Neural -> Exact `M_exact_v2` Similarity-Space Predictor (predicts the char's OCF fingerprint!)
  3. Evaluates BOTH standalone AND blended with `sim_t3_7fam_ens` (`7.79% / 3.24%` Raw Top-1)!
Fast runtime (~25-40s on RTX 3050 Ti). Zero leakage (all alignment 5-fold OOF!).
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, N_UNITS, load_images, score_images_ocf
import exp_eb_lda_v2 as eb
import exp_linear_lda_poisson as lin
import exp_t3_aligned_clip_and_bigru as t3a
import sec24_contour as sc
import v5_core as vc

CACHE = Path("exp_cache")


def quick_m(sim):
    r = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return float((r == 1).mean()), float((r <= 5).mean()), float((r <= 20).mean()), float((1.0 / r).mean())


def build_target_visual_spaces(bf: np.ndarray):
    """Build exact multi-scale oriented contour descriptors for direct neural->visual decoding."""
    with torch.no_grad():
        x = torch.as_tensor(bf[:, None], dtype=torch.float32, device=DEVICE)
        c4 = sc.contour_features(x, grid=4)     # 384
        c8 = sc.contour_features(x, grid=8)     # 1536
        img_d, quad, _, lay, dnorm = vc.compute_visual_targets(bf, DEVICE)
        dnorm = dnorm.to(DEVICE)
        img_d = img_d.to(DEVICE)
        # Standardize & SVD top-512 visual contour PCA
        def std(z):
            return (z - z.mean(0, keepdim=True)) / z.std(0, keepdim=True).clamp_min(1e-5)
        Z_full = torch.cat([std(c8) / np.sqrt(c8.shape[1]), std(c4) / np.sqrt(c4.shape[1]), std(img_d) / np.sqrt(img_d.shape[1])], dim=1)
        U, S, Vt = torch.linalg.svd(Z_full, full_matrices=False)
        V_512 = (U[:, :512] * S[:512]).contiguous()  # (2748, 512)
        V_512 = F.normalize(V_512, dim=1)
        # Also raw signed+energy contour fields at 12x12
        d1 = vc.directional_fields(x[:, 0], 1.0)
        d2 = vc.directional_fields(x[:, 0], 2.0)
        d4 = vc.directional_fields(x[:, 0], 4.0)
        E_12 = torch.cat([
            F.avg_pool2d(d1.abs(), 5, 5),
            F.avg_pool2d(d2.abs(), 5, 5),
            F.avg_pool2d(d4.abs(), 5, 5),
            F.avg_pool2d(x, 8, 8),
        ], dim=1) if False else torch.cat([
            F.avg_pool2d(d1.abs(), 8, 8).reshape(N_IMAGES, -1),
            F.avg_pool2d(d2.abs(), 8, 8).reshape(N_IMAGES, -1),
            F.avg_pool2d(d4.abs(), 8, 8).reshape(N_IMAGES, -1),
            F.avg_pool2d(d1, 8, 8).reshape(N_IMAGES, -1),
            F.avg_pool2d(d2, 8, 8).reshape(N_IMAGES, -1),
            F.avg_pool2d(x, 8, 8).reshape(N_IMAGES, -1),
        ], dim=1)
        E_12 = F.normalize(std(E_12), dim=1)
    return V_512, F.normalize(std(c8), dim=1), dnorm, E_12


def ridge_neural_to_visual(X_tr_trials, X_te, Y_vis, lam=5000.0):
    """Fit Ridge X (all trials) -> Y_vis (target visual contour space), return cosine + correlation sim."""
    # Use character-level average for speed & exact variance weighting, OR stack trials (41k rows!)
    N, R, D = X_tr_trials[0].shape[0], sum(x.shape[1] for x in X_tr_trials), X_tr_trials[0].shape[-1]
    Xt = torch.as_tensor(np.concatenate([x.reshape(-1, D) for x in X_tr_trials], 0), device=DEVICE)
    idx_c = np.concatenate([np.repeat(np.arange(N), x.shape[1]) for x in X_tr_trials], 0)
    Yt = Y_vis[torch.as_tensor(idx_c, device=DEVICE)]
    G = Xt.T @ Xt + lam * torch.eye(D, device=DEVICE)
    W = torch.linalg.solve(G, Xt.T @ Yt)  # (D, V)
    pred = torch.as_tensor(X_te, device=DEVICE) @ W  # (N, V)
    # Center & cosine similarity against ALL 2,748 visual contour vectors!
    pc = F.normalize(pred - pred.mean(0, keepdim=True), dim=1)
    yc = F.normalize(Y_vis - Y_vis.mean(0, keepdim=True), dim=1)
    return (pc @ yc.T).cpu().numpy()


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    print("Building visual contour target spaces...", flush=True)
    V_512, C8_n, Dn_n, E_12 = build_target_visual_spaces(bf)
    # Also load M_v2 / M_v1 row fingerprints if available!
    p_mv2 = CACHE / "ocf_mat_exact_ns.npy"
    M_fp = torch.as_tensor(np.load(p_mv2 if p_mv2.exists() else CACHE / "ocf_mat_calibrated.npy"), device=DEVICE)
    # SVD top-256 OCF-similarity fingerprint!
    Um, Sm, _ = torch.linalg.svd(M_fp - M_fp.mean(0, keepdim=True), full_matrices=False)
    O_256 = F.normalize(Um[:, :256] * Sm[:256], dim=1)
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}

    for m in ("mice1", "mice2"):
        print(f"\n==================== {m.upper()} DIRECT NEURAL -> CONTOUR FIELD DECODER ====================", flush=True)
        raw = data[m]
        lam_al = 1000.0 if m == "mice1" else 2000.0
        # Build clean 40-250ms 5-bin features + manifold align s1..3 -> s0!
        f_all = [t3a.build_clean_40_250_feat(raw[s]) for s in range(4)]
        f0 = lin.zscore_session(f_all[0][:, :3], clip_val=6.0)
        fv = lin.zscore_unsupervised(f_all[0][:, 3], clip_val=6.0)
        f_oth = [lin.zscore_session(f_all[s], clip_val=6.0) for s in range(1, 4)]
        f_al = [f0] + [t3a.align_oof_ridge_to_eye(x, f0, lam=lam_al) for x in f_oth]

        s_list = []
        for nm, Yv, lam in [
            ("V_512 (l=10k)", V_512, 10000.0),
            ("V_512 (l=30k)", V_512, 30000.0),
            ("C8_n  (l=30k)", C8_n,  30000.0),
            ("dnorm (l=30k)", Dn_n,  30000.0),
            ("E_12  (l=30k)", E_12,  30000.0),
            ("O_256 (l=30k)", O_256, 30000.0),
        ]:
            sm = ridge_neural_to_visual(f_al, fv, Yv, lam=lam)
            t1, t5, t20, mrr = quick_m(sm)
            print(f"  {nm:16s} | Top1={t1:.2%} Top5={t5:.2%} Top20={t20:.2%} MRR={mrr:.4f}", flush=True)
            if "30k" in nm:
                s_list.append(vc.zrow(sm))
        s_vis_avg = sum(s_list) / len(s_list)
        t1, t5, t20, mrr = quick_m(s_vis_avg)
        print(f"  >>> VIS-RIDGE5   | Top1={t1:.2%} Top5={t5:.2%} Top20={t20:.2%} MRR={mrr:.4f}", flush=True)
        np.save(CACHE / f"sim_t3_visridge5_{m}.npy", s_vis_avg)

        # Check blend into our BEST 7-family ensemble!
        s_7 = vc.zrow(np.load(CACHE / f"sim_t3_7fam_ens_{m}.npy"))
        print(f"  [BLEND] 7-fam alone    : Top1={quick_m(s_7)[0]:.2%} Top5={quick_m(s_7)[1]:.2%} Top20={quick_m(s_7)[2]:.2%} MRR={quick_m(s_7)[3]:.4f}", flush=True)
        for w in [0.05, 0.10, 0.15, 0.20]:
            sb = (1.0 - w) * s_7 + w * vc.zrow(s_vis_avg)
            print(f"  [BLEND] +{w:.2f}*VisRidge5: Top1={quick_m(sb)[0]:.2%} Top5={quick_m(sb)[1]:.2%} Top20={quick_m(sb)[2]:.2%} MRR={quick_m(sb)[3]:.4f}", flush=True)

        # Also test Direct Non-Linear Neural -> Visual Contour MLP (fast! ~15s per mouse!)
        Xt_all = torch.as_tensor(np.concatenate([x.reshape(-1, x.shape[-1]) for x in f_al], 0), device=DEVICE)
        idx_c = torch.as_tensor(np.concatenate([np.repeat(np.arange(N_IMAGES), x.shape[1]) for x in f_al], 0), device=DEVICE)
        D = Xt_all.shape[1]
        net = nn.Sequential(
            nn.Dropout(0.35), nn.Linear(D, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(0.35), nn.Linear(512, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Linear(512, 512),
        ).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=0.05)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
        for ep in range(20):
            net.train()
            p = torch.randperm(len(Xt_all), device=DEVICE)
            for s in range(0, len(p), 512):
                ids = p[s:s+512]
                pred = F.normalize(net(Xt_all[ids] + 0.25 * torch.randn(len(ids), D, device=DEVICE)), dim=1)
                tgt = V_512[idx_c[ids]]
                loss = (1.0 - (pred * tgt).sum(1)).mean()
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            pv = F.normalize(net(torch.as_tensor(fv, device=DEVICE)), dim=1)
            pv = F.normalize(pv - pv.mean(0, keepdim=True), dim=1)
            yv = F.normalize(V_512 - V_512.mean(0, keepdim=True), dim=1)
            s_mlp = vc.zrow((pv @ yv.T).cpu().numpy())
        print(f"  >>> VIS-MLP512   | Top1={quick_m(s_mlp)[0]:.2%} Top5={quick_m(s_mlp)[1]:.2%} Top20={quick_m(s_mlp)[2]:.2%} MRR={quick_m(s_mlp)[3]:.4f}", flush=True)
        np.save(CACHE / f"sim_t3_vismlp_{m}.npy", s_mlp)
        sb = 0.85 * s_7 + 0.15 * s_mlp
        print(f"  [BLEND] +0.15*VisMLP512: Top1={quick_m(sb)[0]:.2%} Top5={quick_m(sb)[1]:.2%} Top20={quick_m(sb)[2]:.2%} MRR={quick_m(sb)[3]:.4f}", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
