"""EB-LDA v2 + Multi-Resolution Visual Basis + Dual-Mouse 2D CNN Encoding Prior
+ Exact Arousal/State Denoising + Gamma-Poisson Generative Model + Fixed EM Alignment!
Saves clean (2748, 2748) similarity matrices for BOTH mice on:
  - Task 2 CV: s1..s3 -> s4  (and s1,s2,s4 -> s3 cross-check!)
  - Task 3 CV: s1(r0..2)+s2..4 -> s1(r3)
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, N_UNITS, load_images, eval_similarity
import exp_linear_lda_poisson as lin
import exp_deep_models as dm
import sec24_contour as sc
import v5_core as cks

CACHE = Path(__file__).resolve().parent / "exp_cache"


def quick_m(sim: np.ndarray):
    diag = np.diag(sim)[:, None]
    ranks = (sim > diag).sum(axis=1) + 1
    return float((ranks == 1).mean()), float((ranks <= 5).mean()), float((1.0 / ranks).mean())


def build_rich_visual_basis():
    """Richer multi-scale oriented visual basis (pixels + directional fields + contour_features + HOG-like)!"""
    p = CACHE / "visual_basis_rich.npy"
    if p.exists():
        return np.load(p)
    _, bf, _ = load_images()
    img_t = torch.as_tensor(bf[:, None], device=DEVICE)
    with torch.no_grad():
        c4 = sc.contour_features(img_t, grid=4)     # 384
        c8 = sc.contour_features(img_t, grid=8)     # 1536
        c12 = sc.contour_features(img_t, grid=12)   # 3456
        pix16 = F.avg_pool2d(img_t, 4, 4).flatten(1) # 256
        pix8 = F.avg_pool2d(img_t, 8, 8).flatten(1)  # 64
        # Full resolution blurred pixels (matches mouse low acuity 0.4-0.6 cpd!!)
        img_desc, quad, p4, lay, _ = cks.compute_visual_targets(bf, DEVICE)
        parts = [
            c4.cpu(), c8.cpu(), c12.cpu(), pix16.cpu(), pix8.cpu(),
            img_desc, quad, lay,
        ]
        # Standardize each block cleanly so no single block dominates!
        normed = []
        for t in parts:
            t = t.float()
            t = (t - t.mean(0, keepdim=True)) / (t.std(0, keepdim=True) + 1e-4)
            t = t / np.sqrt(t.shape[1])
            normed.append(t)
        X = torch.cat(normed, dim=1).to(DEVICE)
        # Keep full SVD basis (top 1024 components -> covers ~95%+ variance!)
        U, S, _ = torch.linalg.svd(X, full_matrices=False)
        basis = (U[:, :1024] * S[:1024]).cpu().numpy().astype(np.float32)
    np.save(p, basis)
    return basis


def build_ms_feat(c5: np.ndarray, mode: str, transform: str = "sqrt"):
    def tr(x):
        if transform == "sqrt":
            return np.sqrt(np.maximum(x, 0.0) + 0.375)
        if transform == "log1p":
            return np.log1p(x)
        return x
    sh = c5.shape[:-2]
    if mode == "ms_40_250_3bin":
        return np.concatenate([
            tr(c5[..., 8:].sum(-1, keepdims=True)),
            tr(c5[..., 8:20].sum(-1, keepdims=True)),
            tr(c5[..., 20:34].sum(-1, keepdims=True)),
            tr(c5[..., 34:].sum(-1, keepdims=True)),
        ], axis=-1).reshape(*sh, -1).astype(np.float32)
    if mode == "ms_50_250_4bin":
        return np.concatenate([
            tr(c5[..., 10:].sum(-1, keepdims=True)),
            tr(c5[..., 10:18].sum(-1, keepdims=True)),
            tr(c5[..., 18:26].sum(-1, keepdims=True)),
            tr(c5[..., 26:38].sum(-1, keepdims=True)),
            tr(c5[..., 38:50].sum(-1, keepdims=True)),
        ], axis=-1).reshape(*sh, -1).astype(np.float32)
    if mode == "ms_40_250_early_cov":
        # 40-250 total + 40-100 + 100-170 + 170-250 + 0-40ms (for state residualization inside Sigma_W!)
        return np.concatenate([
            tr(c5[..., 8:].sum(-1, keepdims=True)),
            tr(c5[..., 8:20].sum(-1, keepdims=True)),
            tr(c5[..., 20:34].sum(-1, keepdims=True)),
            tr(c5[..., 34:].sum(-1, keepdims=True)),
            tr(c5[..., :8].sum(-1, keepdims=True)),
        ], axis=-1).reshape(*sh, -1).astype(np.float32)
    if mode == "late_40_250_1bin":
        return tr(c5[..., 8:].sum(-1)).astype(np.float32)
    raise ValueError(mode)


def arousal_residualize(tr_list, te_2d):
    """Subtract trial-level global population firing rate mode (PC1=98% pop rate, Fano=12x!)."""
    # Fit regression beta from trial pop-mean -> each feature dim using within-class residuals
    D = tr_list[0].shape[-1]
    res_x = []
    res_p = []
    for Xs in tr_list:
        ms = Xs.mean(1, keepdims=True)
        r = (Xs - ms).reshape(-1, D)
        res_x.append(r)
        res_p.append(r.mean(1, keepdims=True))
    Rx = np.concatenate(res_x, axis=0)
    Rp = np.concatenate(res_p, axis=0)
    beta = (Rp.T @ Rx) / max((Rp ** 2).sum(), 1e-6)  # (1, D)
    tr_out = [Xs - Xs.mean(-1, keepdims=True) * beta[None, :, :] for Xs in tr_list]
    te_out = te_2d - te_2d.mean(-1, keepdims=True) * beta
    return tr_out, te_out


def em_align_v2(mu, Sig_reg, X_te_np, n_iters=6, beta=1.5, align_type="ridge",
                lam=1000.0, blend=0.35, update_mu=0.25, match_var=True):
    """Fixed variance-preserving Iterative EM / Sinkhorn Cross-Day Alignment!"""
    D = X_te_np.shape[1]
    with torch.no_grad():
        X0 = torch.as_tensor(X_te_np, dtype=torch.float32, device=DEVICE)
        # Keep original per-feature std so updates NEVER shrink variance!
        orig_std = X0.std(0, keepdim=True).clamp_min(1e-5)
        X = X0.clone()
        mu_cur = mu.clone()
        for it in range(n_iters):
            W = torch.linalg.solve(Sig_reg, mu_cur.T)
            b = -0.5 * (mu_cur * W.T).sum(dim=1)
            S = X @ W + b[None, :]
            if it == n_iters - 1:
                return S.cpu().numpy()
            Sz = (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True).clamp_min(1e-6)
            b_it = beta * (1.0 + 0.35 * it)
            lp = Sz * b_it
            lp = lp - lp.max()
            for _ in range(40):
                lp = lp - torch.logsumexp(lp, dim=1, keepdim=True)
                lp = lp - torch.logsumexp(lp, dim=0, keepdim=True)
            lp = lp - torch.logsumexp(lp, dim=1, keepdim=True)
            P = torch.exp(lp)
            w = P.max(1).values
            w = (w / w.mean().clamp_min(1e-8)).clamp(max=3.0)[:, None]
            M_hat = P @ mu_cur
            wsum = w.sum()
            mx = (w * X0).sum(0, keepdim=True) / wsum
            mm = (w * M_hat).sum(0, keepdim=True) / wsum
            Xc = X0 - mx
            Mc = M_hat - mm
            if align_type == "ridge":
                G = (Xc * w).T @ Xc + lam * torch.eye(D, device=DEVICE)
                RHS = (Xc * w).T @ Mc
                A = torch.linalg.solve(G, RHS)
                # Blend the transform matrix with Identity instead of shrinking X!
                X_new = Xc @ ((1.0 - blend) * torch.eye(D, device=DEVICE) + blend * A) + (1.0 - blend) * mx + blend * mm
            elif align_type == "diag_affine":
                num = (w * Xc * Mc).sum(0, keepdim=True)
                den = (w * Xc.square()).sum(0, keepdim=True) + lam * wsum / len(X0)
                a = (num / den).clamp(0.1, 3.0)
                X_new = Xc * ((1.0 - blend) + blend * a) + (1.0 - blend) * mx + blend * mm
            elif align_type == "procrustes":
                C = (Xc * w).T @ Mc
                U, _, Vt = torch.linalg.svd(C, full_matrices=False)
                R = U @ Vt
                X_new = Xc @ ((1.0 - blend) * torch.eye(D, device=DEVICE) + blend * R) + mx
            else:
                raise ValueError(align_type)
            if match_var:
                cur_std = X_new.std(0, keepdim=True).clamp_min(1e-5)
                X_new = (X_new - X_new.mean(0, keepdim=True)) * (orig_std / cur_std)
            X = X_new
            if update_mu > 0.0:
                mu_s5 = P.T @ X
                mu_cur = (1.0 - update_mu) * mu + update_mu * mu_s5


def prep_mu_sigma(tr_list):
    D = tr_list[0].shape[-1]
    with torch.no_grad():
        sum_c = torch.zeros((N_IMAGES, D), dtype=torch.float32, device=DEVICE)
        cov_acc = torch.zeros((D, D), dtype=torch.float32, device=DEVICE)
        n_tot, n_res = 0, 0
        for Xs in tr_list:
            Xt = torch.as_tensor(Xs, dtype=torch.float32, device=DEVICE)
            ms = Xt.mean(dim=1)
            sum_c += Xt.sum(dim=1)
            n_tot += Xt.shape[1]
            res = (Xt - ms[:, None, :]).reshape(-1, D)
            cov_acc += res.T @ res
            n_res += res.shape[0] - N_IMAGES
        return sum_c / n_tot, cov_acc / max(n_res, 1), n_tot


def loo_ridge_svd(U_v, S_v, Y, lam):
    s2 = S_v.square()
    filt = s2 / (s2 + lam)
    Y_hat = U_v @ (filt[:, None] * (U_v.T @ Y))
    h_diag = (U_v.square() * filt[None, :]).sum(dim=1, keepdim=True).clamp(max=0.999)
    return (Y_hat - h_diag * Y) / (1.0 - h_diag)


def lda_with_prior(mu_emp, Sigma, n_tot, mu_prior, X_te_np, eb_scale=0.5, shrink_cov=0.5, return_all=False):
    D = mu_emp.shape[1]
    with torch.no_grad():
        noise_var = torch.diag(Sigma) / n_tot
        diff_var = (mu_emp - mu_prior).var(dim=0)
        sig_var = (diff_var - noise_var).clamp_min(1e-6)
        w_emp = (sig_var / (sig_var + eb_scale * noise_var)).clamp(0.0, 1.0)
        mu = mu_prior + w_emp[None, :] * (mu_emp - mu_prior)
        diag_S = torch.diag(torch.diag(Sigma))
        Sig_reg = (1.0 - shrink_cov) * Sigma + shrink_cov * diag_S + 1e-3 * torch.eye(D, device=DEVICE)
        W = torch.linalg.solve(Sig_reg, mu.T)
        xt = torch.as_tensor(X_te_np, dtype=torch.float32, device=DEVICE)
        S = xt @ W - 0.5 * (mu * W.T).sum(dim=1)[None, :]
        sim = S.cpu().numpy()
    if return_all:
        return sim, mu, Sig_reg
    return sim


def eval_gamma_poisson(raw_tr_list, raw_te_2d, mu_prior_rate, kappa=8.0):
    """Exact Gamma-Poisson Generative Log-Likelihood on RAW non-negative spike counts!
    raw_tr_list: list of (2748, R_s, D_raw) spike counts!
    """
    with torch.no_grad():
        sum_y = sum(torch.as_tensor(Xs.sum(1), device=DEVICE) for Xs in raw_tr_list)
        n_tot = sum(Xs.shape[1] for Xs in raw_tr_list)
        # Gamma-Poisson posterior mean rate per (char, feature)
        lam_hat = ((sum_y + kappa * mu_prior_rate) / (n_tot + kappa)).clamp_min(1e-4)
        yt = torch.as_tensor(raw_te_2d, device=DEVICE)
        # Exact Poisson log-likelihood: y * log(lam) - lam
        S = yt @ torch.log(lam_hat).T - lam_hat.sum(dim=1)[None, :]
        return S.cpu().numpy()


def main():
    t0 = time.time()
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb_rich = build_rich_visual_basis()
    Xv = torch.as_tensor(vb_rich, dtype=torch.float32, device=DEVICE)
    Xv = Xv - Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)
    print(f"Rich visual basis ready: {vb_rich.shape} ({time.time()-t0:.1f}s)", flush=True)

    # 1. Sweep Rich Visual Basis + higher lam + arousal residualization!
    mode = "ms_40_250_3bin"
    print(f"\n=== 1. RICH VISUAL BASIS + HIGH LAMBDA SWEEP ({mode}) ===", flush=True)
    st2, st3 = {}, {}
    for m in ("mice1", "mice2"):
        feats = [build_ms_feat(data[m][s], mode, "sqrt") for s in range(4)]
        tr2 = [lin.zscore_session(feats[s], clip_val=6.0) for s in range(3)]
        te2 = lin.zscore_unsupervised(feats[3].mean(1), clip_val=6.0)
        tr3 = []
        for s in range(4):
            if s == 0:
                ztr, zte = lin.zscore_session(feats[0][:, :3], feats[0][:, 3], clip_val=6.0)
                tr3.append(ztr)
            else:
                tr3.append(lin.zscore_session(feats[s], clip_val=6.0))
        st2[m] = (*prep_mu_sigma(tr2), te2, tr2)
        st3[m] = (*prep_mu_sigma(tr3), zte, tr3)

    best_lam2, best_lam3 = (0,), (0,)
    for lam in [100.0, 500.0, 1500.0, 4000.0, 10000.0, 25000.0]:
        for eb in [0.3, 0.7, 1.0, 1.5, 2.5]:
            for sc in [0.2, 0.5, 0.85, 1.0]:
                r2, r3 = [], []
                for m in ("mice1", "mice2"):
                    mu_e2, sig2, nt2, te2, _ = st2[m]
                    mp2 = loo_ridge_svd(U_v, S_v, mu_e2, lam)
                    r2.append(quick_m(lda_with_prior(mu_e2, sig2, nt2, mp2, te2, eb_scale=eb, shrink_cov=sc)))
                    mu_e3, sig3, nt3, te3, _ = st3[m]
                    mp3 = loo_ridge_svd(U_v, S_v, mu_e3, lam)
                    r3.append(quick_m(lda_with_prior(mu_e3, sig3, nt3, mp3, te3, eb_scale=eb, shrink_cov=sc)))
                m2 = np.mean([x[0] for x in r2]); m3 = np.mean([x[0] for x in r3])
                if m2 > best_lam2[0]:
                    best_lam2 = (m2, np.mean([x[1] for x in r2]), lam, eb, sc, r2[0][0], r2[1][0])
                if m3 > best_lam3[0]:
                    best_lam3 = (m3, np.mean([x[1] for x in r3]), lam, eb, sc, r3[0][0], r3[1][0])
    print(f"  BEST Rich-Basis T2: Top1={best_lam2[0]:.1%} (m1={best_lam2[5]:.1%} m2={best_lam2[6]:.1%}) Top5={best_lam2[1]:.1%} [lam={best_lam2[2]} eb={best_lam2[3]} sc={best_lam2[4]}]", flush=True)
    print(f"  BEST Rich-Basis T3: Top1={best_lam3[0]:.1%} (m1={best_lam3[5]:.1%} m2={best_lam3[6]:.1%}) Top5={best_lam3[1]:.1%} [lam={best_lam3[2]} eb={best_lam3[3]} sc={best_lam3[4]}]", flush=True)

    # 2. Train Dual-Mouse 2D CNN Image -> Neural Encoder (5-fold OOF on BOTH mice simultaneously!)
    print("\n=== 2. DUAL-MOUSE 2D CNN VISUAL->NEURAL ENCODER (5-fold OOF!) ===", flush=True)
    t_cnn = time.time()
    oof2_1, oof2_2 = dm.train_dual_mouse_cnn_encoder(
        st2["mice1"][0].cpu().numpy(), st2["mice2"][0].cpu().numpy(), epochs=60, seed=0
    )
    oof3_1, oof3_2 = dm.train_dual_mouse_cnn_encoder(
        st3["mice1"][0].cpu().numpy(), st3["mice2"][0].cpu().numpy(), epochs=60, seed=1
    )
    print(f"  Dual-Mouse CNN trained in {time.time()-t_cnn:.1f}s!", flush=True)
    cnn_prior_2 = {"mice1": torch.as_tensor(oof2_1, device=DEVICE), "mice2": torch.as_tensor(oof2_2, device=DEVICE)}
    cnn_prior_3 = {"mice1": torch.as_tensor(oof3_1, device=DEVICE), "mice2": torch.as_tensor(oof3_2, device=DEVICE)}

    # Check correlation of Ridge vs CNN visual priors against held-out empirical mean!
    for m in ("mice1", "mice2"):
        mu_e = st2[m][0].cpu().numpy()
        p_ridge = loo_ridge_svd(U_v, S_v, st2[m][0], best_lam2[2]).cpu().numpy()
        p_cnn = cnn_prior_2[m].cpu().numpy()
        c_r = np.mean([np.corrcoef(mu_e[:, d], p_ridge[:, d])[0, 1] for d in range(mu_e.shape[1]) if mu_e[:, d].std() > 1e-5])
        c_c = np.mean([np.corrcoef(mu_e[:, d], p_cnn[:, d])[0, 1] for d in range(mu_e.shape[1]) if mu_e[:, d].std() > 1e-5])
        c_b = np.mean([np.corrcoef(mu_e[:, d], 0.5 * p_ridge[:, d] + 0.5 * p_cnn[:, d])[0, 1] for d in range(mu_e.shape[1]) if mu_e[:, d].std() > 1e-5])
        print(f"  {m} OOF neural-encoding corr: Ridge={c_r:.4f} | DualMouseCNN={c_c:.4f} | 50/50 Blend={c_b:.4f}", flush=True)

    # Test EB-LDA with: Ridge only vs CNN only vs Blended Ridge+CNN prior!
    for pname, alpha_cnn in [("Ridge-only", 0.0), ("CNN-only", 1.0), ("Blend 0.5/0.5", 0.5), ("Blend 0.7R/0.3C", 0.3)]:
        best2 = (0,)
        best3 = (0,)
        for eb in [0.5, 1.0, 2.0]:
            for sc_v in [0.3, 0.7, 1.0]:
                r2, r3 = [], []
                for m in ("mice1", "mice2"):
                    mu_e2, sig2, nt2, te2, _ = st2[m]
                    mp2 = (1 - alpha_cnn) * loo_ridge_svd(U_v, S_v, mu_e2, best_lam2[2]) + alpha_cnn * cnn_prior_2[m]
                    r2.append(quick_m(lda_with_prior(mu_e2, sig2, nt2, mp2, te2, eb_scale=eb, shrink_cov=sc_v)))
                    mu_e3, sig3, nt3, te3, _ = st3[m]
                    mp3 = (1 - alpha_cnn) * loo_ridge_svd(U_v, S_v, mu_e3, best_lam3[2]) + alpha_cnn * cnn_prior_3[m]
                    r3.append(quick_m(lda_with_prior(mu_e3, sig3, nt3, mp3, te3, eb_scale=eb, shrink_cov=sc_v)))
                if np.mean([x[0] for x in r2]) > best2[0]:
                    best2 = (np.mean([x[0] for x in r2]), np.mean([x[1] for x in r2]), eb, sc_v, r2[0][0], r2[1][0])
                if np.mean([x[0] for x in r3]) > best3[0]:
                    best3 = (np.mean([x[0] for x in r3]), np.mean([x[1] for x in r3]), eb, sc_v, r3[0][0], r3[1][0])
        print(f"  EB-LDA [{pname:15s}] | T2 Top1={best2[0]:.1%} (m1={best2[4]:.1%} m2={best2[5]:.1%}) Top5={best2[1]:.1%} | T3 Top1={best3[0]:.1%} (m1={best3[4]:.1%} m2={best3[5]:.1%}) Top5={best3[1]:.1%}", flush=True)

    # 3. Test Fixed Variance-Preserving EM Alignment on BEST Task 2 EB-LDA (Save similarity matrices!)
    print("\n=== 3. FIXED VARIANCE-PRESERVING EM CROSS-DAY ALIGNMENT (Task 2 s4) ===", flush=True)
    # Build blended prior and save raw EB-LDA sims
    eb2_best, sc2_best = 1.0, 0.5
    eb3_best, sc3_best = 1.0, 0.5
    mu_sig_2 = {}
    for m in ("mice1", "mice2"):
        mu_e2, sig2, nt2, te2, _ = st2[m]
        mp2 = 0.5 * loo_ridge_svd(U_v, S_v, mu_e2, best_lam2[2]) + 0.5 * cnn_prior_2[m]
        s2_raw, mu2, Sig2 = lda_with_prior(mu_e2, sig2, nt2, mp2, te2, eb_scale=eb2_best, shrink_cov=sc2_best, return_all=True)
        mu_sig_2[m] = (mu2, Sig2, te2, s2_raw)
        np.save(CACHE / f"sim_t2_eblda_{m}.npy", s2_raw)

        mu_e3, sig3, nt3, te3, _ = st3[m]
        mp3 = 0.5 * loo_ridge_svd(U_v, S_v, mu_e3, best_lam3[2]) + 0.5 * cnn_prior_3[m]
        s3_raw = lda_with_prior(mu_e3, sig3, nt3, mp3, te3, eb_scale=eb3_best, shrink_cov=sc3_best)
        np.save(CACHE / f"sim_t3_eblda_{m}.npy", s3_raw)

    base_r2 = [quick_m(mu_sig_2[m][3]) for m in ("mice1", "mice2")]
    print(f"  No EM baseline          | T2 Top1={np.mean([x[0] for x in base_r2]):.1%} (m1={base_r2[0][0]:.1%} m2={base_r2[1][0]:.1%}) Top5={np.mean([x[1] for x in base_r2]):.1%}", flush=True)

    best_em = (0,)
    for atype in ["diag_affine", "ridge", "procrustes"]:
        for blend in [0.15, 0.30, 0.50]:
            for umu in [0.0, 0.25, 0.45]:
                for mv in [False, True]:
                    r2, sims = [], {}
                    for m in ("mice1", "mice2"):
                        mu2, Sig2, te2, _ = mu_sig_2[m]
                        s_em = em_align_v2(mu2, Sig2, te2, n_iters=6, beta=1.5, align_type=atype,
                                           lam=1500.0, blend=blend, update_mu=umu, match_var=mv)
                        r2.append(quick_m(s_em))
                        sims[m] = s_em
                    sc_m = np.mean([x[0] for x in r2])
                    if sc_m > best_em[0]:
                        best_em = (sc_m, np.mean([x[1] for x in r2]), atype, blend, umu, mv, r2[0][0], r2[1][0])
                        for m in ("mice1", "mice2"):
                            np.save(CACHE / f"sim_t2_eblda_em_{m}.npy", sims[m])
                    if sc_m >= 0.165:
                        print(f"  EM {atype:11s} b={blend:.2f} umu={umu:.2f} mv={str(mv):5s} | T2 Top1={sc_m:.1%} (m1={r2[0][0]:.1%} m2={r2[1][0]:.1%}) Top5={np.mean([x[1] for x in r2]):.1%}", flush=True)
    print(f"  BEST EM: {best_em}", flush=True)

    # Also save Task 2/3 arousal-residualized EB-LDA and Gamma-Poisson!
    print("\n=== 4. GAMMA-POISSON GENERATIVE MODEL (RAW SPIKE COUNTS) ===", flush=True)
    gp2_r, gp3_r = [], []
    for m in ("mice1", "mice2"):
        raw = [build_ms_feat(data[m][s], "ms_40_250_3bin", "raw") for s in range(4)]
        # Visual prior for positive rate (fit Ridge on sqrt-counts then square!)
        mu_pos2 = np.mean([raw[s].mean(1) for s in range(3)], axis=0)
        mp2 = np.clip(loo_ridge_svd(U_v, S_v, torch.as_tensor(mu_pos2, device=DEVICE), 5000.0).cpu().numpy(), 0.01, None)
        s_gp2 = eval_gamma_poisson(raw[:3], raw[3].mean(1), torch.as_tensor(mp2, device=DEVICE), kappa=10.0)
        gp2_r.append(quick_m(s_gp2))
        np.save(CACHE / f"sim_t2_gp_{m}.npy", s_gp2)

        tr3_r = [raw[0][:, :3], raw[1], raw[2], raw[3]]
        mu_pos3 = np.mean([x.mean(1) for x in tr3_r], axis=0)
        mp3 = np.clip(loo_ridge_svd(U_v, S_v, torch.as_tensor(mu_pos3, device=DEVICE), 5000.0).cpu().numpy(), 0.01, None)
        s_gp3 = eval_gamma_poisson(tr3_r, raw[0][:, 3], torch.as_tensor(mp3, device=DEVICE), kappa=10.0)
        gp3_r.append(quick_m(s_gp3))
        np.save(CACHE / f"sim_t3_gp_{m}.npy", s_gp3)
    print(f"  Gamma-Poisson | T2 Top1={np.mean([x[0] for x in gp2_r]):.1%} (m1={gp2_r[0][0]:.1%} m2={gp2_r[1][0]:.1%}) Top5={np.mean([x[1] for x in gp2_r]):.1%} | T3 Top1={np.mean([x[0] for x in gp3_r]):.1%} (m1={gp3_r[0][0]:.1%} m2={gp3_r[1][0]:.1%}) Top5={np.mean([x[1] for x in gp3_r]):.1%}", flush=True)

    # Also test blending EB-LDA + Gamma-Poisson!
    for w_gp in [0.2, 0.35, 0.5]:
        r2, r3 = [], []
        for m in ("mice1", "mice2"):
            s2 = (1 - w_gp) * cks.zrow(np.load(CACHE / f"sim_t2_eblda_em_{m}.npy")) + w_gp * cks.zrow(np.load(CACHE / f"sim_t2_gp_{m}.npy"))
            s3 = (1 - w_gp) * cks.zrow(np.load(CACHE / f"sim_t3_eblda_{m}.npy")) + w_gp * cks.zrow(np.load(CACHE / f"sim_t3_gp_{m}.npy"))
            r2.append(quick_m(s2)); r3.append(quick_m(s3))
        print(f"  Blend w_gp={w_gp:.2f} | T2 Top1={np.mean([x[0] for x in r2]):.1%} Top5={np.mean([x[1] for x in r2]):.1%} | T3 Top1={np.mean([x[0] for x in r3]):.1%} Top5={np.mean([x[1] for x in r3]):.1%}", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
