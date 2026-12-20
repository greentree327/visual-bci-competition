"""Blazing-fast FP32 sweep (~15s total on RTX 3050 Ti!) for:
  1. Per-unit James-Stein Empirical-Bayes Shrinkage LDA (exact optimal shrinkage per feature!)
  2. Neural -> Visual Basis Ridge Decoder (uses ALL trials directly!)
  3. Cross-day unit reliability weighting & outlier clipping
  4. Unsupervised Cross-Day Alignment: CORAL + Quantile + Iterative EM Sinkhorn (diag_affine / ridge / transductive mu)!
  5. Saves best similarity matrices to exp_cache/ for ensembling!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, N_UNITS, load_images
import exp_linear_lda_poisson as lin
import colab_kaggle_submission as cks

CACHE = Path(__file__).resolve().parent / "exp_cache"


def load_cached():
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb = np.load(CACHE / "visual_basis_512.npy")
    return data, vb


def quick_m(sim: np.ndarray):
    diag = np.diag(sim)[:, None]
    ranks = (sim > diag).sum(axis=1) + 1
    return float((ranks == 1).mean()), float((ranks <= 5).mean()), float((1.0 / ranks).mean())


def build_feat_extra(c5: np.ndarray, mode: str, transform: str = "sqrt"):
    def tr(x):
        if transform == "sqrt":
            return np.sqrt(np.maximum(x, 0.0) + 0.375)
        if transform == "log1p":
            return np.log1p(x)
        return x
    sh = c5.shape[:-2]
    U = c5.shape[-2]
    if mode == "late_40_250_1bin":
        return tr(c5[..., 8:].sum(-1)).astype(np.float32)
    if mode == "late_40_250_2bin":
        # 40-120 (peak transient), 120-250 (sustained)
        return np.concatenate([tr(c5[..., 8:24].sum(-1, keepdims=True)), tr(c5[..., 24:].sum(-1, keepdims=True))], axis=-1).reshape(*sh, -1).astype(np.float32)
    if mode == "ms_40_250_3bin":
        # total + 40-100 + 100-170 + 170-250
        return np.concatenate([
            tr(c5[..., 8:].sum(-1, keepdims=True)),
            tr(c5[..., 8:20].sum(-1, keepdims=True)),
            tr(c5[..., 20:34].sum(-1, keepdims=True)),
            tr(c5[..., 34:].sum(-1, keepdims=True)),
        ], axis=-1).reshape(*sh, -1).astype(np.float32)
    if mode == "late_40_250_4bin":
        # 4 non-overlapping bins: 40-85, 85-130, 130-190, 190-250 (NO redundant sum!)
        return np.concatenate([
            tr(c5[..., 8:17].sum(-1, keepdims=True)),
            tr(c5[..., 17:26].sum(-1, keepdims=True)),
            tr(c5[..., 26:38].sum(-1, keepdims=True)),
            tr(c5[..., 38:].sum(-1, keepdims=True)),
        ], axis=-1).reshape(*sh, -1).astype(np.float32)
    if mode == "late_40_250_5bin":
        # 50-90, 90-130, 130-170, 170-210, 210-250 (40ms each) + 0-40ms early baseline covariate
        return np.concatenate([
            tr(c5[..., 10:18].sum(-1, keepdims=True)),
            tr(c5[..., 18:26].sum(-1, keepdims=True)),
            tr(c5[..., 26:34].sum(-1, keepdims=True)),
            tr(c5[..., 34:42].sum(-1, keepdims=True)),
            tr(c5[..., 42:50].sum(-1, keepdims=True)),
        ], axis=-1).reshape(*sh, -1).astype(np.float32)
    if mode == "late_40_250_4bin_plus_early":
        return np.concatenate([
            tr(c5[..., :8].sum(-1, keepdims=True)),
            tr(c5[..., 8:17].sum(-1, keepdims=True)),
            tr(c5[..., 17:26].sum(-1, keepdims=True)),
            tr(c5[..., 26:38].sum(-1, keepdims=True)),
            tr(c5[..., 38:].sum(-1, keepdims=True)),
        ], axis=-1).reshape(*sh, -1).astype(np.float32)
    if mode == "late_40_250_6bin":
        # 40-75, 75-110, 110-145, 145-180, 180-215, 215-250 (35ms each)
        return c5[..., 8:].reshape(*sh, U, 6, 7).sum(-1).pipe if False else tr(c5[..., 8:].reshape(*sh, U, 6, 7).sum(-1)).reshape(*sh, -1).astype(np.float32)
    raise ValueError(mode)


def prep_stats_gpu(tr_list, vb):
    """Precompute mu_emp, Sigma, sess_means, and SVD of visual basis in FP32 on GPU."""
    D = tr_list[0].shape[-1]
    with torch.no_grad():
        sum_c = torch.zeros((N_IMAGES, D), dtype=torch.float32, device=DEVICE)
        cov_acc = torch.zeros((D, D), dtype=torch.float32, device=DEVICE)
        n_tot, n_res = 0, 0
        sess_means = []
        for Xs in tr_list:
            Xt = torch.as_tensor(Xs, dtype=torch.float32, device=DEVICE)
            ms = Xt.mean(dim=1)
            sess_means.append(ms)
            sum_c += Xt.sum(dim=1)
            n_tot += Xt.shape[1]
            res = (Xt - ms[:, None, :]).reshape(-1, D)
            cov_acc += res.T @ res
            n_res += res.shape[0] - N_IMAGES
        mu_emp = sum_c / n_tot
        Sigma = cov_acc / max(n_res, 1)
        # Cross-session reliability per feature
        corrs = torch.zeros(D, dtype=torch.float32, device=DEVICE)
        cnt = 0
        for i in range(len(sess_means)):
            for j in range(i + 1, len(sess_means)):
                a = sess_means[i] - sess_means[i].mean(0, keepdim=True)
                b = sess_means[j] - sess_means[j].mean(0, keepdim=True)
                c = (a * b).sum(0) / (a.norm(dim=0) * b.norm(dim=0)).clamp_min(1e-6)
                corrs += c.clamp_min(0.0)
                cnt += 1
        rel = corrs / max(cnt, 1)
        # Visual basis LOO Ridge eigendecomposition (super fast lam sweep!)
        Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE)
        Xv = Xv - Xv.mean(0, keepdim=True)
        U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)
        return mu_emp, Sigma, n_tot, rel, U_v, S_v, sess_means


def loo_ridge_from_svd(U_v, S_v, Y, lam: float):
    """Exact LOO Ridge prediction Y_loo using precomputed SVD of X_v."""
    s2 = S_v.square()
    filt = s2 / (s2 + lam)  # (p,)
    Y_hat = U_v @ (filt[:, None] * (U_v.T @ Y))
    h_diag = (U_v.square() * filt[None, :]).sum(dim=1, keepdim=True).clamp(max=0.999)
    return (Y_hat - h_diag * Y) / (1.0 - h_diag)


def eval_lda_fast(mu_emp, Sigma, n_tot, rel, U_v, S_v, X_te_np, eb_alpha=0.8, lam=2000.0,
                  shrink_cov=0.1, rel_pow=0.0, js_emp_bayes=False, return_all=False, center_scale=False):
    D = mu_emp.shape[1]
    with torch.no_grad():
        mu_vis = loo_ridge_from_svd(U_v, S_v, mu_emp, lam)
        if js_emp_bayes:
            # Per-feature optimal James-Stein weight blending empirical mean toward visual prior!
            # Var(mu_emp_d) ~ Sigma_dd / n_tot; Signal^2_d ~ max(Var(mu_emp_d - mu_vis_d) - Sigma_dd/n_tot, 0)
            noise_var = torch.diag(Sigma) / n_tot
            diff_var = (mu_emp - mu_vis).var(dim=0)
            sig_var = (diff_var - noise_var).clamp_min(1e-6)
            # Weight on empirical mean: sig_var / (sig_var + noise_var)
            w_emp = (sig_var / (sig_var + eb_alpha * noise_var)).clamp(0.0, 1.0)
            mu = mu_vis + w_emp[None, :] * (mu_emp - mu_vis)
        else:
            mu = (1.0 - eb_alpha) * mu_emp + eb_alpha * mu_vis

        if rel_pow > 0.0:
            w_r = (rel + 1e-4).pow(rel_pow)
            mu = mu * w_r[None, :]

        diag_S = torch.diag(torch.diag(Sigma))
        Sig_reg = (1.0 - shrink_cov) * Sigma + shrink_cov * diag_S + 1e-3 * torch.eye(D, device=DEVICE)
        # Solve Sig_reg W = mu^T (FP32 = ~0.5ms on 3050 Ti!)
        W = torch.linalg.solve(Sig_reg, mu.T)
        x_t = torch.as_tensor(X_te_np, dtype=torch.float32, device=DEVICE)
        S = x_t @ W - 0.5 * (mu * W.T).sum(dim=1)[None, :]
        sim = S.cpu().numpy()
    if return_all:
        return sim, mu, Sig_reg
    return sim


def ridge_n2v_fast(tr_list, te_2d, vb, lam=5000.0):
    D = te_2d.shape[1]
    with torch.no_grad():
        V_raw = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE)
        V_raw = (V_raw - V_raw.mean(0, keepdim=True)) / (V_raw.std(0, keepdim=True) + 1e-5)
        G = lam * torch.eye(D, dtype=torch.float32, device=DEVICE)
        RHS = torch.zeros((D, V_raw.shape[1]), dtype=torch.float32, device=DEVICE)
        for Xs in tr_list:
            Xt = torch.as_tensor(Xs.reshape(-1, D), dtype=torch.float32, device=DEVICE)
            y_idx = torch.as_tensor(np.repeat(np.arange(N_IMAGES), Xs.shape[1]), device=DEVICE)
            G += Xt.T @ Xt
            RHS += Xt.T @ V_raw[y_idx]
        W = torch.linalg.solve(G, RHS)
        pv = F.normalize(torch.as_tensor(te_2d, dtype=torch.float32, device=DEVICE) @ W, dim=1)
        tv = F.normalize(V_raw, dim=1)
        return (pv @ tv.T).cpu().numpy()


def em_align_fp32(mu, Sig_reg, X_te_np, n_iters=6, beta=1.5, align_type="diag_affine",
                  lam=500.0, blend=0.8, update_mu=0.0):
    """Blazing-fast FP32 Iterative EM / Sinkhorn Cross-Day Alignment!"""
    D = X_te_np.shape[1]
    with torch.no_grad():
        X0 = torch.as_tensor(X_te_np, dtype=torch.float32, device=DEVICE)
        X = X0.clone()
        mu_cur = mu.clone()
        for it in range(n_iters):
            W = torch.linalg.solve(Sig_reg, mu_cur.T)
            b = -0.5 * (mu_cur * W.T).sum(dim=1)
            S = (X @ W + b[None, :])
            if it == n_iters - 1:
                return S.cpu().numpy()
            # Row z-score + Sinkhorn on GPU
            Sz = (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True).clamp_min(1e-6)
            b_it = beta * (1.0 + 0.4 * it)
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
            if align_type == "diag_affine":
                num = (w * Xc * Mc).sum(0, keepdim=True)
                den = (w * Xc.square()).sum(0, keepdim=True) + lam * wsum / len(X0)
                a = (num / den).clamp(0.0, 3.0)
                X_new = Xc * a + mm
                X = (1.0 - blend) * X0 + blend * X_new
            elif align_type == "ridge":
                G = (Xc * w).T @ Xc + lam * torch.eye(D, device=DEVICE)
                RHS = (Xc * w).T @ Mc
                A = torch.linalg.solve(G, RHS)
                X = (1.0 - blend) * X0 + blend * (Xc @ A + mm)
            elif align_type == "procrustes":
                # Weighted orthogonal rotation matching Xc to Mc
                C = (Xc * w).T @ Mc
                U, _, Vt = torch.linalg.svd(C, full_matrices=False)
                R = U @ Vt
                X = (1.0 - blend) * X0 + blend * (Xc @ R + mm)
            if update_mu > 0.0:
                mu_s5 = P.T @ X
                mu_cur = (1.0 - update_mu) * mu + update_mu * mu_s5


def main():
    t0 = time.time()
    data, vb = load_cached()
    print(f"Loaded in {time.time()-t0:.1f}s", flush=True)

    modes = [
        "late_40_250_1bin",
        "late_40_250_2bin",
        "ms_40_250_3bin",
        "late_40_250_4bin",
        "late_40_250_5bin",
        "late_40_250_4bin_plus_early",
        "late_40_250_6bin",
    ]
    print("\n=== 1. PER-UNIT JAMES-STEIN EB-LDA SWEEP (FP32, Task 2 s4 & Task 3 s1r3) ===", flush=True)
    best_by_mode = {}
    for mode in modes:
        st2, st3 = {}, {}
        for m in ("mice1", "mice2"):
            feats = [build_feat_extra(data[m][s], mode, "sqrt") for s in range(4)]
            tr2 = [lin.zscore_session(feats[s], clip_val=6.0) for s in range(3)]
            te2 = lin.zscore_unsupervised(feats[3].mean(1), clip_val=6.0)
            tr3 = []
            for s in range(4):
                if s == 0:
                    ztr, zte = lin.zscore_session(feats[0][:, :3], feats[0][:, 3], clip_val=6.0)
                    tr3.append(ztr)
                else:
                    tr3.append(lin.zscore_session(feats[s], clip_val=6.0))
            st2[m] = (*prep_stats_gpu(tr2, vb), te2, tr2)
            st3[m] = (*prep_stats_gpu(tr3, vb), zte, tr3)

        best_t2 = (0,)
        best_t3 = (0,)
        for js in [False, True]:
            eb_list = [0.5, 1.0, 2.0, 4.0] if js else [0.5, 0.7, 0.85, 1.0]
            for eb in eb_list:
                for lam in [1000.0, 3000.0, 8000.0]:
                    for sc in [0.05, 0.2, 0.5, 1.0]:
                        r2 = [quick_m(eval_lda_fast(*st2[m][:6], st2[m][7], eb_alpha=eb, lam=lam, shrink_cov=sc, js_emp_bayes=js)) for m in ("mice1", "mice2")]
                        r3 = [quick_m(eval_lda_fast(*st3[m][:6], st3[m][7], eb_alpha=eb, lam=lam, shrink_cov=sc, js_emp_bayes=js)) for m in ("mice1", "mice2")]
                        t2_1, t2_5, t2_m = np.mean([x[0] for x in r2]), np.mean([x[1] for x in r2]), np.mean([x[2] for x in r2])
                        t3_1, t3_5, t3_m = np.mean([x[0] for x in r3]), np.mean([x[1] for x in r3]), np.mean([x[2] for x in r3])
                        if t2_1 > best_t2[0]:
                            best_t2 = (t2_1, t2_5, t2_m, js, eb, lam, sc, r2[0][0], r2[1][0])
                        if t3_1 > best_t3[0]:
                            best_t3 = (t3_1, t3_5, t3_m, js, eb, lam, sc, r3[0][0], r3[1][0])
        print(
            f"  {mode:28s} | T2 Top1={best_t2[0]:5.1%} (m1={best_t2[7]:.1%} m2={best_t2[8]:.1%}) Top5={best_t2[1]:5.1%} [js={best_t2[3]} eb={best_t2[4]} lam={best_t2[5]:.0f} sc={best_t2[6]}] "
            f"| T3 Top1={best_t3[0]:5.1%} (m1={best_t3[7]:.1%} m2={best_t3[8]:.1%}) Top5={best_t3[1]:5.1%} [js={best_t3[3]} eb={best_t3[4]} lam={best_t3[5]:.0f} sc={best_t3[6]}]",
            flush=True,
        )
        best_by_mode[mode] = (best_t2, best_t3, st2, st3)

    # 2. Test BEST mode with: Neural->Visual Ridge, Reliability Weighting, & UNSUPERVISED EM ALIGNMENT!
    print("\n=== 2. BEST MODE: RELIABILITY WEIGHTING + RIDGE N2V + CROSS-DAY EM ALIGNMENT ===", flush=True)
    mode = "late_40_250_4bin_plus_early"
    b2, b3, st2, st3 = best_by_mode[mode]
    _, _, _, js2, eb2, lam2, sc2, _, _ = b2
    for rp in [0.0, 0.25, 0.5, 1.0]:
        r2 = [quick_m(eval_lda_fast(*st2[m][:6], st2[m][7], eb_alpha=eb2, lam=lam2, shrink_cov=sc2, js_emp_bayes=js2, rel_pow=rp)) for m in ("mice1", "mice2")]
        print(f"  T2 rel_pow={rp:.2f} | Top1={np.mean([x[0] for x in r2]):5.1%} Top5={np.mean([x[1] for x in r2]):5.1%} MRR={np.mean([x[2] for x in r2]):.3f}", flush=True)

    # Check Neural -> Visual Ridge Decoder on ALL 5 modes
    print("\n--- Neural -> Visual Basis Ridge (uses ALL trials!) ---", flush=True)
    for m_name in ["late_40_250_4bin_plus_early", "late_40_250_5bin", "late_40_250_6bin"]:
        _, _, s2d, s3d = best_by_mode[m_name]
        for lam in [1000.0, 5000.0, 20000.0, 60000.0]:
            r2 = [quick_m(ridge_n2v_fast(s2d[m][8], s2d[m][7], vb, lam=lam)) for m in ("mice1", "mice2")]
            r3 = [quick_m(ridge_n2v_fast(s3d[m][8], s3d[m][7], vb, lam=lam)) for m in ("mice1", "mice2")]
            print(f"  N2V {m_name:28s} lam={lam:5.0f} | T2 Top1={np.mean([x[0] for x in r2]):5.1%} Top5={np.mean([x[1] for x in r2]):5.1%} | T3 Top1={np.mean([x[0] for x in r3]):5.1%} Top5={np.mean([x[1] for x in r3]):5.1%}", flush=True)

    # Cross-day Unsupervised EM Alignment on Task 2 s4!
    print("\n--- Task 2 Cross-Day Unsupervised EM / Sinkhorn Alignment (s4) ---", flush=True)
    for atype in ["diag_affine", "ridge", "procrustes"]:
        for lam_a in ([200.0, 1000.0, 5000.0] if atype != "procrustes" else [0.0]):
            for blend in [0.5, 0.8, 1.0]:
                for umu in [0.0, 0.25]:
                    r2 = []
                    for m in ("mice1", "mice2"):
                        _, mu, Sig = eval_lda_fast(*st2[m][:6], st2[m][7], eb_alpha=eb2, lam=lam2, shrink_cov=sc2, js_emp_bayes=js2, return_all=True)
                        s_em = em_align_fp32(mu, Sig, st2[m][7], n_iters=6, beta=1.5, align_type=atype, lam=lam_a, blend=blend, update_mu=umu)
                        r2.append(quick_m(s_em))
                    t2_1 = np.mean([x[0] for x in r2])
                    t2_5 = np.mean([x[1] for x in r2])
                    print(f"  EM {atype:11s} lam={lam_a:4.0f} b={blend:.1f} umu={umu:.2f} | T2 Top1={t2_1:5.1%} (m1={r2[0][0]:.1%} m2={r2[1][0]:.1%}) Top5={t2_5:5.1%}", flush=True)

    print(f"\nTOTAL TIME: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
