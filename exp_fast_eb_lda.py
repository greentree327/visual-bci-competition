"""Blazing-fast cached Empirical-Bayes + Shrinkage-LDA + Encoding Model + Cross-Day EM sweep!
Caches raw 5ms arrays once (0.2s load afterwards) and runs 100+ configs in ~30 seconds!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, N_UNITS, load_images, load_mouse_train_bin, eval_similarity
import exp_linear_lda_poisson as lin
import exp_crossday_em as em
import colab_kaggle_submission as cks

CACHE = Path(__file__).resolve().parent / "exp_cache"
CACHE.mkdir(exist_ok=True)


def get_cached_data():
    out = {}
    for m in ("mice1", "mice2"):
        p = CACHE / f"{m}_train_5ms.npy"
        if p.exists():
            out[m] = np.load(p)
        else:
            arr = load_mouse_train_bin(m, bin_ms=5)
            np.save(p, arr)
            out[m] = arr
    vp = CACHE / "visual_basis_512.npy"
    if vp.exists():
        vb = np.load(vp)
    else:
        vb, _ = lin.compute_visual_basis()
        np.save(vp, vb)
    return out, vb


def quick_metrics(sim: np.ndarray):
    """Fast GPU/numpy metrics without slow Hungarian."""
    diag = np.diag(sim)[:, None]
    ranks = (sim > diag).sum(axis=1) + 1
    return float((ranks == 1).mean()), float((ranks <= 5).mean()), float((1.0 / ranks).mean()), float(ranks.mean())


def fast_lda(tr_list, te_2d, vb, shrink_cov=0.1, eb_alpha=0.8, ridge_lam=1000.0,
             use_bias=True, unit_rel_pow=0.0, ret_all=False, mode="gaussian",
             arousal_norm=False):
    """Fast GPU Shrinkage-LDA / Cosine / Ridge-Visual-Decoder with exact LOO visual prior."""
    D = te_2d.shape[1]
    with torch.no_grad():
        sum_c = torch.zeros((N_IMAGES, D), dtype=torch.float64, device=DEVICE)
        cov_acc = torch.zeros((D, D), dtype=torch.float64, device=DEVICE)
        n_tot = 0
        n_res = 0
        sess_means = []
        for Xs in tr_list:
            Xt = torch.as_tensor(Xs, dtype=torch.float64, device=DEVICE)  # (2748, R, D)
            ms = Xt.mean(dim=1)
            sess_means.append(ms)
            sum_c += Xt.sum(dim=1)
            n_tot += Xt.shape[1]
            res = (Xt - ms[:, None, :]).reshape(-1, D)
            cov_acc += res.T @ res
            n_res += res.shape[0] - N_IMAGES

        mu_emp = sum_c / n_tot
        # Pure LOO Ridge visual encoder Image -> Neural
        X_v = torch.as_tensor(vb, dtype=torch.float64, device=DEVICE)
        X_v = X_v - X_v.mean(0, keepdim=True)
        p = X_v.shape[1]
        A = X_v.T @ X_v + ridge_lam * torch.eye(p, dtype=torch.float64, device=DEVICE)
        W_enc = torch.linalg.solve(A, X_v.T @ mu_emp)
        Y_hat = X_v @ W_enc
        A_inv_Xt = torch.linalg.solve(A, X_v.T)
        h_diag = (X_v * A_inv_Xt.T).sum(dim=1, keepdim=True).clamp(max=0.999)
        mu_vis = (Y_hat - h_diag * mu_emp) / (1.0 - h_diag)

        # Empirical Bayes blend!
        mu = (1.0 - eb_alpha) * mu_emp + eb_alpha * mu_vis

        if unit_rel_pow > 0.0 and len(sess_means) >= 2:
            corrs = torch.zeros(D, dtype=torch.float64, device=DEVICE)
            cnt = 0
            for i in range(len(sess_means)):
                for j in range(i + 1, len(sess_means)):
                    a = sess_means[i] - sess_means[i].mean(0, keepdim=True)
                    b = sess_means[j] - sess_means[j].mean(0, keepdim=True)
                    c = (a * b).sum(0) / (a.norm(dim=0) * b.norm(dim=0)).clamp_min(1e-8)
                    corrs += c.clamp_min(0.0)
                    cnt += 1
            corrs /= cnt
            w_rel = (corrs + 1e-4).pow(unit_rel_pow)
            mu = mu * w_rel[None, :]

        # Also support pure residualized/normalized templates!
        Sigma = cov_acc / max(n_res, 1)
        # Note: for test set with 4 repeats (Task 2), noise variance is Sigma/4,
        # wait: LDA bias term -0.5 mu^T Sigma^{-1} mu! For exact 4-rep avg, Sigma_test = Sigma/4,
        # which scales the linear term by 4 relative to diag? No! Both linear & quadratic scale by 4!
        Sigma_reg = (1.0 - shrink_cov) * Sigma + shrink_cov * torch.diag(torch.diag(Sigma)) + 1e-4 * torch.eye(D, dtype=torch.float64, device=DEVICE)
        # Compute W = Sigma_reg^-1 mu^T
        W = torch.linalg.solve(Sigma_reg, mu.T)  # (D, 2748)
        x_t = torch.as_tensor(te_2d, dtype=torch.float64, device=DEVICE)
        if mode == "cosine_whitened":
            # Symmetric whitening Sigma^{-1/2} cosine
            e, V = torch.linalg.eigh(Sigma_reg)
            isq = (V * e.clamp_min(1e-6).rsqrt()) @ V.T
            xw = F.normalize(x_t @ isq, dim=1)
            mw = F.normalize(mu @ isq, dim=1)
            S = xw @ mw.T
        elif mode == "gaussian":
            S = x_t @ W
            if use_bias:
                b = -0.5 * (mu * W.T).sum(dim=1)
                S = S + b[None, :]
        elif mode == "neural_to_visual":
            # Reverse direction: Ridge mapping Neural -> Visual basis (exact classic BCI decoder!)
            # Fit on all training trials' class means? No, fit on ALL training trials directly!
            raise NotImplementedError
        sim = S.float().cpu().numpy()
    if ret_all:
        return sim, mu.float().cpu().numpy(), Sigma_reg.float().cpu().numpy()
    return sim


def fast_ridge_n2v(tr_list, te_2d, vb, lam=500.0):
    """Exact Neural -> Visual-Basis Ridge Decoder (using ALL training trials, NOT just means!).
    Returns cosine similarity + correlation similarity against all 2,748 visual basis vectors!
    """
    with torch.no_grad():
        D = te_2d.shape[1]
        X_all = np.concatenate([Xs.reshape(-1, D) for Xs in tr_list], axis=0)
        y_idx = np.concatenate([np.repeat(np.arange(N_IMAGES), Xs.shape[1]) for Xs in tr_list], axis=0)
        Xt = torch.as_tensor(X_all, dtype=torch.float32, device=DEVICE)
        # Normal equations Xt^T Xt is only (D, D)! Super fast!
        V_raw = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE)
        V_raw = (V_raw - V_raw.mean(0, keepdim=True)) / (V_raw.std(0, keepdim=True) + 1e-5)
        # Accumulate Xt^T Y in chunks
        idx_t = torch.as_tensor(y_idx, device=DEVICE)
        G = (Xt.T @ Xt).double() + lam * torch.eye(D, dtype=torch.float64, device=DEVICE)
        RHS = torch.zeros((D, V_raw.shape[1]), dtype=torch.float64, device=DEVICE)
        for s in range(0, len(Xt), 8192):
            RHS += (Xt[s:s+8192].T @ V_raw[idx_t[s:s+8192]]).double()
        W = torch.linalg.solve(G, RHS).float()
        pred_v = torch.as_tensor(te_2d, dtype=torch.float32, device=DEVICE) @ W
        pred_v = F.normalize(pred_v, dim=1)
        tgt_v = F.normalize(V_raw, dim=1)
        return (pred_v @ tgt_v.T).cpu().numpy()


def main():
    t0 = time.time()
    data, vb = get_cached_data()
    print(f"Loaded cached data in {time.time()-t0:.1f}s", flush=True)

    # 1. Pure Empirical Bayes + Shrinkage LDA across feature modes!
    modes = [
        ("late_40_250_1bin", "sqrt"),
        ("ms_40_250_3bin", "sqrt"),
        ("late_45_250_25ms", "sqrt"),
        ("ms_all_plus_early", "sqrt"),
        ("late_40_250_20ms", "sqrt"),
    ]
    print("\n=== 1. EMPIRICAL-BAYES + SHRINKAGE-LDA (Task 2 s4 & Task 3 s1r3) ===", flush=True)
    best_t2 = (0, None)
    best_t3 = (0, None)
    for mode, tr in modes:
        cache = {}
        for m in ("mice1", "mice2"):
            feats = [lin.build_features(data[m][s], mode, tr) for s in range(4)]
            tr2 = [lin.zscore_session(feats[s], clip_val=6.0) for s in range(3)]
            te2 = lin.zscore_unsupervised(feats[3].mean(1), clip_val=6.0)
            tr3 = []
            for s in range(4):
                if s == 0:
                    ztr, zte = lin.zscore_session(feats[0][:, :3], feats[0][:, 3], clip_val=6.0)
                    tr3.append(ztr)
                else:
                    tr3.append(lin.zscore_session(feats[s], clip_val=6.0))
            cache[m] = (tr2, te2, tr3, zte)

        for eb in [0.0, 0.5, 0.8, 0.92, 1.0]:
            for scov in [0.02, 0.1, 0.3]:
                for lam in [500.0, 2000.0]:
                    if eb == 0.0 and lam != 500.0:
                        continue
                    r2s, r3s = [], []
                    for m in ("mice1", "mice2"):
                        tr2, te2, tr3, zte = cache[m]
                        s2 = fast_lda(tr2, te2, vb, shrink_cov=scov, eb_alpha=eb, ridge_lam=lam)
                        s3 = fast_lda(tr3, zte, vb, shrink_cov=scov, eb_alpha=eb, ridge_lam=lam)
                        r2s.append(quick_metrics(s2))
                        r3s.append(quick_metrics(s3))
                    t2m = (np.mean([x[0] for x in r2s]), np.mean([x[1] for x in r2s]), np.mean([x[2] for x in r2s]))
                    t3m = (np.mean([x[0] for x in r3s]), np.mean([x[1] for x in r3s]), np.mean([x[2] for x in r3s]))
                    if t2m[0] > best_t2[0]:
                        best_t2 = (t2m[0], (mode, eb, scov, lam, t2m, r2s))
                    if t3m[0] > best_t3[0]:
                        best_t3 = (t3m[0], (mode, eb, scov, lam, t3m, r3s))
                    if t2m[0] > 0.10 or t3m[0] > 0.03 or (eb in (0.0, 0.8, 1.0) and scov == 0.1 and lam == 500.0):
                        print(
                            f"  {mode:18s} eb={eb:4.2f} sc={scov:4.2f} lam={lam:4.0f} | "
                            f"T2 Top1={t2m[0]:5.1%} Top5={t2m[1]:5.1%} MRR={t2m[2]:.3f} | "
                            f"T3 Top1={t3m[0]:5.1%} Top5={t3m[1]:5.1%} MRR={t3m[2]:.3f}",
                            flush=True,
                        )
    print(f"\nBEST T2 LDA: {best_t2[1]}")
    print(f"BEST T3 LDA: {best_t3[1]}")

    # 2. Reverse direction: EXACT Neural -> Visual Basis Ridge Decoder!
    print("\n=== 2. NEURAL -> VISUAL BASIS RIDGE (uses ALL training trials!) ===", flush=True)
    for mode in ["late_40_250_1bin", "ms_40_250_3bin", "late_45_250_25ms", "ms_all_plus_early", "late_40_250_20ms"]:
        for lam in [100.0, 1000.0, 5000.0, 20000.0]:
            r2s, r3s = [], []
            for m in ("mice1", "mice2"):
                feats = [lin.build_features(data[m][s], mode, "sqrt") for s in range(4)]
                tr2 = [lin.zscore_session(feats[s], clip_val=6.0) for s in range(3)]
                te2 = lin.zscore_unsupervised(feats[3].mean(1), clip_val=6.0)
                tr3 = []
                for s in range(4):
                    if s == 0:
                        ztr, zte = lin.zscore_session(feats[0][:, :3], feats[0][:, 3], clip_val=6.0)
                        tr3.append(ztr)
                    else:
                        tr3.append(lin.zscore_session(feats[s], clip_val=6.0))
                s2 = fast_ridge_n2v(tr2, te2, vb, lam=lam)
                s3 = fast_ridge_n2v(tr3, zte, vb, lam=lam)
                r2s.append(quick_metrics(s2))
                r3s.append(quick_metrics(s3))
            print(
                f"  {mode:18s} lam={lam:6.0f} | T2 Top1={np.mean([x[0] for x in r2s]):5.1%} Top5={np.mean([x[1] for x in r2s]):5.1%} | "
                f"T3 Top1={np.mean([x[0] for x in r3s]):5.1%} Top5={np.mean([x[1] for x in r3s]):5.1%}",
                flush=True,
            )


if __name__ == "__main__":
    main()
