"""Systematic Group A + Model 1/2 experiments (super fast, GPU-accelerated):
Tests:
  1. Temporal windows (0-250, 40-250, 50-250, 50-180, multi-scale)
  2. Transforms (raw, log1p, sqrt/Anscombe)
  3. Denoising (z-score, arousal pop-rate removal, 0-40ms regression, EXACT noise-covariance Shrinkage LDA!)
  4. Empirical Bayes shrinkage toward image-encoding Ridge prior (visual tuning curve!)
  5. Exact Gamma-Poisson Generative Model
  6. Decoding (Raw Argmax vs Sinkhorn+Argmax vs Sinkhorn+Hungarian vs Expected-OCF)
Evaluated on BOTH:
  - Task 2 CV: mice1 & mice2, s1..s3 -> s4 (and s1,s2,s4 -> s3)
  - Task 3 CV: mice1 & mice2, s1(r0..2)+s2..4 -> s1(r3)
"""
import time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from bench import DEVICE, N_IMAGES, N_UNITS, load_images, load_mouse_train_bin, eval_similarity
import sec24_contour as sc
import v5_core as cks


def build_features(counts_5ms: np.ndarray, mode: str = "ms_40_250", transform: str = "sqrt"):
    """counts_5ms: (..., U, 50) float32 -> (..., D) float32."""
    def tr(x):
        if transform == "raw":
            return x
        elif transform == "log1p":
            return np.log1p(x)
        elif transform == "sqrt":
            return np.sqrt(np.maximum(x, 0.0) + 0.375)
        elif transform == "pow07":
            return np.power(np.maximum(x, 0.0), 0.7)
        raise ValueError(transform)

    shape = counts_5ms.shape[:-2]
    U = counts_5ms.shape[-2]

    if mode == "full_250_1bin":
        f = tr(counts_5ms.sum(-1))
    elif mode == "late_40_250_1bin":
        f = tr(counts_5ms[..., 8:].sum(-1))
    elif mode == "late_50_250_1bin":
        f = tr(counts_5ms[..., 10:].sum(-1))
    elif mode == "ms_0_250_50ms":
        # 5 bins of 50ms + total
        c50 = counts_5ms.reshape(*shape, U, 5, 10).sum(-1)
        ctot = counts_5ms.sum(-1, keepdims=True)
        f = np.concatenate([tr(ctot), tr(c50)], axis=-1).reshape(*shape, -1)
    elif mode == "ms_40_250_3bin":
        # 40-100, 100-170, 170-250 + total 40-250
        b1 = counts_5ms[..., 8:20].sum(-1, keepdims=True)
        b2 = counts_5ms[..., 20:34].sum(-1, keepdims=True)
        b3 = counts_5ms[..., 34:50].sum(-1, keepdims=True)
        bt = counts_5ms[..., 8:50].sum(-1, keepdims=True)
        f = np.concatenate([tr(bt), tr(b1), tr(b2), tr(b3)], axis=-1).reshape(*shape, -1)
    elif mode == "late_40_250_30ms":
        # 7 bins of 30ms (40..250ms = 210ms = 42 bins of 5ms -> 7x6)
        b = counts_5ms[..., 8:].reshape(*shape, U, 7, 6).sum(-1)
        f = tr(b).reshape(*shape, -1)
    elif mode == "late_40_250_20ms":
        # 10 bins of 20ms (50..250ms = 40 bins -> 10x4)
        b = counts_5ms[..., 10:].reshape(*shape, U, 10, 4).sum(-1)
        f = tr(b).reshape(*shape, -1)
    elif mode == "late_50_250_50ms":
        # 4 bins of 50ms (50..250ms) + 50-100-150-250 + total
        b = counts_5ms[..., 10:].reshape(*shape, U, 4, 10).sum(-1)
        bt = counts_5ms[..., 10:].sum(-1, keepdims=True)
        f = np.concatenate([tr(bt), tr(b)], axis=-1).reshape(*shape, -1)
    elif mode == "ms_rich_40_250":
        # total(40-250) + 4x(50ms) + peak(50-100, 70-120, 100-150) + 10x(20ms)
        c = counts_5ms
        bt = c[..., 8:].sum(-1, keepdims=True)
        b50 = c[..., 10:].reshape(*shape, U, 4, 10).sum(-1)
        bp = c[..., 10:].reshape(*shape, U, 10, 4).sum(-1)
        f = np.concatenate([tr(bt), tr(b50), tr(bp)], axis=-1).reshape(*shape, -1)
    elif mode == "late_45_250_25ms":
        # 8 bins of 25ms (50..250ms = 40 bins -> 8x5) + 40-75ms? Use 50..250 -> 8 bins + 4 bins + total
        c = counts_5ms[..., 10:]  # (..., U, 40)
        b25 = c.reshape(*shape, U, 8, 5).sum(-1)
        b50 = c.reshape(*shape, U, 4, 10).sum(-1)
        bt = c.sum(-1, keepdims=True)
        f = np.concatenate([tr(bt), tr(b50), tr(b25)], axis=-1).reshape(*shape, -1)
    elif mode == "ms_all_plus_early":
        # Separate 0-40ms vs 40-250ms bins
        be = counts_5ms[..., :8].sum(-1, keepdims=True)
        c = counts_5ms[..., 10:]
        b25 = c.reshape(*shape, U, 8, 5).sum(-1)
        bt = c.sum(-1, keepdims=True)
        f = np.concatenate([tr(be), tr(bt), tr(b25)], axis=-1).reshape(*shape, -1)
    else:
        raise ValueError(mode)
    return f.astype(np.float32)


def zscore_session(X_tr, X_te=None, clip_val=None):
    """Z-score along sample axis. X_tr: (N, R, D)."""
    flat = X_tr.reshape(-1, X_tr.shape[-1])
    mu = flat.mean(0, keepdims=True)
    sd = np.maximum(flat.std(0, keepdims=True), 1e-5)
    Z_tr = (X_tr - mu) / sd
    if clip_val is not None:
        Z_tr = np.clip(Z_tr, -clip_val, clip_val)
    if X_te is None:
        return Z_tr.astype(np.float32)
    Z_te = (X_te - mu) / sd
    if clip_val is not None:
        Z_te = np.clip(Z_te, -clip_val, clip_val)
    return Z_tr.astype(np.float32), Z_te.astype(np.float32)


def zscore_unsupervised(X, clip_val=None):
    """Unsupervised per-day z-score. X: (N, ..., D)."""
    D = X.shape[-1]
    flat = X.reshape(-1, D)
    mu = flat.mean(0, keepdims=True)
    sd = np.maximum(flat.std(0, keepdims=True), 1e-5)
    Z = (X - mu) / sd
    if clip_val is not None:
        Z = np.clip(Z, -clip_val, clip_val)
    return Z.astype(np.float32)


def compute_visual_basis(device=DEVICE):
    """Rich multi-scale visual features for Ridge encoding model Image -> Neural."""
    _, bf, _ = load_images()
    img_t = torch.as_tensor(bf[:, None], device=device)
    with torch.no_grad():
        cfeat = sc.contour_features(img_t, grid=8)  # (2748, 1536)
        pix16 = F.avg_pool2d(img_t, 4, 4).flatten(1)  # (2748, 256)
        pix8 = F.avg_pool2d(img_t, 8, 8).flatten(1)   # (2748, 64)
        # Signed 4-dir fields at sigma=1,2,4 pooled to 8x8 -> low-noise RF basis!
        d1 = cks.directional_fields(bf, 1) if False else None
    # Reuse cks compute_visual_targets
    img_desc, quad, p4, lay, _ = cks.compute_visual_targets(bf, device)
    X_img = torch.cat([
        (img_desc - img_desc.mean(0)) / (img_desc.std(0) + 1e-5),
        (cfeat.cpu() - cfeat.cpu().mean(0)) / (cfeat.cpu().std(0) + 1e-5),
        (quad - quad.mean(0)) / (quad.std(0) + 1e-5),
        (lay - lay.mean(0)) / (lay.std(0) + 1e-5),
    ], dim=1)
    # PCA/SVD top-512 dims (fast & denoised!)
    with torch.no_grad():
        Xt = X_img.to(device)
        U, S, Vt = torch.linalg.svd(Xt, full_matrices=False)
        basis = (U[:, :512] * S[:512]).cpu().numpy().astype(np.float32)
    return basis, Xt.cpu().numpy().astype(np.float32)


def ridge_predict_templates(visual_basis: np.ndarray, class_means: np.ndarray, lam: float = 1000.0):
    """Fit Ridge Image -> Neural on 2748 classes (leave-one-out exact closed-form!).
    Wait: for exact leak-free visual prior, we MUST use Leave-One-Out Ridge (H_ii hat matrix)!
    Hat matrix formula: y_loo = y - (y - y_hat) / (1 - diag(H)).
    Returns (2748, D) LOO-predicted tuning curve!
    """
    with torch.no_grad():
        X = torch.as_tensor(visual_basis, device=DEVICE)
        Y = torch.as_tensor(class_means, device=DEVICE)
        X = X - X.mean(0, keepdim=True)
        n, p = X.shape
        # Dual/primal closed form
        A = X.T @ X + lam * torch.eye(p, device=DEVICE)
        W = torch.linalg.solve(A, X.T @ Y)
        Y_hat = X @ W
        # Exact LOO diag(H)
        A_inv_Xt = torch.linalg.solve(A, X.T)
        h_diag = (X * A_inv_Xt.T).sum(dim=1, keepdim=True).clamp(max=0.999)
        Y_loo = (Y_hat - h_diag * Y) / (1.0 - h_diag)
        return Y_loo.cpu().numpy().astype(np.float32)


def shrinkage_lda_scores(tr_trials_list, X_te_2d: np.ndarray, visual_basis: np.ndarray,
                         shrink_cov: float = 0.15, eb_alpha: float = 0.3, ridge_lam: float = 2000.0,
                         use_bias_term: bool = True, beta_unit_rel: float = 0.0, return_info=False):
    """Exact within-class noise-covariance Shrinkage LDA with Empirical-Bayes visual prior!
    tr_trials_list: list of arrays each of shape (2748, R_s, D), already z-scored per session!
    X_te_2d: (2748, D) test features (single-trial or 4-rep avg), z-scored!
    """
    D = X_te_2d.shape[1]
    # Empirical class means (weighted equally by number of trials)
    sum_c = np.zeros((N_IMAGES, D), dtype=np.float64)
    n_tot = 0
    # Exact within-class residual covariance Sigma_W (using GPU for speed!)
    cov_acc = torch.zeros((D, D), dtype=torch.float64, device=DEVICE)
    n_res = 0
    sess_means = []
    with torch.no_grad():
        for Xs in tr_trials_list:
            # Xs: (2748, R_s, D)
            R_s = Xs.shape[1]
            mu_s = Xs.mean(axis=1)  # (2748, D)
            sess_means.append(mu_s)
            sum_c += Xs.sum(axis=1)
            n_tot += R_s
            res = torch.as_tensor((Xs - mu_s[:, None, :]).reshape(-1, D), dtype=torch.float64, device=DEVICE)
            cov_acc += res.T @ res
            n_res += res.shape[0] - N_IMAGES

        mu_emp = (sum_c / n_tot).astype(np.float32)  # (2748, D)
        Sigma = (cov_acc / max(n_res, 1))
        diag_S = torch.diag(torch.diag(Sigma))
        # Shrink toward diagonal (preserves unit variances while regularizing correlations)
        Sigma_reg = (1.0 - shrink_cov) * Sigma + shrink_cov * diag_S + 1e-4 * torch.eye(D, dtype=torch.float64, device=DEVICE)

        # Optional: Empirical-Bayes shrinkage toward LOO Ridge image-predicted tuning curve!
        if eb_alpha > 0.0:
            mu_vis = ridge_predict_templates(visual_basis, mu_emp, lam=ridge_lam)
            mu = (1.0 - eb_alpha) * mu_emp + eb_alpha * mu_vis
        else:
            mu = mu_emp

        # Optional: per-feature reliability weighting across sessions (great for Task 2 cross-day!)
        if beta_unit_rel > 0.0 and len(sess_means) >= 2:
            # Pairwise correlation across sessions for each feature dim!
            corrs = np.zeros(D, dtype=np.float32)
            cnt = 0
            for i in range(len(sess_means)):
                for j in range(i + 1, len(sess_means)):
                    a, b = sess_means[i], sess_means[j]
                    a = a - a.mean(0, keepdims=True)
                    b = b - b.mean(0, keepdims=True)
                    c = (a * b).sum(0) / np.maximum(np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0), 1e-6)
                    corrs += np.maximum(c, 0.0)
                    cnt += 1
            corrs /= cnt
            w_rel = np.power(corrs + 1e-4, beta_unit_rel)
            mu = mu * w_rel[None, :]

        # Solve Sigma_reg^{-1} @ mu^T (exact Mahalanobis discriminant weights!)
        mu_t = torch.as_tensor(mu, dtype=torch.float64, device=DEVICE)
        x_t = torch.as_tensor(X_te_2d, dtype=torch.float64, device=DEVICE)
        W = torch.linalg.solve(Sigma_reg, mu_t.T)  # (D, 2748)
        S = x_t @ W  # (2748, 2748)
        if use_bias_term:
            b = -0.5 * (mu_t * W.T).sum(dim=1)  # (2748,)
            S = S + b[None, :]
        sim = S.float().cpu().numpy()
    if return_info:
        return sim, mu, Sigma_reg.float().cpu().numpy()
    return sim


def decode_stats(sim: np.ndarray, mode: str = "hungarian", beta: float = 3.0, ocf_n: int = 500):
    if mode == "raw":
        assign = np.argmax(sim, axis=1)
    elif mode == "sinkhorn_argmax":
        p = cks.sinkhorn_log(cks.zrow(sim), beta=beta, n_iter=80, device=DEVICE)
        assign = np.argmax(p, axis=1)
    elif mode == "hungarian":
        p = cks.sinkhorn_log(cks.zrow(sim), beta=beta, n_iter=80, device=DEVICE)
        _, assign = linear_sum_assignment(-p)
    elif mode == "direct_hungarian":
        _, assign = linear_sum_assignment(-sim)
    else:
        raise ValueError(mode)
    return eval_similarity(sim, assign=assign, ocf_n=ocf_n)


def main():
    t0 = time.time()
    print("Precomputing visual basis...", flush=True)
    visual_basis, _ = compute_visual_basis()

    # Load both mice raw 5ms spike bins
    data = {m: load_mouse_train_bin(m, bin_ms=5) for m in ("mice1", "mice2")}
    print(f"Data loaded in {time.time()-t0:.1f}s", flush=True)

    # ------------------------------------------------------------
    # EXPERIMENT 1: Temporal Window & Transform Sweep (LDA, Task 2 s4 & Task 3 s1r3)
    # ------------------------------------------------------------
    print("\n=== EXP 1: Temporal Window & Transform Sweep (Shrinkage LDA, s=0.15, eb=0.0) ===", flush=True)
    configs = [
        ("full_250_1bin", "sqrt"),
        ("late_40_250_1bin", "sqrt"),
        ("late_50_250_1bin", "sqrt"),
        ("ms_0_250_50ms", "sqrt"),
        ("ms_40_250_3bin", "sqrt"),
        ("late_50_250_50ms", "sqrt"),
        ("late_40_250_30ms", "sqrt"),
        ("late_40_250_20ms", "sqrt"),
        ("late_45_250_25ms", "sqrt"),
        ("ms_all_plus_early", "sqrt"),
        ("late_45_250_25ms", "log1p"),
        ("late_45_250_25ms", "raw"),
        ("late_45_250_25ms", "pow07"),
    ]
    for mode, tr in configs:
        t2_t1, t3_t1 = [], []
        t2_r1, t3_r1 = [], []
        for mouse in ("mice1", "mice2"):
            raw = data[mouse]
            # Task 2: s1,s2,s3 -> s4
            feats = [build_features(raw[s], mode, tr) for s in range(4)]
            tr_z = [zscore_session(feats[s], clip_val=6.0) for s in range(3)]
            te_z = zscore_unsupervised(feats[3].mean(1), clip_val=6.0)
            sim2 = shrinkage_lda_scores(tr_z, te_z, visual_basis, shrink_cov=0.15, eb_alpha=0.0)
            r2 = decode_stats(sim2, "direct_hungarian", ocf_n=0)
            t2_t1.append(r2["top1"])
            t2_r1.append(r2["raw_top1"])

            # Task 3: s1(0..2)+s2..4 -> s1(3)
            tr3 = []
            for s in range(4):
                if s == 0:
                    ztr, zte = zscore_session(feats[0][:, :3], feats[0][:, 3], clip_val=6.0)
                    tr3.append(ztr)
                else:
                    tr3.append(zscore_session(feats[s], clip_val=6.0))
            sim3 = shrinkage_lda_scores(tr3, zte, visual_basis, shrink_cov=0.15, eb_alpha=0.0)
            r3 = decode_stats(sim3, "direct_hungarian", ocf_n=0)
            t3_t1.append(r3["top1"])
            t3_r1.append(r3["raw_top1"])
        print(
            f"  {mode:18s} {tr:5s} | T2(s4) Raw={np.mean(t2_r1):5.1%} Hung={np.mean(t2_t1):5.1%} (m1={t2_t1[0]:.1%} m2={t2_t1[1]:.1%}) "
            f"| T3(s1r3) Raw={np.mean(t3_r1):5.1%} Hung={np.mean(t3_t1):5.1%} (m1={t3_t1[0]:.1%} m2={t3_t1[1]:.1%})",
            flush=True,
        )

    # ------------------------------------------------------------
    # EXPERIMENT 2: Cov Shrinkage, Empirical Bayes Visual Prior & Official CUDA OCF!
    # ------------------------------------------------------------
    print("\n=== EXP 2: Shrinkage Cov & Empirical Bayes Visual Prior (late_45_250_25ms, sqrt) ===", flush=True)
    mode, tr = "late_45_250_25ms", "sqrt"
    # Precompute features
    cache = {}
    for mouse in ("mice1", "mice2"):
        feats = [build_features(data[mouse][s], mode, tr) for s in range(4)]
        tr2 = [zscore_session(feats[s], clip_val=6.0) for s in range(3)]
        te2 = zscore_unsupervised(feats[3].mean(1), clip_val=6.0)
        tr3 = []
        for s in range(4):
            if s == 0:
                ztr, zte = zscore_session(feats[0][:, :3], feats[0][:, 3], clip_val=6.0)
                tr3.append(ztr)
            else:
                tr3.append(zscore_session(feats[s], clip_val=6.0))
        cache[mouse] = (tr2, te2, tr3, zte)

    for scov in [0.02, 0.05, 0.15, 0.35, 0.70, 1.0]:
        t2_r, t2_h, t3_r, t3_h = [], [], [], []
        for mouse in ("mice1", "mice2"):
            tr2, te2, tr3, zte = cache[mouse]
            s2 = shrinkage_lda_scores(tr2, te2, visual_basis, shrink_cov=scov, eb_alpha=0.0)
            r2 = decode_stats(s2, "direct_hungarian", ocf_n=0)
            t2_r.append(r2["raw_top1"]); t2_h.append(r2["top1"])
            s3 = shrinkage_lda_scores(tr3, zte, visual_basis, shrink_cov=scov, eb_alpha=0.0)
            r3 = decode_stats(s3, "direct_hungarian", ocf_n=0)
            t3_r.append(r3["raw_top1"]); t3_h.append(r3["top1"])
        print(f"  shrink_cov={scov:4.2f} (eb=0.0) | T2 Raw={np.mean(t2_r):5.1%} Hung={np.mean(t2_h):5.1%} | T3 Raw={np.mean(t3_r):5.1%} Hung={np.mean(t3_h):5.1%}", flush=True)

    print("\n--- Empirical Bayes Visual Prior Shrinkage (shrink_cov=0.10, ridge_lam=2000) ---", flush=True)
    for eb in [0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0]:
        for lam in ([2000.0] if eb == 0.0 else [500.0, 2000.0, 5000.0]):
            t2_r, t2_h, t3_r, t3_h = [], [], [], []
            for mouse in ("mice1", "mice2"):
                tr2, te2, tr3, zte = cache[mouse]
                s2 = shrinkage_lda_scores(tr2, te2, visual_basis, shrink_cov=0.10, eb_alpha=eb, ridge_lam=lam)
                r2 = decode_stats(s2, "direct_hungarian", ocf_n=0)
                t2_r.append(r2["raw_top1"]); t2_h.append(r2["top1"])
                s3 = shrinkage_lda_scores(tr3, zte, visual_basis, shrink_cov=0.10, eb_alpha=eb, ridge_lam=lam)
                r3 = decode_stats(s3, "direct_hungarian", ocf_n=0)
                t3_r.append(r3["raw_top1"]); t3_h.append(r3["top1"])
            print(f"  eb={eb:4.2f} lam={lam:5.0f} | T2 Raw={np.mean(t2_r):5.1%} Hung={np.mean(t2_h):5.1%} | T3 Raw={np.mean(t3_r):5.1%} Hung={np.mean(t3_h):5.1%}", flush=True)


if __name__ == "__main__":
    main()
