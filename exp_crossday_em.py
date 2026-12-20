"""Cross-day unsupervised alignment & Iterative EM / Sinkhorn-Procrustes suite for Task 2.
All methods are 100% unsupervised on the target day (uses ZERO target labels!).
"""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from bench import DEVICE, N_IMAGES, eval_similarity
import colab_kaggle_submission as cks


def coral_align(X_src_2d: np.ndarray, X_tgt_2d: np.ndarray, shrink: float = 0.05) -> np.ndarray:
    """Unsupervised CORAL: match mean and regularized covariance of X_tgt to X_src."""
    with torch.no_grad():
        S = torch.as_tensor(X_src_2d, dtype=torch.float64, device=DEVICE)
        T = torch.as_tensor(X_tgt_2d, dtype=torch.float64, device=DEVICE)
        ms, mt = S.mean(0, keepdim=True), T.mean(0, keepdim=True)
        Sc, Tc = S - ms, T - mt
        D = S.shape[1]
        Cs = (Sc.T @ Sc) / len(S)
        Ct = (Tc.T @ Tc) / len(T)
        Cs = (1 - shrink) * Cs + shrink * torch.diag(torch.diag(Cs)) + 1e-4 * torch.eye(D, dtype=torch.float64, device=DEVICE)
        Ct = (1 - shrink) * Ct + shrink * torch.diag(torch.diag(Ct)) + 1e-4 * torch.eye(D, dtype=torch.float64, device=DEVICE)
        es, Vs = torch.linalg.eigh(Cs)
        et, Vt = torch.linalg.eigh(Ct)
        Cs_sqrt = (Vs * es.clamp_min(1e-6).sqrt()) @ Vs.T
        Ct_isqrt = (Vt * et.clamp_min(1e-6).rsqrt()) @ Vt.T
        A = Ct_isqrt @ Cs_sqrt
        T_aligned = Tc @ A + ms
        return T_aligned.float().cpu().numpy()


def quantile_align(X_src_2d: np.ndarray, X_tgt_2d: np.ndarray) -> np.ndarray:
    """Unsupervised per-feature quantile matching from X_tgt to X_src empirical distribution."""
    N_t, D = X_tgt_2d.shape
    out = np.empty_like(X_tgt_2d, dtype=np.float32)
    q_grid = np.linspace(0.0, 1.0, N_t, endpoint=True)
    for d in range(D):
        s_sorted = np.sort(X_src_2d[:, d])
        ref_q = np.interp(q_grid, np.linspace(0.0, 1.0, len(s_sorted)), s_sorted)
        ranks = np.argsort(np.argsort(X_tgt_2d[:, d], kind="mergesort"), kind="mergesort")
        out[:, d] = ref_q[ranks]
    return out


def em_sinkhorn_align_lda(
    mu_train: np.ndarray,
    Sigma_W: np.ndarray,
    X_te_init: np.ndarray,
    n_iters: int = 5,
    beta: float = 1.5,
    align_type: str = "diag_affine",
    ridge_lam: float = 500.0,
    blend: float = 0.7,
    update_mu: float = 0.0,
):
    """Iterative Unsupervised EM / Sinkhorn-aligned cross-day adaptation!
    At each iteration:
      1. Compute exact LDA log-likelihood matrix S = X_te @ (Sigma_W^-1 mu^T) - 0.5 diag
      2. Compute soft doubly-stochastic Sinkhorn posterior P = Sinkhorn(beta * zrow(S))
      3. Estimate expected train template for each test sample: M_hat = P @ mu_train
         and fit a regularized cross-day transform T(X_te) -> M_hat:
         - 'diag_affine': per-feature gain & bias (super safe, 2*D params!)
         - 'ridge': full regularized linear map A (X_te @ A + b -> M_hat)
         - 'procrustes': orthogonal rotation + per-feature scale
      4. Optionally blend aligned X_te (and optionally adapt mu toward P^T @ X_te!).
    """
    with torch.no_grad():
        D = X_te_init.shape[1]
        mu = torch.as_tensor(mu_train, dtype=torch.float64, device=DEVICE)
        Sig = torch.as_tensor(Sigma_W, dtype=torch.float64, device=DEVICE)
        X0 = torch.as_tensor(X_te_init, dtype=torch.float64, device=DEVICE)
        X = X0.clone()

        for it in range(n_iters):
            W = torch.linalg.solve(Sig, mu.T)  # (D, 2748)
            b = -0.5 * (mu * W.T).sum(dim=1)
            S = (X @ W + b[None, :]).float().cpu().numpy()
            if it == n_iters - 1:
                break
            # Soft doubly-stochastic Sinkhorn posterior
            b_it = beta * (1.0 + 0.5 * it)
            P_np = cks.sinkhorn_log(cks.zrow(S), beta=b_it, n_iter=60, device=DEVICE)
            P = torch.as_tensor(P_np, dtype=torch.float64, device=DEVICE)
            # Confidence weight per row (entropy/max prob weighting helps!)
            w_row = P.max(dim=1).values  # (N,)
            w_row = (w_row / w_row.mean().clamp_min(1e-8)).clamp(max=3.0)
            # Expected target template M_hat (in train feature space)
            M_hat = P @ mu  # (N, D)
            # Weighted means
            ws = w_row[:, None]
            w_sum = ws.sum()
            mx = (ws * X0).sum(0, keepdim=True) / w_sum
            mm = (ws * M_hat).sum(0, keepdim=True) / w_sum
            Xc = X0 - mx
            Mc = M_hat - mm

            if align_type == "diag_affine":
                num = (ws * Xc * Mc).sum(0, keepdim=True)
                den = (ws * Xc.square()).sum(0, keepdim=True) + ridge_lam * w_sum / len(X0)
                a = (num / den).clamp(0.0, 3.0)
                X_new = Xc * a + mm
            elif align_type == "ridge":
                # (Xc^T diag(w) Xc + lam I) A = Xc^T diag(w) Mc
                G = (Xc * ws).T @ Xc + ridge_lam * torch.eye(D, dtype=torch.float64, device=DEVICE)
                RHS = (Xc * ws).T @ Mc
                A = torch.linalg.solve(G, RHS)
                # Blend toward identity for safety
                A_safe = blend * A + (1.0 - blend) * torch.eye(D, dtype=torch.float64, device=DEVICE)
                X_new = Xc @ A_safe + mm
            elif align_type == "lowrank_ridge":
                G = (Xc * ws).T @ Xc + ridge_lam * torch.eye(D, dtype=torch.float64, device=DEVICE)
                RHS = (Xc * ws).T @ Mc
                A = torch.linalg.solve(G, RHS)
                # Keep identity + damped correction
                X_new = (1.0 - blend) * X0 + blend * (Xc @ A + mm)
            else:
                raise ValueError(align_type)

            if align_type == "diag_affine":
                X = (1.0 - blend) * X0 + blend * X_new
            else:
                X = X_new

            if update_mu > 0.0:
                # Transductive EM update of templates toward aligned s5!
                mu_s5 = P.T @ X  # (2748, D)
                mu = (1.0 - update_mu) * torch.as_tensor(mu_train, dtype=torch.float64, device=DEVICE) + update_mu * mu_s5

        return S
