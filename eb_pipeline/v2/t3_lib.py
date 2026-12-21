"""Task 3 (seen characters, one held-out trial per char per session 1-4, unknown permutation).

t3_ll(): Gaussian log-likelihood of every test trial under every char template, in the z-space of the session.
  prior      per-session cross-fitted encoder prediction E[k] (stack = 0.5 CNN + 0.5 KRR from pred_{mouse}.npz)
  templates  per-unit block empirical Bayes (the nb bins of a unit are coupled): the residual around the prior has a
             shared-across-sessions part (cov A) and a session-specific part (cov D); both are estimated by moments
             from the train trials, and the posterior mean/variance of the target session's template is computed from
             the same-session mean (n1 trials) and the other-session mean (n2 trials)
  noise      0.5 S + 0.5 diag S of the target session's within-char covariance + posterior variance + 0.1 diag S
The final LL is the mean of two feature sets: w4 (sqrt, 4 windows) and b5 (Anscombe, 5 x 42 ms).
"""
import numpy as np, torch
import common as C

T64 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64)


def ncov(trs):
    D = trs[0].shape[2]; c = torch.zeros(D, D, dtype=torch.float64); n = 0
    for t in trs:
        r = (t - t.mean(1, keepdim=True)).reshape(-1, D); c += r.T @ r * (t.shape[1] / (t.shape[1] - 1)); n += len(r)
    return c / n


def crosscov(trials):
    """moment estimates from residual trials (list over sessions of (N,r_k,D)): A = between-session cross-covariance
    (shared residual), B = within-session between-trial cross-covariance (shared + session-specific)."""
    N, _, D = trials[0].shape; sums = [t.sum(1) for t in trials]; ns = [t.shape[1] for t in trials]
    tot = sum(sums); A = tot.T @ tot; den = sum(ns) ** 2
    B = torch.zeros(D, D, dtype=torch.float64); wB = 0
    for t, sm, n in zip(trials, sums, ns):
        ss = sm.T @ sm; A -= ss; den -= n * n
        z = t.reshape(-1, D); B += ss - z.T @ z; wB += n * (n - 1)
    return A / den / N, B / wB / N


def psd_small(M, floor=0.0):
    M = (M + M.T) / 2; ev, V = torch.linalg.eigh(M); return (V * ev.clamp_min(floor)) @ V.T


def t3_ll(trials, s, x, E, nb, g=0.5, ridge=0.1):
    """trials: list over sessions of (N,r_k,D) z-scored train trials (r_s may be 3 in a hold-out-repeat proxy);
    x (M,D) test trials of session s; E [S,N,D] per-session prior. nb = bins per unit (unit-major layout). -> LL (M,N)"""
    D = x.shape[1]; tw = [T64(t) for t in trials]; xw = T64(x)
    ns = [t.shape[1] for t in tw]; n1 = ns[s]; n2 = sum(ns) - n1
    Ss = ncov([tw[s]]); So = ncov([t for k, t in enumerate(tw) if k != s])
    Sn = (1 - g) * Ss + g * torch.diag(torch.diag(Ss))
    es = [T64(E[k]) for k in range(len(tw))]; e = es[s]
    rw = [t - es[k][:, None] for k, t in enumerate(tw)]                  # residual trials around the per-session prior
    A, B = crosscov(rw)
    y1 = rw[s].mean(1); y2 = sum(t.sum(1) for k, t in enumerate(rw) if k != s) / n2
    T = e.clone(); Vp = torch.zeros(D, D, dtype=torch.float64); f2 = sum(n * n for k, n in enumerate(ns) if k != s) / n2 ** 2
    for u in range(D // nb):
        ix = slice(u * nb, (u + 1) * nb)
        Au = psd_small(A[ix, ix]); Du = psd_small(B[ix, ix] - A[ix, ix]); Bu = Au + Du
        K = torch.cat([torch.cat([Bu + Ss[ix, ix] / n1, Au], 1), torch.cat([Au, Au + So[ix, ix] / n2 + Du * f2], 1)], 0) + 1e-9 * torch.eye(2 * nb, dtype=torch.float64)
        Cc = torch.cat([Bu, Au], 1); Gm = torch.linalg.solve(K, Cc.T).T
        T[:, ix] += torch.cat([y1[:, ix], y2[:, ix]], 1) @ Gm.T; Vp[ix, ix] = Bu - Gm @ Cc.T
    Lam = torch.linalg.inv(Sn + (Vp + Vp.T) / 2 + ridge * torch.diag(torch.diag(Ss)))
    TL = T @ Lam
    return ((xw @ TL.T) - 0.5 * (TL * T).sum(1)[None]).numpy()


def t3_block(m, s, x_raw, pred, enc="stack", held_rep=None):
    """x_raw uint8 [M,U,50] test trials of session s (0-based); pred = loaded pred_{mouse}.npz. -> LL [M,2748].
    held_rep: drop that repeat of session s from the train trials (hold-out-repeat proxy)."""
    out = 0
    for fs in ("w4", "b5"):
        edges, off = C.FS[fs]; assert list(pred[fs + "_edges"]) == edges
        Z, mu, sd = C.train_z(m, edges, off); x = (C.feat(x_raw, edges, off) - mu[s]) / sd[s]
        trials = [Z[k] for k in range(4)]
        if held_rep is not None: trials[s] = np.delete(Z[s], held_rep, 1)
        out = out + 0.5 * t3_ll(trials, s, x, pred[f"{fs}_{enc}_cf"], C.NB[fs])
    return out
