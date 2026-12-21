"""Task 2 (seen characters, new session 5, 4 trials per char, unknown permutation).

  build():      5x42 ms Anscombe features, every session z-scored on its own trials (session 5 on its own unlabeled
                trials). Multitask-prior ridge encoder on 800 PCs of the Gabor bank: a first ridge (lam 5000) gives W0;
                W0 W0^T pooled over all unit-bins is the prior covariance of a second ridge (lam 50000). Templates are
                scalar empirical-Bayes shrinkage of the pooled source-session char means toward the cross-fitted
                encoder prediction. Also returns per-source-session deviation encoders (ridge maps of
                session mean - pooled mean on the multitask features).
  self_train(): leave-one-trial-out regression calibration. The Sinkhorn posterior P comes from 3 trials; the held-out
                trial is regressed on posterior-expected regressors: P@T with a per-unit gain, P@(session-deviation
                encoders) with per-unit weights, P@G2 as a ridge delta on the multitask features. No row is ever scored
                against a map fitted to its own response; no labels of the target session exist or are used.
  likelihood:   Gaussian, noise covariance 0.5 S + 0.5 diag S (source sessions) / 4 + EB posterior variance + ridge.
"""
import os
import numpy as np
import cfg
import common as C
from common import mahal, sinkhorn, dg, hung

FS = "b5"; NBIN = 5
CFG = {"mice1": dict(rounds=10, lam=500000.0, temp=2.0, gain="unit", gk=0.05, dev_ridge=30.0),
       "mice2": dict(rounds=5, lam=1000000.0, temp=1.0, gain="none", gk=0.0, dev_ridge=300.0)}


def zs(Z):
    mu = Z.mean((0, 1)); sd = Z.std((0, 1)) + 1e-6
    return (Z - mu) / sd


def gpcs(K=800):
    """PCA scores of the standardised Gabor features of the 2748 train glyphs (N,K)."""
    p = cfg.work(f"t2/gabor_pc{K}.npy")
    if os.path.exists(p): return np.load(p)
    F_ = C.imfeats()[0].astype(np.float64); A = (F_ - F_.mean(0)) / (F_.std(0) + 1e-6)
    U, S_, Vt = np.linalg.svd(A, full_matrices=False)
    G = (U[:, :K] * S_[:K]).astype(np.float32); np.save(p, G); return G


def mt_encoder(G, Y, folds, lam1=5000.0, lam2=50000.0, alpha=0.99):
    """returns the cross-fitted prediction e (N,D) and the full-data multitask feature matrix G2 (N,K)"""
    def fit(A, Yc):
        W0 = np.linalg.solve(A.T @ A + lam1 * np.eye(A.shape[1]), A.T @ Yc)
        Sg = W0 @ W0.T; Sg = Sg / np.trace(Sg) * len(Sg); w, V = np.linalg.eigh(Sg); h = np.sqrt(alpha * np.clip(w, 0, None) + (1 - alpha))
        A2 = (A @ V) * h; W = np.linalg.solve(A2.T @ A2 + lam2 * np.eye(A.shape[1]), A2.T @ Yc)
        return V * h, W
    e = np.zeros_like(Y)
    for f in range(folds.max() + 1):
        tr = folds != f; a0 = G[tr].mean(0); y0 = Y[tr].mean(0); M, W = fit(G[tr] - a0, Y[tr] - y0); e[~tr] = ((G[~tr] - a0) @ M) @ W + y0
    M, W = fit(G - G.mean(0), Y - Y.mean(0))
    return e, (G - G.mean(0)) @ M


def build(m, s, lam2=50000.0, cache=True):
    """s = 0..3: leave-session-s-out proxy (target = train session s, 3 source sessions); s = 4: real session 5.
    returns dict T (EB template), e, tpost, Sw (source noise cov), xt (target trials N,4,D z-scored), G2, devs."""
    cp = cfg.work(f"t2/build_{m}_{s}.npz")
    if cache and os.path.exists(cp):
        d = np.load(cp); return {k: d[k] for k in d.files}
    Zr = C.feat_fs(C.raw_train(m), FS)
    if s == 4: Zr = np.concatenate([Zr, C.feat_fs(C.raw_t2(m)[0], FS)[None]])
    S, N, R, D = Zr.shape
    Z = np.stack([zs(Zr[k]) for k in range(S)]); src = [k for k in range(S) if k != s]; tr = Z[src]; ns = len(src); del Zr
    G = gpcs().astype(np.float64); folds = np.random.default_rng(0).integers(0, 5, N)
    pooled = tr.mean((0, 2)).astype(np.float64); n = ns * R
    res = (tr - tr.mean(2, keepdims=True)).reshape(-1, D); Sw = (res.T @ res).astype(np.float64) / len(res) * R / (R - 1); sig = np.diag(Sw); del res
    e, G2 = mt_encoder(G, pooled, folds, lam2=lam2)
    tau2 = np.clip(((pooled - e) ** 2).mean(0) - sig / n, 1e-5, None); k_ = tau2 / (tau2 + sig / n)
    G2c = G2 - G2.mean(0); H = np.linalg.solve(G2c.T @ G2c + 50000.0 * np.eye(G2.shape[1]), G2c.T)
    devs = np.stack([G2c @ (H @ (tr[k].mean(1) - pooled)) for k in range(ns)]).astype(np.float32)
    out = dict(T=e + k_ * (pooled - e), e=e, tpost=tau2 * (1 - k_), Sw=Sw, xt=Z[s], G2=G2.astype(np.float32), devs=devs)
    if cache: np.savez(cp, **out)
    return out


def self_train(xt, T, G, Sw, tpost, devs, rounds=6, temp=2.0, lam=50000.0, gain="unit", gk=0.0, dev_ridge=1.0, nb=NBIN,
               a_sw=0.5, ridge=0.05, sk_it=30, truth=None, keep=False, log=None):
    """returns LL (N,N) of the 4-trial means under the final adapted templates, the templates, and a per-round history
    (top-1 vs truth when truth is given; argmax assignments when keep=True)."""
    N, R, D = xt.shape; x = xt.mean(1); U = D // nb
    Sws = a_sw * Sw + (1 - a_sw) * dg(Sw)
    Si4 = np.linalg.inv(Sws / 4 + np.diag(tpost) + ridge * np.eye(D)); Si3 = np.linalg.inv(Sws / 3 + np.diag(tpost) + ridge * np.eye(D))
    Tt = T.copy(); hist = []; Gc = G - G.mean(0); K = len(devs)
    for it in range(rounds + 1):
        LL = mahal(x, Tt, Si4)
        if keep: hist.append(LL.argmax(1))
        if truth is not None:
            hist.append((LL.argmax(1) == truth).mean())
            if log: log(f"   round {it}: top1 {hist[-1]:.4f}")
        if it == rounds: break
        Tb, Gb, Y, Db = [], [], [], []
        for i in range(R):                                              # leave-one-trial-out
            a_ = [j for j in range(R) if j != i]
            P = sinkhorn(mahal(xt[:, a_].mean(1), Tt, Si3) / temp, it=sk_it)
            Tb.append(P @ T); Gb.append(P @ Gc); Y.append(xt[:, i]); Db.append(np.stack([P @ dk for dk in devs]))
        Tb, Gb, Y = np.concatenate(Tb), np.concatenate(Gb), np.concatenate(Y)
        tc = Tb - Tb.mean(0); yc = Y - Y.mean(0)
        if gain == "unit":
            den = (tc ** 2).reshape(len(tc), U, nb).sum((0, 2)); kap = gk * len(tc) * ((T - T.mean(0)) ** 2).mean(0).reshape(U, nb).sum(1)
            a = np.repeat(((tc * yc).reshape(len(tc), U, nb).sum((0, 2)) + kap) / (den + kap + 1e-9), nb)
        else: a = np.ones(D)
        a = np.clip(a, 0.0, 3.0)
        b = Y.mean(0) - a * Tb.mean(0)
        new = b + a * T
        Dbc = np.concatenate(Db, 1); r0 = Y - b - a * Tb; extra = np.zeros_like(Tb)
        for u in range(U):                                              # per-unit weights of the session-deviation encoders
            sl = slice(u * nb, (u + 1) * nb); Xr = Dbc[:, :, sl].reshape(K, -1).T; yr = r0[:, sl].reshape(-1)
            c = np.linalg.solve(Xr.T @ Xr + dev_ridge * np.eye(K), Xr.T @ yr)
            extra[:, sl] = np.tensordot(c, Dbc[:, :, sl], 1); new[:, sl] += np.tensordot(c, devs[:, :, sl], 1)
        res = Y - b - a * Tb - extra                                    # ridge delta on the multitask features
        W = np.linalg.solve(Gb.T @ Gb + lam * np.eye(G.shape[1]), Gb.T @ res)
        Tt = new + Gc @ W
    return LL, Tt, hist


def run(m, s, keep=False, log=None, cache=True):
    d = build(m, s, cache=cache); kw = CFG[m]; N = len(d["T"])
    LL, Tt, hist = self_train(d["xt"], d["T"], d["G2"].astype(np.float64), d["Sw"], d["tpost"], d["devs"].astype(np.float64),
                              truth=None if keep else np.arange(N), keep=keep, log=log, **kw)
    P = sinkhorn(LL / kw["temp"], it=200)
    return LL, P, hist, d


def baseline_ll(d):
    """no self-training: source EB template, same likelihood"""
    return mahal(d["xt"].mean(1), d["T"], np.linalg.inv((0.5 * d["Sw"] + 0.5 * dg(d["Sw"])) / 4 + np.diag(d["tpost"]) + 0.05 * np.eye(len(d["Sw"]))))
