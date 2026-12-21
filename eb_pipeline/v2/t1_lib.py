"""Task 1 (340 unseen characters x 20 trials per block, 4 blocks per mouse, unknown permutation per block).

Pipeline for one bin count nb (equal bins over 40-250 ms, Anscombe, z-scored per session):
  1. prepare():   Gabor-KRR two-stage encoder (lam 5000/50000): templates E for the 340 candidates (fit on all 2748
                  train chars) and 5-fold cross-fitted residuals RES of the train char means.
  2. calibrate(): per unit, an nb x nb temporal remix W (ridge to identity) regressing actual train char means on the
                  cross-fitted predictions -- fitted on TRAIN chars only, applied to the candidate templates.
  3. Joint:       Gaussian model of the template residual across the 4 blocks of a mouse:
                  resid[s,c] = rho[c] + delta[s,c];  cov(rho) = rank-20 + diagonal, cov(delta) diagonal (per session),
                  block-mean noise = shrunk within-group trial covariance of the T1 block itself / 20.
  4. softassign(): the joint likelihood of the 4 permutations is a pairwise MRF; deterministic annealing with
                  Sinkhorn (T 30 -> 0.5, 60 steps; cold start and a warm start from the per-block posteriors, the higher
                  objective is kept), then hard coordinate ascent. T=1 marginals ("Psnap") are saved for ensembling.
  5. optional recal(): one or two rounds of per-feature affine recalibration of the templates on the block's own
                  assigned rows (used only by the uncalibrated "v1" ensemble members).
No labels of the Task-1 blocks exist or are used; `truth` is an optional yardstick for log lines only.
"""
import os, sys, time
import numpy as np
import cfg
import common as C
from common import hung, shrinkcov
from scipy.special import logsumexp

RP = C.RP
MICE = tuple(C.MICE)
BL = [(m, s) for m in MICE for s in range(4)]
LAM = (5000.0, 50000.0)


# ----------------------------------------------------------------------------- encoder + calibration
def enc_two_stage(kr, Zp, ys_list, lam=LAM):
    p_tr, p_te = kr(Zp, lam[0]); out = []
    for ys in ys_list:
        a = ((p_tr - p_tr.mean(0)) * (ys - ys.mean(0))).sum(0) / ((p_tr - p_tr.mean(0)) ** 2).sum(0)
        b_tr = ys.mean(0) + a * (p_tr - p_tr.mean(0)); b_te = ys.mean(0) + a * (p_te - p_tr.mean(0))
        r_tr, r_te = kr(ys - b_tr, lam[1]); out.append(b_te + r_te)
    return out


def prepare(Z, tr, Fte, Ftr, nin=5, seed=0, lam=LAM, verbose=True):
    """Z: dict mouse -> (S,N,4,D) z-scored train. tr: indices of chars usable for fitting. Fte: image feats of test chars.
    returns E[m] (S,ntest,D) encoder predictions, RES[m] (S,ntr,D) cross-fitted residuals of the 4-trial char means."""
    folds = np.random.default_rng(seed).integers(0, nin, len(tr))
    E = {m: None for m in Z}; RES = {m: np.zeros((4, len(tr), Z[m].shape[3]), np.float32) for m in Z}
    for f in range(-1, nin):
        t = time.time()
        if f < 0: a = np.arange(len(tr)); kr = RP.KRidge(Ftr[tr], Fte)
        else: a = np.flatnonzero(folds != f); b = np.flatnonzero(folds == f); kr = RP.KRidge(Ftr[tr[a]], Ftr[tr[b]])
        for m in Z:
            ys = [Z[m][s][tr[a]].mean(1) for s in range(4)]
            o = enc_two_stage(kr, Z[m][:, tr[a]].mean((0, 2)), ys, lam)
            if f < 0: E[m] = np.stack(o)
            else:
                for s in range(4): RES[m][s][b] = Z[m][s][tr[b]].mean(1) - o[s]
        if verbose: print("  prep fold", f, round(time.time() - t), "s", flush=True)
    return E, RES


def fitW(ec, xc, nb, ridge=10.0):
    n_ = len(ec); ec = ec.reshape(n_, -1, nb); xc = xc.reshape(n_, -1, nb)
    G = np.einsum("cui,cuj->uij", ec, ec); H = np.einsum("cui,cuj->uij", ec, xc); lam = ridge * np.trace(G, axis1=1, axis2=2) / nb / n_
    I = np.eye(nb)[None] * lam[:, None, None]
    return np.linalg.solve(G + I, H + I)


def appW(ec, W, nb):
    return np.einsum("cui,uij->cuj", ec.reshape(len(ec), -1, nb), W).reshape(len(ec), -1)


def calibrate(E, RES, Ytr, nb, ridge=10.0):
    """E[m] (S,ntest,D) test predictions; RES[m] (S,ntr,D) cross-fitted residuals; Ytr[m] (S,ntr,D) actual train char means.
    Returns calibrated E and RES."""
    E2 = {}; R2 = {}
    for m in E:
        E2[m] = np.zeros_like(E[m], dtype=np.float64); R2[m] = np.zeros_like(RES[m], dtype=np.float64)
        for s in range(E[m].shape[0]):
            y = Ytr[m][s].astype(np.float64); p = y - RES[m][s]; mu = p.mean(0); W = fitW(p - mu, y - y.mean(0), nb, ridge)
            E2[m][s] = y.mean(0) + appW(E[m][s] - mu, W, nb); R2[m][s] = y - (y.mean(0) + appW(p - mu, W, nb))
    return E2, R2


# ----------------------------------------------------------------------------- joint residual model
def lowrank(Cm, k):
    w, V = np.linalg.eigh((Cm + Cm.T) / 2); w = np.clip(w, 0, None)
    if k <= 0: return np.zeros_like(Cm)
    w[:-k] = 0; return (V * w) @ V.T


class Joint:
    """resid_{m,s,c} = rho_{m,c} + delta_{m,s,c}; cov(rho_m) = rank-k + diagonal remainder; cov(delta) = diag Dl[m][s];
    block-mean noise = Sn[m,s]/n. Mice are independent (cross-mouse residual covariance is negligible)."""

    def __init__(s, RES, Sn4, rank=20, fl=1e-4):
        N = RES[MICE[0]].shape[1]
        R = {m: RES[m].astype(np.float64) for m in RES}; s.C = {}
        for m in R:
            c = 0
            for a in range(4):
                for b in range(4):
                    if a != b: c = c + R[m][a].T @ R[m][b] / N
            c = c / 12; c = (c + c.T) / 2
            L = lowrank(c, rank); s.C[m] = L + np.diag(np.clip(np.diag(c - L), 1e-6, None))
        s.Dl = {m: [np.diag(np.clip(np.diag(R[m][a].T @ R[m][a] / N - Sn4[m][a] / 4 - s.C[m]), fl, None)) for a in range(4)] for m in R}

    def K(s, b1, b2, Sn, n):
        assert b1[0] == b2[0]
        k = s.C[b1[0]]
        if b1 == b2: k = k + s.Dl[b1[0]][b1[1]] + Sn[b1] / n[b1]
        return k


def gauss_ll(X, T, V):
    L = np.linalg.cholesky(V); Xw = np.linalg.solve(L, X.T).T; Tw = np.linalg.solve(L, T.T).T
    return Xw @ Tw.T - 0.5 * (Tw ** 2).sum(1)[None] - 0.5 * (Xw ** 2).sum(1)[:, None]


# ----------------------------------------------------------------------------- softassign on the pairwise MRF
def mrf_terms(X, E, J, Sn, n, blocks):
    """joint loglik of a labelling = sum_b u[b][r_b,c] + sum_{a<b} m[a,b][r_a,r_b] + k[c]"""
    K = np.block([[J.K(a, c, Sn, n) for c in blocks] for a in blocks])
    P = np.linalg.inv(K); off = np.cumsum([0] + [X[b].shape[1] for b in blocks]); sl = {b: slice(off[i], off[i + 1]) for i, b in enumerate(blocks)}
    u = {}; m = {}
    for b in blocks:
        Pbb = P[sl[b], sl[b]]; x = X[b]; e = E[b]
        ub = -0.5 * (np.einsum("id,de,ie->i", x, Pbb, x)[:, None] - 2 * (x @ Pbb) @ e.T + np.einsum("id,de,ie->i", e, Pbb, e)[None])
        for a in blocks:
            if a == b: continue
            Pba = P[sl[b], sl[a]]; ub = ub + (x @ Pba) @ E[a].T; m[b, a] = -(x @ Pba) @ X[a].T
        u[b] = ub
    k = 0
    for i, a in enumerate(blocks):
        for b in blocks[i + 1:]: k = k - np.einsum("cd,de,ce->c", E[a], P[sl[a], sl[b]], E[b])
    return u, m, k


def sink(F, T, it=60, v=None):
    L = F / T; v = np.zeros((1, L.shape[1])) if v is None else v
    for _ in range(it):
        uu = -logsumexp(L + v, axis=1, keepdims=True); v = -logsumexp(L + uu, axis=0, keepdims=True)
    return np.exp(L + uu + v), v


def objective(u, m, k, blocks, asg):
    R = len(asg[blocks[0]]); inv = {b: np.argsort(asg[b]) for b in blocks}; tot = k.sum()
    for i, b in enumerate(blocks):
        tot += u[b][inv[b], np.arange(R)].sum()
        for a in blocks[i + 1:]: tot += m[b, a][inv[b], inv[a]].sum()
    return tot


def field(u, m, blocks, b, P):
    F = u[b].copy()
    for a in blocks:
        if a != b: F += m[b, a] @ P[a]
    return F


def onehot(a):
    P = np.zeros((len(a), len(a))); P[np.arange(len(a)), a] = 1; return P


def softassign(u, m, k, blocks, T0=30.0, T1=0.5, steps=60, init=None, Tsnap=1.0, snap=None):
    R = u[blocks[0]].shape[0]; P = {b: np.full((R, R), 1.0 / R) for b in blocks} if init is None else {b: init[b].copy() for b in blocks}
    v = {b: None for b in blocks}
    for T in np.geomspace(T0, T1, steps):
        for b in blocks:
            F = field(u, m, blocks, b, P); P[b], v[b] = sink(F, T, it=30, v=v[b])
        if snap is not None and T >= Tsnap: snap.update({b: P[b].copy() for b in blocks})
    asg = {b: hung(P[b]) for b in blocks}                       # harden: coordinate ascent
    for _ in range(20):
        ch = 0
        for b in blocks:
            F = field(u, m, blocks, b, {a: onehot(asg[a]) for a in blocks}); new = hung(F); ch += (new != asg[b]).sum(); asg[b] = new
        if ch == 0: break
    return asg, P


# ----------------------------------------------------------------------------- data setup + solve
def zs(Zt):
    mu = Zt.mean((1, 2)); sd = Zt.std((1, 2)) + 1e-6
    return (Zt - mu[:, None, None]) / sd[:, None, None]


def setup(nb, cal=True, enc=None, tidx=None, shr=0.3, truth=None):
    """Features, templates and noise models for the real Task-1 blocks.
    enc=None: own Gabor-KRR (cached in WORK/t1/prep_nb{nb}.npz); enc='stack'|'krr0'|...: WORK/pred_{mouse}.npz (nb in 4,5,10).
    tidx: optional subset of the 20 trials (label-free split-half checks)."""
    edges = C.edges_equal(nb); Ftr, Fc = C.imfeats()
    Z = {m: zs(C.feat(C.raw_train(m), edges, 0.375)) for m in MICE}
    if enc is None:
        pf = cfg.work(f"t1/prep_nb{nb}.npz")
        if os.path.exists(pf):
            d = np.load(pf); E = {m: d["E_" + m] for m in MICE}; RES = {m: d["RES_" + m] for m in MICE}
        else:
            E, RES = prepare(Z, np.arange(2748), Fc, Ftr)
            np.savez(pf, **{"E_" + m: E[m] for m in MICE}, **{"RES_" + m: RES[m] for m in MICE})
    else:
        fs = {4: "w4", 5: "b5", 10: "b10"}[nb]; assert fs != "w4", "pred w4 features are not Anscombe/40-250 ms"
        E = {}; RES = {}
        for m in MICE:
            pd = np.load(cfg.work(f"pred_{m}.npz")); assert list(pd[fs + "_edges"]) == edges
            E[m] = pd[f"{fs}_{enc}_cand"].astype(np.float64); RES[m] = np.stack([Z[m][s].mean(1) for s in range(4)]) - pd[f"{fs}_{enc}_cf"]
    if cal: E, RES = calibrate(E, RES, {m: np.stack([Z[m][s].mean(1) for s in range(4)]) for m in MICE}, nb)
    Sn4 = {m: [shrinkcov(np.cov((Z[m][s] - Z[m][s].mean(1, keepdims=True)).reshape(-1, Z[m].shape[3]).T.astype(np.float64)) * 4 / 3, 0.3) for s in range(4)] for m in MICE}
    X = {}; Ed = {}; Sn = {}; n = {}; ids = {}
    for m in MICE:
        for s in range(4):
            Xr, ids[m, s] = C.raw_t1(m, s + 1); x = C.feat(Xr, edges, 0.375).astype(np.float64)
            if tidx is not None: x = x[:, tidx]
            nt = x.shape[1]; mu = x.mean((0, 1)); sd = x.std((0, 1)) + 1e-6; x = (x - mu) / sd      # block z-scored on its own unlabeled trials
            e = E[m][s].astype(np.float64); xm = x.mean(1); off = e.mean(0) - xm.mean(0)             # re-centre on the mean template
            X[m, s] = xm + off; Ed[m, s] = e; n[m, s] = nt
            Sn[m, s] = shrinkcov(np.cov((x - xm[:, None]).reshape(-1, x.shape[2]).T) * nt / (nt - 1), shr)
    return dict(X=X, E=Ed, Sn=Sn, n=n, RES=RES, Sn4=Sn4, ids=ids, truth=truth)


def recal(X, E, asg, bl, ridge=10.0):
    """per-feature affine recalibration of the templates on the block's own assigned rows, shrunk toward identity"""
    E2 = {}
    for b in bl:
        inv = np.argsort(asg[b]); x = X[b][inv]; e = E[b]; ec = e - e.mean(0); xc = x - x.mean(0)
        a = ((ec * xc).sum(0) + ridge * ec.var(0)) / ((ec ** 2).sum(0) + ridge * ec.var(0) + 1e-12)
        E2[b] = x.mean(0) + a * ec
    return E2


def solve(nb=5, cal=True, nrecal=0, enc=None, rank=20, T0=30.0, steps=60, T1=0.5, Tsnap=1.0, warm=4.0, mice=MICE, tidx=None,
          shr=0.3, d=None, log=None, truth=None):
    """returns dict(asg, P, Psnap, ind, ids): per block (mouse, s) hard assignment row -> candidate, final / T=1 marginals,
    per-block-independent Hungarian assignment, sample ids."""
    d = setup(nb, cal=cal, enc=enc, tidx=tidx, shr=shr, truth=truth) if d is None else d
    X, E, Sn, n, truth = d["X"], dict(d["E"]), d["Sn"], d["n"], d["truth"]
    J = Joint({m: d["RES"][m] for m in mice}, d["Sn4"], rank=rank); out = dict(asg={}, P={}, Psnap={}, ind={}, ids=d["ids"])
    ag = (lambda a, bl: " ".join(f"{(a[b] == truth[b]).mean():.3f}" for b in bl)) if truth is not None else (lambda a, bl: "-")
    for m in mice:
        bl = [(m, s) for s in range(4)]
        for b in bl: out["ind"][b] = hung(gauss_ll(X[b], E[b], J.K(b, b, Sn, n)))
        for r in range(nrecal + 1):
            u, mm, k = mrf_terms(X, E, J, Sn, n, bl); snap = {}
            asg, P = softassign(u, mm, k, bl, T0=T0, T1=T1, steps=steps, Tsnap=Tsnap, snap=snap); o1 = objective(u, mm, k, bl, asg); pick = "cold"
            if warm:
                init = {b: sink(gauss_ll(X[b], E[b], J.K(b, b, Sn, n)), warm)[0] for b in bl}; snap2 = {}
                asg2, P2 = softassign(u, mm, k, bl, T0=warm, T1=T1, steps=steps // 2, Tsnap=Tsnap, snap=snap2, init=init)
                o2 = objective(u, mm, k, bl, asg2)
                if o2 > o1: asg, P, snap, o1, pick = asg2, P2, snap2, o2, "warm"
            if log: log(f"  {m} nb{nb} cal{int(cal)} round{r} [{pick}] obj {o1:.0f} | yardstick ind {ag(out['ind'], bl)} | soft {ag(asg, bl)}")
            if r < nrecal: E.update(recal(X, E, asg, bl))
        out["asg"].update(asg); out["P"].update(P); out["Psnap"].update(snap)
    return out


def ensemble(outs):
    """mean of the T=1 softassign marginals over models, Hungarian per block -> P [8,340,340], A [8,340], ids [8,340]"""
    P = np.zeros((8, 340, 340)); A = np.zeros((8, 340), int); ids = np.zeros((8, 340), int)
    for i, b in enumerate(BL):
        P[i] = sum(o["Psnap"][b] for o in outs) / len(outs); A[i] = hung(np.log(P[i] + 1e-12)); ids[i] = outs[0]["ids"][b]
    return P, A, ids
