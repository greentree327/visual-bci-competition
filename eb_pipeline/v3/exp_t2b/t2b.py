"""T2B core: shift-aware build + (exp_t2) leave-one-trial-out self-training.
build(m, s, dx, dy, rho): s=0..3 held-out-session proxy (fit on other 3), s=4 real session 5 (fit on 4).
 template T = e(shifted glyph) + rho * (T0 - e(unshifted glyph)),  T0 = EB template of the unshifted glyph (cross-fitted encoder shrunk to trial means)
"""
from enc import *
from selftrain import self_train
def feats_at(dx, dy):
    """PC features for a (possibly fractional) shift: bilinear blend of integer-shift features (energy maps are ~bilinear in sub-pixel shifts)"""
    SP = shiftpc(); x0, y0 = int(np.floor(dx)), int(np.floor(dy)); fx, fy = dx - x0, dy - y0; out = 0
    for (xx, wx) in ((x0, 1 - fx), (x0 + 1, fx)):
        for (yy, wy) in ((y0, 1 - fy), (y0 + 1, fy)):
            if wx * wy > 1e-9: out = out + wx * wy * np.asarray(SP[sidx(xx, yy)], np.float64)
    return out
_C = {}
def base(m, s, bins="b5"):
    """everything that does not depend on the shift"""
    key = (m, s, bins)
    if key in _C: return _C[key]
    cp = D_ + f"base_{m}_{s}_{bins}.pkl"
    if os.path.exists(cp):
        import pickle; _C[key] = pickle.load(open(cp, "rb")); return _C[key]
    Z, src = data(m, s, bins); S, N, Rr, D = Z.shape; tr = Z[src]; ns = len(src); n = ns * Rr
    pooled = tr.mean((0, 2)).astype(np.float64)
    res = (tr - tr.mean(2, keepdims=True)).reshape(-1, D); Sw = (res.T @ res).astype(np.float64) / len(res) * Rr / (Rr - 1); sig = np.diag(Sw); del res
    A0 = feats_at(0, 0)
    e_cf = np.zeros((N, D))
    for f in range(5): e_cf[FOLDS == f] = mt_pred(mt_fit(A0[FOLDS != f], pooled[FOLDS != f]), A0[FOLDS == f])
    mod = mt_fit(A0, pooled)
    tau2 = np.clip(((pooled - e_cf) ** 2).mean(0) - sig / n, 1e-5, None); k_ = tau2 / (tau2 + sig / n)
    T0 = e_cf + k_ * (pooled - e_cf)
    G20 = (A0 - mod["a0"]) @ mod["M"]; G2c = G20 - G20.mean(0)
    Hd = tsolve(G2c.T @ G2c + 50000.0 * np.eye(G2c.shape[1]), G2c.T)
    Wdev = np.stack([Hd @ (tr[k].mean(1).astype(np.float64) - pooled) for k in range(ns)])   # (ns,K,D)
    _C[key] = dict(xt=Z[s].astype(np.float64), src=src, ms=tr.mean(2).astype(np.float64), pooled=pooled, Sw=Sw, mod=mod, e_cf=e_cf, tau2=tau2, k=k_, T0=T0, g2mean=G20.mean(0), Wdev=Wdev,
                   e_full0=mt_pred(mod, A0), tpost=tau2 * (1 - k_))
    import pickle; pickle.dump(_C[key], open(cp, "wb"))
    return _C[key]
def build(m, s, dx=0.0, dy=0.0, rho=1.0, bins="b5"):
    b = base(m, s, bins); mod = b["mod"]; A = feats_at(dx, dy)
    e_s = mt_pred(mod, A); T = e_s + rho * (b["T0"] - b["e_full0"])
    G2 = (A - mod["a0"]) @ mod["M"]; G2c = G2 - b["g2mean"]
    devs = np.stack([G2c @ W for W in b["Wdev"]])
    return dict(T=T, e=e_s, tpost=b["tpost"], Sw=b["Sw"], xt=b["xt"], G2=G2, devs=devs)
def ll0(d, a_sw=0.5, ridge=0.05, extra=0.0):
    D = d["T"].shape[1]; Si = tinv((a_sw * d["Sw"] + (1 - a_sw) * dg(d["Sw"])) / 4 + np.diag(d["tpost"] + extra) + ridge * np.eye(D))
    return mahal(d["xt"].mean(1), d["T"], Si)
def objectives(LL, T=1.0):
    L = torch.tensor(LL) / T; N = L.shape[0]
    mix = float((torch.logsumexp(L, 1) - np.log(N)).mean()); lp = tsinkhorn(L.clone(), 40); P = lp.exp()
    sk = float(((P * L).sum(1) - (P * lp).sum(1)).mean()); return mix, sk, P.numpy()
CFG = {"mice1": dict(rounds=10, lam=500000.0, mode="loo", temp=2.0, gk=0.05, dev_ridge=30.0, devs=True),
       "mice2": dict(rounds=5, lam=1000000.0, mode="loo", temp=1.0, gain="none", dev_ridge=300.0, devs=True)}
def run_st(m, d, truth=None, **over):
    kw = dict(CFG[m]); kw.update(over); usedev = kw.pop("devs")
    LL, Tt, hist = self_train(d["xt"], d["T"], d["G2"], d["Sw"], d["tpost"], nb=5, truth=truth, verbose=0, devs=d["devs"] if usedev else None, **kw)
    return LL, Tt, hist
