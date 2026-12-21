"""Diagnostic 2: structure of the template error on a held-out-session proxy and oracle (true-label, cross-fitted over chars) likelihood calibrations."""
from t2b import *
m, s = sys.argv[1], int(sys.argv[2]); d = build(m, s); N, R_, D = d["xt"].shape
x = d["xt"].mean(1); T = d["T"]; truth = np.arange(N); Sw = d["Sw"]
def ev(LL, rows=None):
    ok = LL.argmax(1) == truth; return ok.mean() if rows is None else ok[rows]
for a_sw in (0.3, 0.5, 0.7, 0.9, 1.0):
    Sws = a_sw * Sw + (1 - a_sw) * dg(Sw)
    log(f"[errdiag {m} s{s+1}] baseline a_sw={a_sw}: top1 {ev(fmahal(x, T, tinv(Sws / 4 + np.diag(d['tpost']) + 0.05 * np.eye(D)))):.4f}  (no tpost: {ev(fmahal(x, T, tinv(Sws / 4 + 0.05 * np.eye(D)))):.4f})")
# whitened eigenbasis of noise (0.7S+0.3diag)
Sws = 0.7 * Sw + 0.3 * dg(Sw); w, V = teigh(Sws); Wh = V / np.sqrt(w)          # x @ Wh -> whitened coords (noise ~ I per trial)
E = (x - x.mean(0)) - (T - T.mean(0)); Ew = E @ Wh; C = Ew.T @ Ew / N * 4       # whitened error cov x4: = I if error is pure noise
ce, cv = teigh(C); log(f"   whitened error cov (x4; =1 for pure trial noise) eigenvalues: max {ce[-1]:.2f}, top10 {np.round(ce[::-1][:10], 2).tolist()}, median {np.median(ce):.3f}, min {ce[0]:.3f}, trace/D {ce.mean():.3f}")
Tw = (T - T.mean(0)) @ Wh; St = Tw.T @ Tw / N; se, sv = teigh(St)
log(f"   whitened template (signal) cov eigenvalues: top10 {np.round(se[::-1][:10], 3).tolist()}, median {np.median(se):.4f}, sum {se.sum():.2f}")
# error variance along the top signal directions
pe = ((Ew @ sv[:, ::-1][:, :20]) ** 2).mean(0) * 4; log(f"   error var (x4) along top-20 signal directions: {np.round(pe, 2).tolist()}")
xc = x - x.mean(0); Tc = T - T.mean(0)
res = {k: np.zeros(N, bool) for k in ("fullcov", "fullcov+slopeW", "eig-slope", "sigbasis-slope")}
for f in range(5):
    tr = FOLDS != f; te = ~tr
    Ce = E[tr].T @ E[tr] / tr.sum(); Si = tinv(0.9 * Ce + 0.1 * dg(Ce)); res["fullcov"][te] = ev(fmahal(xc, Tc, Si), te)
    # per-direction slope in eigenbasis of whitened error cov (generalised eigen): coordinates decorrelated for error
    ce_, cv_ = teigh(Ew[tr].T @ Ew[tr] / tr.sum()); B = Wh @ (cv_ / np.sqrt(ce_)); xb = xc @ B; tb = Tc @ B
    b = (xb[tr] * tb[tr]).sum(0) / (tb[tr] ** 2).sum(0); v = ((xb[tr] - b * tb[tr]) ** 2).mean(0)
    LL = -0.5 * (((xb ** 2) / v) @ np.ones((D, 1)) - 2 * (xb / v) @ (b * tb).T + (np.ones((N, 1)) @ ((b * tb) ** 2 / v).sum(1)[None])); res["eig-slope"][te] = ev(LL, te)
    # full-matrix slope: regress xc on Tc (ridge) then full residual cov
    Bm = tsolve(Tc[tr].T @ Tc[tr] + 100 * np.eye(D), Tc[tr].T @ xc[tr]); Tn = Tc @ Bm; E2 = xc[tr] - Tn[tr]; C2 = E2.T @ E2 / tr.sum()
    res["fullcov+slopeW"][te] = ev(fmahal(xc, Tn, tinv(0.9 * C2 + 0.1 * dg(C2))), te)
    # basis that jointly diagonalises error cov and template cov (canonical/LDA directions)
    M = (tb[tr].T @ tb[tr]) / tr.sum(); le, lv = teigh(M); xl = xb @ lv; tl = tb @ lv
    b = (xl[tr] * tl[tr]).sum(0) / (tl[tr] ** 2).sum(0); v = ((xl[tr] - b * tl[tr]) ** 2).mean(0)
    LL = -0.5 * (-2 * (xl / v) @ (b * tl).T + ((b * tl) ** 2 / v).sum(1)[None]); res["sigbasis-slope"][te] = ev(LL, te)
    if f == 0: log(f"   LDA-basis slopes b (top-10 signal dirs) {np.round(b[::-1][:10], 2).tolist()} ; signal var there {np.round(le[::-1][:10], 3).tolist()} ; resid var {np.round(v[::-1][:10], 2).tolist()}; median b {np.median(b):.2f}")
log("   ORACLE (true labels, cross-fitted over chars) top1: " + ", ".join(f"{k} {v.mean():.4f}" for k, v in res.items()))
