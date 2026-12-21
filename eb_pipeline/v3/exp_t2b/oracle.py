"""Diagnostic: how good can the self-training function class get with TRUE labels (cross-fitted over chars)?
usage oracle.py mouse s.  Fit on 4/5 of the target chars with true labels, evaluate 2748-way top-1 on the other 1/5 rows."""
from t2b import *
m, s = sys.argv[1], int(sys.argv[2]); d = build(m, s); N, R_, D = d["xt"].shape; nb = 5; U = D // nb
x = d["xt"].mean(1); T = d["T"]; G = d["G2"]; Gc = G - G.mean(0); devs = d["devs"]; truth = np.arange(N)
Sws = 0.5 * d["Sw"] + 0.5 * dg(d["Sw"])
def top1(Tn, extra, rows=None):
    Si = tinv(Sws / 4 + np.diag(extra) + 0.05 * np.eye(D)); LL = mahal(x, Tn, Si); ok = LL.argmax(1) == truth
    return ok.mean() if rows is None else ok[rows]
log(f"[oracle {m} s{s+1}] baseline top1 {top1(T, d['tpost']):.4f}")
for name, lam, usedev, full in (("gain+dev+delta lam5e5", 5e5, 1, 0), ("gain+dev+delta lam1e5", 1e5, 1, 0), ("gain+dev+delta lam2e4", 2e4, 1, 0), ("gain+delta lam1e5", 1e5, 0, 0), ("fullmap(ridge 300)+delta lam1e5", 1e5, 0, 1)):
    ok = np.zeros(N, bool); rv = 0
    for f in range(5):
        tr = FOLDS != f; Tb, Y = T[tr], x[tr]; tc = Tb - Tb.mean(0); yc = Y - Y.mean(0)
        if full:
            Bm = tsolve(tc.T @ tc + 300 * np.eye(D), tc.T @ yc); new = Y.mean(0) + (T - Tb.mean(0)) @ Bm; r0 = Y - new[tr]
        else:
            a = np.repeat((tc * yc).reshape(len(tc), U, nb).sum((0, 2)) / (tc ** 2).reshape(len(tc), U, nb).sum((0, 2)), nb)
            b = Y.mean(0) - a * Tb.mean(0); new = b + a * T; r0 = Y - new[tr]
        if usedev:
            for u in range(U):
                sl = slice(u * nb, (u + 1) * nb); Xr = devs[:, tr][:, :, sl].reshape(len(devs), -1).T
                c = np.linalg.solve(Xr.T @ Xr + 30 * np.eye(len(devs)), Xr.T @ r0[:, sl].reshape(-1)); new[:, sl] += np.tensordot(c, devs[:, :, sl], 1)
            r0 = Y - new[tr]
        W = tsolve(Gc[tr].T @ Gc[tr] + lam * np.eye(G.shape[1]), Gc[tr].T @ r0); new = new + Gc @ W
        te = ~tr; resid = x[te] - new[te]; rv += (resid ** 2).mean(0) / 5
        ok[te] = top1(new, d["tpost"], te)
    # same with model-error variance re-estimated from held-out residuals (per feature): rv - sig/4
    log(f"   oracle[{name}]: held-out-char top1 {ok.mean():.4f} | held-out resid var / (noise var/4): median {np.median(rv / (np.diag(d['Sw']) / 4)):.3f}; baseline resid ratio {np.median(((x - T) ** 2).mean(0) / (np.diag(d['Sw']) / 4)):.3f}")
