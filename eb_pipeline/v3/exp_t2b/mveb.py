"""Multivariate EB (Wiener) template: residual-signal covariance from cross-session cross-covariances (no noise subtraction needed)."""
from t2b import *
m, s = sys.argv[1], int(sys.argv[2]); d = build(m, s); b = base(m, s); N, R_, D = d["xt"].shape
x = d["xt"].mean(1); truth = np.arange(N); Sw = b["Sw"]; ms = b["ms"]; ns = len(ms); n = ns * 4; e = b["e_cf"]; pooled = b["pooled"]
Sws = 0.5 * Sw + 0.5 * dg(Sw)
def ev(T, extra=None):
    Si = tinv(Sws / 4 + (np.diag(extra) if extra is not None else 0) + 0.05 * np.eye(D)); return (fmahal(x, T, Si).argmax(1) == truth).mean()
log(f"[mveb {m} s{s+1}] scalar-EB template top1 {ev(b['T0'], b['tpost']):.4f} | encoder only {ev(e):.4f} | pooled means only {ev(pooled):.4f}")
r = ms - e[None]; r = r - r.mean(1, keepdims=True)
Sr = 0
for k in range(ns):
    for l in range(ns):
        if k != l: Sr = Sr + r[k].T @ r[l] / N
Sr = Sr / (ns * (ns - 1)); Sr = (Sr + Sr.T) / 2
for a_n in (1.0, 0.7, 0.5):
    Sn = a_n * Sw + (1 - a_n) * dg(Sw); w, V = teigh(Sn); Wh = V / np.sqrt(w); Wi = (V * np.sqrt(w)).T     # whitened coords y = x@Wh ; back x = y@Wi
    St = Wh.T @ Sr @ Wh; le, lv = teigh(St)
    if a_n == 1.0: log(f"   whitened residual-signal cov eigenvalues (noise=1/trial): top12 {np.round(le[::-1][:12], 3).tolist()}, #>1/{n} = {(le > 1 / n).sum()}, #>0.02 = {(le > 0.02).sum()}, min {le[0]:.3f}")
    rp = (pooled - e); rp = rp - rp.mean(0)
    for c in (1.0, 0.5, 2.0):
        for kmax in (D, 100, 40):
            g = np.clip(le, 0, None) / (np.clip(le, 0, None) + c / n); g[:D - kmax] = 0
            T = e + ((rp @ Wh @ lv) * g) @ lv.T @ Wi
            log(f"   a_n={a_n} noise-scale c={c} kmax={kmax}: top1 {ev(T):.4f}")
