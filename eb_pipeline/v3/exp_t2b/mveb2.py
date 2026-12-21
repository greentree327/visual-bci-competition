"""Per-direction EB in the noise-whitened eigenbasis of the encoder-predicted signal: residual-signal variance per direction from
cross-session cross-products (shared across sessions, noise-free), gain g_j = tau_j^2/(tau_j^2 + 1/n)."""
from st import *
def dir_eb(e, ms, Sw, basis_from=None, K=None, c=1.0, es=None):
    """e (N,D) prediction (or es (ns,N,D) per-session predictions); ms (ns,N,D) session means. returns template T (N,D), info"""
    ns, N, D = ms.shape; w, V = teigh(Sw + 1e-3 * np.eye(D)); Wh = V / np.sqrt(w); Wi = (V * np.sqrt(w)).T
    es = np.repeat(e[None], ns, 0) if es is None else es; e = es.mean(0) if e is None else e
    B = (e if basis_from is None else basis_from); Bw = (B - B.mean(0)) @ Wh; le, lv = teigh(Bw.T @ Bw / N); lv = lv[:, ::-1]; le = le[::-1]
    r = np.stack([((ms[k] - es[k]) - (ms[k] - es[k]).mean(0)) @ Wh @ lv for k in range(ns)])     # (ns,N,D) residuals in the basis
    tau = np.zeros(D)
    for k in range(ns):
        for l in range(ns):
            if k != l: tau += (r[k] * r[l]).mean(0)
    tau = np.clip(tau / (ns * (ns - 1)), 0, None); g = tau / (tau + c / (4 * ns))
    if K: g[K:] = 0
    T = e + (r.mean(0) * g) @ lv.T @ Wi
    return T, dict(tau=tau, g=g, sig=le)
if __name__ == "__main__":
    m, s = sys.argv[1], int(sys.argv[2]); b = base(m, s); x = b["xt"].mean(1); N, D = x.shape; truth = np.arange(N); Sw = b["Sw"]; ms = b["ms"]
    Sws = 0.5 * Sw + 0.5 * dg(Sw); Si = tinv(Sws / 4 + 0.05 * np.eye(D)); Si1 = tinv(Sw / 4 + 0.02 * np.eye(D)); ev = lambda T, S_=Si: (fmahal(x, T, S_).argmax(1) == truth).mean()
    for spec in ("mt", "cnn"):
        e = get_enc(m, s, spec, b); d = make(m, s, spec)
        log(f"[mveb2 {m} s{s+1} enc={spec}] enc-only {ev(e):.4f} | scalar EB {ev(d['T']):.4f}")
        for c in (1.0, 2.0):
            for K in (None, 200, 60, 20):
                T, info = dir_eb(e, ms, Sw, K=K, c=c)
                log(f"   per-direction EB c={c} K={K}: top1 {ev(T):.4f} (full-cov LL {ev(T, Si1):.4f}) | gains top-10 dirs {np.round(info['g'][:10], 2).tolist()} #g>.3 {(info['g'] > .3).sum()} #g>.05 {(info['g'] > .05).sum()}")
