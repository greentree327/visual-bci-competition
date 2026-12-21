"""Oracle (true labels, cross-fitted over chars): delta fitted in the noise-whitened signal eigenbasis, top-K directions, per-direction ridge."""
from t2b import *
m, s = sys.argv[1], int(sys.argv[2]); d = build(m, s); N, R_, D = d["xt"].shape; nb = 5; U = D // nb
x = d["xt"].mean(1); T = d["T"]; G = d["G2"]; Gc = G - G.mean(0); truth = np.arange(N); Sw = d["Sw"]
Sws = 0.5 * Sw + 0.5 * dg(Sw); Si = tinv(Sws / 4 + np.diag(d["tpost"]) + 0.05 * np.eye(D))
w, V = teigh(Sw + 1e-3 * np.eye(D)); Wh = V / np.sqrt(w); Wi = (V * np.sqrt(w)).T
Tw = (T - T.mean(0)) @ Wh; le, lv = teigh(Tw.T @ Tw / N); lv = lv[:, ::-1]; le = le[::-1]; B = Wh @ lv; Bi = lv.T @ Wi     # coords = (.)@B ; back = (.)@Bi
log(f"[oracle2 {m} s{s+1}] baseline {(fmahal(x, T, Si).argmax(1) == truth).mean():.4f}")
K800 = G.shape[1]
for K, lam, pw in ((20, 1e5, 0), (20, 2e4, 0), (60, 1e5, 0), (60, 2e4, 0), (60, 5e3, 0), (200, 2e4, 0), (60, 2e4, 1), (200, 2e4, 1), (670, 1e5, 1), (670, 3e4, 1)):
    ok = np.zeros(N, bool)
    for f in range(5):
        tr = FOLDS != f; te = ~tr; Tb, Y = T[tr], x[tr]; tc = Tb - Tb.mean(0); yc = Y - Y.mean(0)
        a = np.repeat((tc * yc).reshape(len(tc), U, nb).sum((0, 2)) / (tc ** 2).reshape(len(tc), U, nb).sum((0, 2)), nb)
        b0 = Y.mean(0) - a * Tb.mean(0); new = b0 + a * T; r0 = (Y - new[tr]) @ B[:, :K]
        GtG = Gc[tr].T @ Gc[tr]
        if pw:   # per-direction lam proportional to 1/signal variance (prior: drift variance proportional to signal variance)
            ev_, Q = teigh(GtG); GtR = Q.T @ (Gc[tr].T @ r0); lams = lam * le[0] / np.clip(le[:K], 1e-4, None)
            W = Q @ (GtR / (ev_[:, None] + lams[None, :]))
        else: W = tsolve(GtG + lam * np.eye(K800), Gc[tr].T @ r0)
        new = new + (Gc @ W) @ Bi[:K]; ok[te] = (fmahal(x, new, Si).argmax(1) == truth)[te]
    log(f"   oracle whitened-signal-basis delta K={K} lam={lam:g} {'lam_j~1/sig_j' if pw else 'uniform'}: held-out-char top1 {ok.mean():.4f}")
