"""Template comparison on a held-out-session proxy (top-1, 2748-way, standard Gaussian LL, before self-training).
External encoders = exp_enc pred_{mouse}.npz b5_*_cf: cross-fitted over chars; only readouts of the SOURCE sessions k != s are used.
(caveat: the CNN core/shared readout was trained with session-s responses of OTHER chars; krr/krr0 are fitted per session -> fully clean.)"""
from t2b import *
m, s = sys.argv[1], int(sys.argv[2]); b = base(m, s); x = b["xt"].mean(1); N, D = x.shape; truth = np.arange(N); Sw = b["Sw"]; pooled = b["pooled"]; src = b["src"]; n = len(src) * 4
Sws = 0.5 * Sw + 0.5 * dg(Sw); sig = np.diag(Sw)
def ev(T, extra=None):
    Si = tinv(Sws / 4 + (np.diag(extra) if extra is not None else 0) + 0.05 * np.eye(D)); return (fmahal(x, T, Si).argmax(1) == truth).mean()
def eb(e):
    tau2 = np.clip(((pooled - e) ** 2).mean(0) - sig / n, 1e-5, None); k = tau2 / (tau2 + sig / n); return e + k * (pooled - e), tau2 * (1 - k), 1 - (tau2.sum() / np.clip((pooled.var(0) - sig / n), 1e-5, None).sum())
P = np.load(f"/home/user/work/exp_enc/pred_{m}.npz"); encs = {"mt_cf": b["e_cf"]}
for k in ("krr0", "krr", "cnn", "stack"): encs[k] = P[f"b5_{k}_cf"][src].mean(0).astype(np.float64)
encs["stack+mt"] = 0.7 * encs["stack"] + 0.3 * encs["mt_cf"]; encs["cnn.6+mt.4"] = 0.6 * encs["cnn"] + 0.4 * encs["mt_cf"]; encs["cnn.4+krr.3+mt.3"] = 0.4 * encs["cnn"] + 0.3 * encs["krr"] + 0.3 * encs["mt_cf"]
for k, e in encs.items():
    T, tp, fev = eb(e); log(f"[tmpl {m} s{s+1}] {k:18s}: FEV(pooled src) {fev:.3f} | enc-only top1 {ev(e):.4f} | scalar-EB top1 {ev(T, tp):.4f}")
