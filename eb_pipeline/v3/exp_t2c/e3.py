"""E3: clean proxy (target s4): cross-fitted vs in-sample session-blind CNN templates, per-unit-bin re-stack. usage: e3.py MOUSE"""
from st2c import *
m = sys.argv[1]; t = 3; d = load(m, t); x = d["xt"].mean(1); truth = d["truth"]; ns = 3
pi = prep(m, t, "in1", [E2 + "nos4_f-1_s0.pt"], False); pc = prep(m, t, "cf1", [D_ + f"models/nos4cf_f{f}_s0.pt" for f in range(5)], True)
g = np.load(D_ + f"cache/g2_{m}_{t}.npz"); rt = g["ridge_t"].astype(np.float64); rs = g["ridge_src"].astype(np.float64); h = pi["h"]; sig = d["V"].mean(0) / 12; Y = d["Y"]
log(f"[e3 {m}] label-free delta: in-sample {np.round(pi['delta'], 3).tolist()} cross-fitted {np.round(pc['delta'], 3).tolist()}")
def eb(Et, Es):
    r = Y - Es; tau2 = np.maximum(np.mean([(r[a] * r[b]).mean(0) for a in range(ns) for b in range(ns) if a < b], 0), 0); G = tau2 / (tau2 + sig); return Et + G * r.mean(0), G.mean()
def ev(nm, T, hv=h):
    LL = loglik(x, T, whitener(d["C"], hv)); log(f"[e3 {m} s4] {nm}: {fmt(metrics(LL, truth, Ts=(1.5,)))}")
Ei, Oi = pi["E"][:ns].mean(0), pi["own"]; Ec, Oc = pc["E"][:ns].mean(0), pc["own"]
# honest model-error variance of the cross-fitted blind encoder on the source sessions
hc = np.maximum(np.mean([((Y[k] - Oc[k]) ** 2).mean(0) - d["V"][k] / 4 for k in range(ns)], 0), 0.01); log(f"[e3 {m}] h: non-blind cf scale {h.mean():.4f}, blind cf (honest) {hc.mean():.4f}")
ev("in-sample CNN, encoder only", Ei); ev("cross-fitted CNN, encoder only", Ec); ev("cross-fitted CNN, encoder only, honest h", Ec, hc)
T, G = eb(Ei, Oi); ev(f"in-sample CNN + EB residual (mean G {G:.3f})", T); T, G = eb(Ec, Oc); ev(f"cross-fitted CNN + EB residual (mean G {G:.3f})", T); ev(f"cross-fitted CNN + EB residual, honest h", T, hc)
T, G = eb(0.5 * (Ei + Ec), 0.5 * (Oi + Oc)); ev(f"mean(in-sample, cf) + EB (mean G {G:.3f})", T)
# per-unit-bin re-stack: Y_s[:, d] ~ a_d * cfCNN_s[:, d] + b_d * ridge_s[:, d] (stacked over source sessions; centred per session), ridge 1e-3 * n
def restack(regs_src, regs_t, lam=10.0):
    K = len(regs_src); Xs = np.stack([np.concatenate([R[k] - R[k].mean(0) for k in range(ns)]) for R in regs_src], -1)      # (3N, D, K)
    Yc = np.concatenate([Y[k] - Y[k].mean(0) for k in range(ns)]); W = np.zeros((Xs.shape[1], K))
    for dd in range(Xs.shape[1]):
        A = Xs[:, dd]; W[dd] = np.linalg.solve(A.T @ A + lam * np.eye(K), A.T @ Yc[:, dd])
    Tt = sum(W[:, j] * (regs_t[j] - regs_t[j].mean(0)) for j in range(K)); Ss = np.stack([sum(W[:, j] * (regs_src[j][k] - regs_src[j][k].mean(0)) for j in range(K)) for k in range(ns)])
    return Tt, Ss, W
Tt, Ss, W = restack([Oc, rs], [Ec, rt]); log(f"[e3 {m}] re-stack [cf CNN, shift-aware ridge] weights: median {np.round(np.median(W, 0), 3).tolist()} 10-90% CNN {np.percentile(W[:,0],10):.2f}-{np.percentile(W[:,0],90):.2f}")
ev("re-stack [cfCNN, ridge], encoder only", Tt); T, G = eb(Tt, Ss + (Y.mean(1, keepdims=True))); ev(f"re-stack [cfCNN, ridge] + EB (mean G {G:.3f})", T)
Tt1, Ss1, W1 = restack([Oc], [Ec]); log(f"[e3 {m}] slope-only calibration of cf CNN: median slope {np.median(W1):.3f}"); T, G = eb(Tt1, Ss1 + Y.mean(1, keepdims=True)); ev(f"slope-calibrated cfCNN + EB (mean G {G:.3f})", T)
# apply the cf-derived per-dim weights to IN-SAMPLE predictions is not meaningful (in-sample slope ~1); instead blend templates:
Tb, Gb_ = eb(0.8 * Ei + 0.2 * rt, 0.8 * Oi + 0.2 * rs); ev("0.8 in-sample CNN + 0.2 ridge + EB", Tb)
T2, _ = eb(Tt, Ss + Y.mean(1, keepdims=True)); ev("mean of (0.8 in + 0.2 ridge + EB) and (re-stack cf + EB)", 0.5 * (Tb - Tb.mean(0)) + 0.5 * (T2 - T2.mean(0)))
Tm, G = eb(0.4 * Ei + 0.4 * Ec + 0.2 * rt, 0.4 * Oi + 0.4 * Oc + 0.2 * rs); ev(f"0.4 in + 0.4 cf + 0.2 ridge + EB (mean G {G:.3f})", Tm)
