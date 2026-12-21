"""Likelihood with model-error covariance proportional to template (signal) covariance: Sigma = Sws/4 + diag(tpost) + kappa * Cov_c(T)."""
from t2b import *
m, s = sys.argv[1], int(sys.argv[2]); d = build(m, s); N, R_, D = d["xt"].shape
x = d["xt"].mean(1); T = d["T"]; truth = np.arange(N); Sw = d["Sw"]; Tc = T - T.mean(0); St = Tc.T @ Tc / N
for a_sw in (0.5, 0.7):
    Sws = a_sw * Sw + (1 - a_sw) * dg(Sw)
    for kap in (0, 0.03, 0.06, 0.1, 0.15, 0.25, 0.4):
        LL = fmahal(x, T, tinv(Sws / 4 + np.diag(d['tpost']) + 0.05 * np.eye(D) + kap * St))
        log(f"[kap {m} s{s+1}] a_sw={a_sw} kappa={kap}: top1 {(LL.argmax(1) == truth).mean():.4f}  mixLL {objectives(LL)[0]:.3f}")
