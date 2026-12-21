"""Ceiling simulation: responses simulated as template + Gaussian noise N(0, Sw/4) (perfect templates), decoded with the same likelihood.
Also with template signal scaled (signal x g) to see the sensitivity, and with model error of the observed size (white in signal space)."""
from t2b import *
m, s = sys.argv[1], int(sys.argv[2]); d = build(m, s); N, R_, D = d["xt"].shape
x = d["xt"].mean(1); T = d["T"]; truth = np.arange(N); Sw = d["Sw"]; rng = np.random.default_rng(0)
w, V = teigh(Sw); L = (V * np.sqrt(np.clip(w, 0, None))) @ V.T
Si_true = tinv(Sw / 4 + 0.01 * np.eye(D)); Si_use = tinv((0.5 * Sw + 0.5 * dg(Sw)) / 4 + np.diag(d["tpost"]) + 0.05 * np.eye(D))
log(f"[sim {m} s{s+1}] real data top1 {(fmahal(x, T, Si_use).argmax(1) == truth).mean():.4f}")
Tc = T - T.mean(0); nz = rng.standard_normal((N, D)) @ L / 2
log(f"   perfect templates + Gaussian noise Sw/4: top1 true-cov LL {(fmahal(T + nz, T, Si_true).argmax(1) == truth).mean():.4f}, shrunk-cov LL {(fmahal(T + nz, T, Si_use).argmax(1) == truth).mean():.4f}")
# model error: true mean = T + delta, delta = random rotation-mix of other chars' centred templates with variance fraction q
for q in (0.05, 0.12, 0.25):
    P = rng.permutation(N); xs = T + np.sqrt(q) * Tc[P] + nz
    log(f"   + model error = sqrt({q}) x (another char's centred template): top1 {(fmahal(xs, T, Si_use).argmax(1) == truth).mean():.4f}")
# real noise: target-session trial residuals (x_trial - x_mean of that char) carry real noise shape; use half-difference of trial pairs as a real noise sample with cov Sw/4
xt = d["xt"]; nz2 = (xt[:, 0] + xt[:, 1] - xt[:, 2] - xt[:, 3]) / 4
log(f"   perfect templates + REAL noise sample (trial half-difference, cov Sw/4): top1 {(fmahal(T + nz2, T, Si_use).argmax(1) == truth).mean():.4f}")
