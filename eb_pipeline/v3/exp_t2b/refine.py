"""Label-free refinement of the target-session glyph position with the self-trained posterior, leave-one-trial-out:
P_i = Sinkhorn posterior from the 3 other trials (templates Tt); score(shift) = variance of the held-out trial explained by a per-feature
regression on P_i @ encoder(shift) (noise-normalised, summed over features). usage: refine.py mouse s t2s_file dx0 dy0"""
from t2s import *
def loo_posts(d, Tt, temp, sub=None):
    xt = d["xt"]; N, R_, D = xt.shape; Sws = 0.5 * d["Sw"] + 0.5 * dg(d["Sw"]); Si3 = tinv(Sws / 3 + np.diag(d["tpost"]) + 0.05 * np.eye(D)); Ps = []
    for i in range(4):
        L = torch.tensor(fmahal(xt[:, [j for j in range(4) if j != i]].mean(1), Tt, Si3) / temp, dtype=torch.float32); Ps.append(tsinkhorn(L, 30).exp())
    return Ps
def shift_score(d, se, Ps, dx, dy):
    xt = d["xt"]; sig = np.diag(d["Sw"]); e = torch.tensor(predict_cf(se, dx, dy), dtype=torch.float32); e = e - e.mean(0); sc = 0.0
    for i in range(4):
        p = (Ps[i] @ e).numpy().astype(np.float64); y = xt[:, i] - xt[:, i].mean(0); p = p - p.mean(0)
        sc += (((p * y).sum(0) ** 2) / ((p ** 2).sum(0) + 1e-9) / sig).sum()
    return sc / 4 / len(xt)
def refine(m, s, d, Tt, x0, temp, rad=1.5, step=0.5, verbose=True):
    se = fit(m, s); Ps = loo_posts(d, Tt, temp); g = np.arange(-rad, rad + 1e-9, step); M = np.zeros((len(g), len(g)))
    for i, dy in enumerate(g):
        for j, dx in enumerate(g): M[i, j] = shift_score(d, se, Ps, x0[0] + dx, x0[1] + dy)
    i, j = np.unravel_index(M.argmax(), M.shape); best = (x0[0] + g[j], x0[1] + g[i])
    if verbose: log(f"   [refine {m} s{s+1}] around {x0} step {step}: best (dx,dy) = {best}; surface x1000 (rows dy, cols dx)\n" + "\n".join("    " + " ".join(f"{v*1000:7.3f}" for v in row) for row in M))
    return best, M
if __name__ == "__main__":
    m, s, f, dx0, dy0 = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
    d = build_s(m, s, (dx0, dy0)); Tt = np.load(f)["Tt"].astype(np.float64); refine(m, s, d, Tt, (dx0, dy0), CFG[m]["temp"])
