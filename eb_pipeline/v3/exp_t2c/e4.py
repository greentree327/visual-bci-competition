"""E4 (clean proxy, target = train session 4, session-4-blind in-sample ensemble): item 4 position/time-specific residual transfer,
item 6 label-free transform vs labelled optimum.  usage: e4.py MOUSE TAG(final.SETS key) STAGE(res|delta)"""
from st2c import *
import final as F
m, tag, stage = sys.argv[1], sys.argv[2], sys.argv[3]; t = 3; files = F.SETS[tag][0]
d = load(m, t); p = prep(m, t, tag + "_blind", files, False); ns = 3; h = p["h"]; g = np.load(D_ + f"cache/g2_{m}_{t}.npz"); x = d["xt"].mean(1); truth = d["truth"]; WR = F.WR
Es = (1 - WR) * p["own"] + WR * g["ridge_src"].astype(np.float64); Et = (1 - WR) * p["E"][:ns].mean(0) + WR * g["ridge_t"].astype(np.float64); res = d["Y"] - Es
L = whitener(d["C"], h); ev = lambda T: fmt(metrics(loglik(x, T, L), truth, Ts=(1.5,)))
if stage == "res":
    D = res.shape[2]; U = D // 5; sigk = d["V"] / 4                                   # [3, D] noise variance of a 4-trial session mean
    cov = np.array([[(res[a] * res[b]).mean() for b in range(ns)] for a in range(ns)])
    log(f"[e4 {m} {tag}] source residual cross-products (mean over chars, dims), sessions 1-3:\n{np.round(cov, 4)}\n   noise/4 per session {np.round(sigk.mean(1), 4).tolist()}")
    th = p["th"]; pos = np.concatenate([th[:, :2], p["delta"][None, :2]]); dist = np.sqrt(((pos[:, None] - pos[None]) ** 2).sum(-1))
    log(f"[e4 {m} {tag}] positions (dx,dy) sessions 1-3 + target(label-free): {np.round(pos, 2).tolist()}; pairwise px distances 12 {dist[0,1]:.1f} 13 {dist[0,2]:.1f} 23 {dist[1,2]:.1f} | to target {np.round(dist[3,:3], 1).tolist()}")
    # DIAGNOSTIC ONLY (uses target labels): how well does each source residual predict the target residual?
    inv = np.argsort(truth); rt = x[inv] - (Et - Et.mean(0)); rt = rt - rt.mean(0)
    log(f"[e4 {m} {tag}] ORACLE DIAGNOSTIC cross-product of the labelled target residual with source residual k: {[round(float((rt * (res[k] - res[k].mean(0))).mean()), 4) for k in range(ns)]}")
    tau2 = np.maximum(np.mean([(res[a] * res[b]).mean(0) for a in range(ns) for b in range(ns) if a < b], 0), 0)
    def gp(K, kt, s=1.0):
        """per-dim GP posterior mean of the target residual: cov(res_a,res_b) = tau2*K_ab + delta_ab sig_a, cov(target,res_a) = tau2*kt_a"""
        out = np.zeros_like(res[0])
        for dd in range(D):
            S = s * tau2[dd] * K + np.diag(sigk[:, dd]); w = np.linalg.solve(S, s * tau2[dd] * kt); out[:, dd] = res[:, :, dd].T @ w
        return out
    one = np.ones((3, 3))
    log(f"[e4 {m} {tag}] exchangeable (current recipe): {ev(Et + gp(one, np.ones(3)))}")
    for rho in (0.8, 0.6, 0.4):   # time kernel rho^|gap|, sessions 1,2,3 -> target 4
        K = rho ** np.abs(np.subtract.outer(np.arange(3), np.arange(3))); kt = rho ** (3 - np.arange(3)); kt = kt / kt.max() * 1.0
        log(f"[e4 {m} {tag}] time kernel rho={rho} (target-nearest session weight 1): {ev(Et + gp(K, kt))}")
    for ell in (3.0, 6.0, 12.0):  # position kernel
        Kf = np.exp(-dist ** 2 / (2 * ell ** 2)); K = Kf[:3, :3]; kt = Kf[3, :3]
        log(f"[e4 {m} {tag}] position kernel ell={ell}px: {ev(Et + gp(K, kt))}  (kt {np.round(kt, 2).tolist()})")
    # learned on the sources: per-unit leave-one-source-out regression res_a ~ c * mean(res_b, res_c)  -> per-unit shrinkage (instead of per-dim EB)
    cs = np.zeros((ns, U))
    for a in range(ns):
        o = [k for k in range(ns) if k != a]; rb = res[o].mean(0).reshape(-1, U, 5); ra = res[a].reshape(-1, U, 5); cs[a] = (rb * ra).sum((0, 2)) / ((rb ** 2).sum((0, 2)) + 1e-9)
    c2 = cs.mean(0); c3 = 1.5 * c2 / (1 + 0.5 * c2)   # 2-source slope -> 3-source slope under the exchangeable model (G_n = n g/(1+(n-1) g), g = c2/(2-c2))
    log(f"[e4 {m} {tag}] learned per-unit leave-one-source-out slope: median {np.median(c2):.3f} (10-90% {np.percentile(c2,10):.3f}-{np.percentile(c2,90):.3f}); per held-out session medians {np.round(np.median(cs,1),3).tolist()}")
    log(f"[e4 {m} {tag}] per-unit learned slope (extrapolated to 3 sources) * rbar: {ev(Et + np.repeat(np.clip(c3, 0, 1), 5) * res.mean(0))}")
    # learned per-unit, per-source weights: res_a ~ sum_b w[a,b] res_b; apply the weights of the held-out source nearest to the target in position
    for a in range(ns):
        o = [k for k in range(ns) if k != a]; W = np.zeros((U, 2))
        for u in range(U):
            Xr = res[o][:, :, u * 5:(u + 1) * 5].reshape(2, -1).T; W[u] = np.linalg.solve(Xr.T @ Xr + 1e-3 * len(Xr) * np.eye(2), Xr.T @ res[a][:, u * 5:(u + 1) * 5].reshape(-1))
        log(f"[e4 {m} {tag}]    held-out source {a+1}: median per-unit weights of sources {[k+1 for k in o]} = {np.round(np.median(W, 0), 3).tolist()}")
if stage == "delta":
    enc = EncSet(files, False); mi = d["mi"]; dl = p["delta"]; rows = []
    for off in ([0, 0, 0], [0.5, 0, 0], [-0.5, 0, 0], [0, 0.5, 0], [0, -0.5, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 0.04], [0, 0, -0.04], [0, 0, 0.08], [0, 0, -0.08]):
        T = enc.common(mi, dl + np.array(off), readouts=[None])[0]; sc, LL = mixll(x, T, L); rows.append((off, sc, float((LL.argmax(1) == truth).mean())))
        log(f"[e4 {m} {tag}] delta offset {off}: label-free mixLL {sc:.4f} | labelled top1 (shared readout, encoder only) {rows[-1][2]:.4f}")
    b1 = max(rows, key=lambda r: r[1]); b2 = max(rows, key=lambda r: r[2]); log(f"[e4 {m} {tag}] label-free optimum offset {b1[0]} (top1 {b1[2]:.4f}); labelled optimum offset {b2[0]} (top1 {b2[2]:.4f})")
