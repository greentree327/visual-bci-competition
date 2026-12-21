"""Shift surface. usage: shift1.py mouse s   (s 0..3: held-out training session proxy; 4: real session 5)
encoder = multitask ridge on Gabor PCs, fitted on source-session pooled means, CROSS-FITTED over chars (5 folds) so that every
shift (including 0,0) is scored out-of-sample. Templates = encoder prediction for the shifted glyph only (no trial-mean residual).
label-free objectives: mixLL = mean_r logsumexp_c LL[r,c] - log C ; skLL = mean_r sum_c P[r,c] LL[r,c] + entropy (Sinkhorn free energy)."""
from enc import *
m, s = sys.argv[1], int(sys.argv[2]); rad = int(sys.argv[3]) if len(sys.argv) > 3 else 4
Z, src = data(m, s); S, N, Rr, D = Z.shape; tr = Z[src]; ns = len(src)
pooled = tr.mean((0, 2)).astype(np.float64); x = Z[s].mean(1).astype(np.float64)
res = (tr - tr.mean(2, keepdims=True)).reshape(-1, D); Sw = (res.T @ res).astype(np.float64) / len(res) * Rr / (Rr - 1); del res
SP = shiftpc(); G0 = np.asarray(SP[sidx(0, 0)], np.float64)
mods = [mt_fit(G0[FOLDS != f], pooled[FOLDS != f]) for f in range(5)]
def pred(i):
    A = np.asarray(SP[i], np.float64); e = np.zeros((N, D))
    for f in range(5): e[FOLDS == f] = mt_pred(mods[f], A[FOLDS == f])
    return e
e0 = pred(sidx(0, 0)); n = ns * Rr
tau2 = np.clip(((pooled - e0) ** 2).mean(0) - np.diag(Sw) / n, 1e-3, None)
Si = tinv((0.5 * Sw + 0.5 * dg(Sw)) / Rr + np.diag(tau2) + 0.05 * np.eye(D))
truth = np.arange(N) if s < 4 else None
log(f"[shift1 {m} s{s+1}] encoder-only cross-fitted templates; rows: dy, cols: dx = {-rad}..{rad}")
out = {}
for dy in range(-rad, rad + 1):
    for dx in range(-rad, rad + 1):
        e = pred(sidx(dx, dy)); LL = torch.tensor(mahal(x, e, Si), dtype=torch.float32)
        mix = float((torch.logsumexp(LL, 1) - np.log(N)).mean())
        lp = tsinkhorn(LL.clone(), 12); P = lp.exp(); sk = float(((P * LL).sum(1) - (P * lp).sum(1)).mean())
        r = [mix, sk]
        if truth is not None: r += [float((LL.argmax(1).numpy() == truth).mean()), float(torch.diagonal(LL).mean() - LL.mean()), float((P.argmax(1).numpy() == truth).mean())]
        else: r += [refagree(m, LL.argmax(1).numpy())[0]] if (dx, dy) in ((0, 0),) else [np.nan]
        out[(dx, dy)] = r
names = ["mixLL", "skLL"] + (["top1", "trueLL-meanLL", "sk-top1"] if truth is not None else ["ref-agree(0,0 only)"])
for k, nm in enumerate(names):
    M = np.array([[out[(dx, dy)][k] for dx in range(-rad, rad + 1)] for dy in range(-rad, rad + 1)])
    if nm.endswith("LL"): M = M - out[(0, 0)][k]
    log(f"  {nm}" + (" (relative to (0,0))" if nm.endswith("LL") else "") + "\n" + "\n".join("   " + " ".join(f"{v:8.3f}" for v in row) for row in M))
    if not np.isnan(M).any():
        iy, ix = np.unravel_index(M.argmax(), M.shape); log(f"   argmax {nm}: dx={ix-rad} dy={iy-rad}")
np.save(D_ + f"shift1_{m}_{s}.npy", out, allow_pickle=True)
