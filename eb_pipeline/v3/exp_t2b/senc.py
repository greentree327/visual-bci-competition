"""Shift-aware multitask-ridge encoder: every training session k has its own glyph position (dx_k, dy_k); the encoder is fitted on
(features of the glyph shifted to session k's position, session-k char means) stacked over the source sessions.
Session shifts are found by alternating labelled scans (fold-0 held-out chars, encoder fitted on the other chars), gauge: mean shift = 0.
fit(m, s) -> dict(shifts (ns,2) [dx,dy], mods (5 fold models + full), ecf (ns,N,D) cross-fitted per-session predictions, slope b, h)
predict(mod, dx, dy) -> (N,D)."""
from t2b import *
import pickle
SP = shiftpc()
def feats_clip(dx, dy): return feats_at(float(np.clip(dx, -4, 3.999)), float(np.clip(dy, -4, 3.999)))
def stack_fit(ms, shifts, rows, lam1=5000.0, lam2=50000.0):
    A = np.concatenate([feats_clip(*shifts[k])[rows] for k in range(len(ms))]); Y = np.concatenate([ms[k][rows] for k in range(len(ms))])
    return mt_fit(A, Y, lam1 * len(ms), lam2 * len(ms))
def scan(mod, y, rows, Sih, rad=4):
    """labelled scan: whitened SSE of y[rows] (N',D) vs prediction at integer shifts; returns sub-pixel argmin (dx,dy) and surface"""
    M = np.zeros((2 * rad + 1, 2 * rad + 1)); yw = (y[rows] - y[rows].mean(0)) @ Sih
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            p = mt_pred(mod, np.asarray(SP[sidx(dx, dy)][rows], np.float64)); M[dy + rad, dx + rad] = -(((p - p.mean(0)) @ Sih - yw) ** 2).sum() / len(yw)
    return subpix(M, rad), M
def subpix(M, rad):
    i, j = np.unravel_index(M.argmax(), M.shape); o = []
    for ax, k in ((1, j), (0, i)):
        if 0 < k < M.shape[ax] - 1:
            a, b, c = (M[i, k - 1], M[i, k], M[i, k + 1]) if ax == 1 else (M[k - 1, j], M[k, j], M[k + 1, j])
            o.append(k - rad + 0.5 * (a - c) / (a - 2 * b + c - 1e-12))
        else: o.append(float(k - rad))
    return np.array(o)   # dx, dy
# initial per-session positions (dx,dy) from /home/user/work/exp_enc2/SHIFTS.md v3 (labelled STN-gauge scan of our own ENC2 stream)
INIT = {"mice1": [(-4.0, 0.9), (-1.5, 2.1), (3.1, -2.4), (1.5, -0.2)], "mice2": [(0.4, -2.6), (-0.5, 2.6), (0.2, -0.7), (0.0, 0.3)]}
def fit(m, s, iters=4, verbose=True, init=True):
    cp = D_ + f"senc_{m}_{s}.pkl"
    if os.path.exists(cp): return pickle.load(open(cp, "rb"))
    b = base(m, s); ms = b["ms"]; ns, N, D = ms.shape; Sw = b["Sw"]
    w, V = teigh((0.5 * Sw + 0.5 * dg(Sw)) / 4 + 0.05 * np.eye(D)); Sih = (V / np.sqrt(w)) @ V.T
    tr0 = FOLDS != 0; te0 = ~tr0; shifts = np.zeros((ns, 2))
    if init: shifts = np.array([INIT[m][k] for k in b["src"] if k < 4]); shifts = np.clip(shifts - shifts.mean(0), -3.9, 3.9)
    for it in range(iters):
        mod = stack_fit(ms, shifts, tr0); new = np.zeros_like(shifts); sc = []
        for k in range(ns):
            new[k], M = scan(mod, ms[k], te0, Sih); sc.append((M.max(), M[4, 4]))
        # the scan is relative to where the model placed session k (its own current shift): absolute = found (features are absolute positions)
        new = new - new.mean(0); 
        if verbose: log(f"   [senc {m} s{s+1}] iter {it}: session shifts (dx,dy) {np.round(new, 2).tolist()} | -wSSE best/at0 per session {np.round(sc, 3).tolist()}")
        if np.abs(new - shifts).max() < 0.15: shifts = new; break
        shifts = new
    mods = [stack_fit(ms, shifts, FOLDS != f) for f in range(5)] + [stack_fit(ms, shifts, np.ones(N, bool))]
    ecf = np.zeros((ns, N, D))
    for k in range(ns):
        A = feats_clip(*shifts[k])
        for f in range(5): ecf[k][FOLDS == f] = mt_pred(mods[f], A[FOLDS == f])
    out = dict(shifts=shifts, mods=mods, ecf=ecf); pickle.dump(out, open(cp, "wb")); return out
def predict_cf(se, dx, dy):
    A = feats_clip(dx, dy); e = np.zeros((len(A), se["ecf"].shape[2]))
    for f in range(5): e[FOLDS == f] = mt_pred(se["mods"][f], A[FOLDS == f])
    return e
if __name__ == "__main__":
    m, s = sys.argv[1], int(sys.argv[2]); b = base(m, s); se = fit(m, s); ms = b["ms"]; ns, N, D = ms.shape; Sw = b["Sw"]; sig = np.diag(Sw)
    x = b["xt"].mean(1); pooled = b["pooled"]; n = ns * 4; Sws = 0.5 * Sw + 0.5 * dg(Sw)
    fev = lambda e, y, nn: 1 - (((y - e) ** 2).mean(0) - sig / nn).sum() / np.clip(y.var(0) - sig / nn, 1e-6, None).sum()
    log(f"[senc {m} s{s+1}] shifts (dx,dy) per source session {np.round(se['shifts'], 2).tolist()} | per-session cross-fitted FEV shift-aware {[round(fev(se['ecf'][k], ms[k], 4), 3) for k in range(ns)]} vs pooled-fit {[round(fev(b['e_cf'], ms[k], 4), 3) for k in range(ns)]}")
    # slope / model-error calibration on sources (cross-fitted, labelled)
    E = se["ecf"].reshape(-1, D); Y = ms.reshape(-1, D); Ec = E - E.mean(0); Yc = Y - Y.mean(0); bsl = (Ec * Yc).sum(0) / (Ec ** 2).sum(0); h = np.clip(((Yc - bsl * Ec) ** 2).mean(0) - sig / 4, 1e-4, None)
    Si = tinv(Sws / 4 + np.diag(h) + 0.05 * np.eye(D)); rad = 4; out = np.zeros((2 * rad + 1, 2 * rad + 1, 2)); truth = np.arange(N) if s < 4 else None
    xc = x - x.mean(0)
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            e = predict_cf(se, dx, dy); T = bsl * (e - e.mean(0)); LL = fmahal(xc, T, Si)
            out[dy + rad, dx + rad] = [float((torch.logsumexp(torch.tensor(LL), 1) - np.log(N)).mean()), (LL.argmax(1) == truth).mean() if truth is not None else np.nan]
    np.save(D_ + f"senc_scan_{m}_{s}.npy", out)
    for q, nm in enumerate(("label-free mixLL (calibrated slope b, error h; relative to max)", "top1 (truth)")):
        if q == 1 and truth is None: break
        M = out[:, :, q] - (out[:, :, 0].max() if q == 0 else 0); sp = subpix(M, rad)
        log(f"  {nm}: argmax (dx,dy) = ({sp[0]:+.2f},{sp[1]:+.2f}); rows dy=-4..4, cols dx=-4..4\n" + "\n".join("   " + " ".join(f"{v:7.3f}" for v in row) for row in M))
