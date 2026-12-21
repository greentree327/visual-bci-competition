"""Utility matrix for the minimum-Bayes-risk decision: U[j,i] ~ official OCF(prediction glyph j, truth glyph i).

U is a cubic-calibrated intersection-over-union of smoothed directional (second-derivative) energy maps, i.e. a cheap
all-pairs surrogate of the official scorer (2748^2 pairs in ~30 s; the official scorer needs ~0.2 s per pair).
CALIB are the cubic coefficients fitted on 700 glyph pairs scored with the official scorer (`calibrate()` re-derives
them; correlation with the official score on held-out pairs 0.91, RMSE 5.1).
"""
import os
import numpy as np
import torch, torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d

PAD = 8; H = 64 + 2 * PAD; SC = (1, 2)
CALIB = np.array([-114.47529657, 353.15501046, -155.85417632, 26.24267983])     # all-pairs fit (700 official pairs)


def k1d(sigma, order):
    r = int(4 * sigma + 0.5); imp = np.zeros(2 * r + 1, np.float64); imp[r] = 1
    return torch.tensor(gaussian_filter1d(imp, sigma, order=order, mode="constant")[::-1].copy(), dtype=torch.float32)


def sep(x, ky, kx):
    Cn = x.shape[1]
    x = F.conv2d(x, ky.view(1, 1, -1, 1).expand(Cn, 1, -1, 1), padding=(len(ky) // 2, 0), groups=Cn)
    return F.conv2d(x, kx.view(1, 1, 1, -1).expand(Cn, 1, 1, -1), padding=(0, len(kx) // 2), groups=Cn)


G2 = k1d(2, 0)
KS = {s: (k1d(s, 0), k1d(s, 1), k1d(s, 2)) for s in SC}


def fields(img):
    """img (N,64,64) in [0,1] -> directional second-derivative fields D (N,S,4,H,H) at scales 1 and 2 px"""
    x = F.pad(torch.as_tensor(img, dtype=torch.float32)[:, None], (PAD,) * 4); out = []
    for s in SC:
        g0, g1, g2 = KS[s]
        gxx = sep(x, g0, g2); gyy = sep(x, g2, g0); gxy = sep(x, g1, g1); h = 0.5 * (gxx + gyy)
        out.append(torch.cat([gxx, h + gxy, gyy, h - gxy], 1))
    return torch.stack(out, 1)


def desc(G):
    """glyphs (N,64,64) bool -> non-negative descriptor (N, 4*20*20): smoothed directional energy at scale 1, subsampled x4"""
    out = []
    with torch.no_grad():
        for k in range(0, len(G), 256):
            D = fields(np.asarray(G[k:k + 256], dtype=np.float32))[:, :1]; n = D.shape[0]
            q = sep((D * D).reshape(n, -1, H, H), G2, G2).clamp_min(0); out.append(q[:, :, ::4, ::4].reshape(n, -1).numpy())
    return np.concatenate(out)


def iou_all(A, B):
    """generalised IoU sum(min)/sum(max) for all pairs of rows (numba if available, else chunked numpy)"""
    try:
        import numba

        @numba.njit(cache=False)
        def _iou(A, B):
            n, m = A.shape[0], B.shape[0]; U = np.zeros((n, m), np.float32)
            for i in range(n):
                a = A[i]
                for j in range(m):
                    b = B[j]; s = 0.0; t = 0.0
                    for k in range(a.shape[0]):
                        if a[k] < b[k]: s += a[k]; t += b[k]
                        else: s += b[k]; t += a[k]
                    U[i, j] = s / t
            return U
        return _iou(A, B)
    except ImportError:
        U = np.zeros((len(A), len(B)), np.float32); sa = A.sum(1, dtype=np.float64); sb = B.sum(1, dtype=np.float64)
        for i in range(len(A)):
            mn = np.minimum(A[i][None], B).sum(1, dtype=np.float64); U[i] = mn / (sa[i] + sb - mn)
        return U


def build_utility(glyphs, cache=None, calib=CALIB):
    """U[j,i] ~ official OCF(pred j, truth i) for a glyph bank (n,64,64) bool; diagonal = 100."""
    if cache and os.path.exists(cache): return np.load(cache).astype(np.float32)
    q = desc(np.asarray(glyphs) > 0); U = iou_all(q, q)
    U = np.clip(np.polyval(calib, U), 0, 100); np.fill_diagonal(U, 100); U = U.astype(np.float16)
    if cache: np.save(cache, U)
    return U.astype(np.float32)


def calibrate(glyphs, n_pairs=700, seed=3):
    """Refit the cubic IoU -> official-OCF map on freshly scored pairs (needs the official scorer; ~3 min).
    Pairs are sampled skewed toward similar glyphs, where the decision rule needs accuracy."""
    import cfg, sys
    if cfg.SCORER not in sys.path: sys.path.insert(0, cfg.SCORER)
    from src.ocf.ocf_native import score_image
    g = np.asarray(glyphs) > 0; q = desc(g); Ui = iou_all(q, q); rng = np.random.default_rng(seed); n = len(g)
    ii = rng.integers(0, n, n_pairs); jj = np.empty(n_pairs, int)
    for k in range(n_pairs):
        r = np.argsort(-Ui[ii[k]]); jj[k] = r[1 + int(rng.integers(0, n - 1) * rng.random() ** 3)]
    off = np.array([score_image(g[a].astype(np.float32), g[b].astype(np.float32)) for a, b in zip(ii, jj)]); x = Ui[ii, jj]
    tr = np.arange(n_pairs) % 2 == 0; co = np.polyfit(x[tr], off[tr], 3); pred = np.polyval(co, x)
    print("held-out half: corr", np.corrcoef(pred[~tr], off[~tr])[0, 1], "rmse", np.sqrt(((pred - off)[~tr] ** 2).mean()))
    return np.polyfit(x, off, 3)
