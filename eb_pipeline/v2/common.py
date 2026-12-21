"""Shared helpers: features from the 5-ms cache, cache loaders, glyph banks, Gabor image features, small linear algebra."""
import os, sys
import numpy as np
import cfg
cfg.set_threads()
import torch
from scipy.optimize import linear_sum_assignment
if cfg.EB not in sys.path:
    sys.path.insert(0, cfg.EB)
import run_pipeline as RP          # v1 pipeline: image_features, KRidge, CV, enc_two_stage, render, RARE40 are reused
cfg.set_threads()                  # run_pipeline sets torch threads to cpu_count on import; restore ours

MICE = cfg.MICE
# feature sets: name -> (edges in 5-ms bins, Anscombe offset). Layout of a feature vector: index = unit*nbins + bin.
FS = {"w4": ([9, 19, 29, 39, 50], 0.0),                       # sqrt(c) in 45-95, 95-145, 145-195, 195-250 ms
      "b5": ([8, 16, 25, 33, 42, 50], 0.375),                 # sqrt(c+3/8) in 5 bins of ~42 ms, 40-250 ms
      "b10": ([8, 12, 16, 20, 25, 29, 33, 37, 42, 46, 50], 0.375)}
FSN = ["w4", "b5", "b10"]
NB = {k: len(v[0]) - 1 for k, v in FS.items()}


def edges_equal(nb, lo=8, hi=50):
    """nb equal-width bins over 40-250 ms snapped to the 5-ms grid (Task 1 uses nb = 3,4,5,7,10)."""
    e = np.round(np.linspace(lo, hi, nb + 1)).astype(int)
    return [int(v) for v in e]


def feat(X, edges, offset):
    """X [..., units, 50] counts in 5-ms bins -> [..., units*nb] float32 sqrt(count + offset); NOT z-scored."""
    c = np.stack([X[..., a:b].sum(-1, dtype=np.float32) for a, b in zip(edges[:-1], edges[1:])], -1)
    return np.sqrt(c + offset).reshape(*X.shape[:-2], -1)


def feat_fs(X, fs):
    return feat(X, *FS[fs])


# ----------------------------------------------------------------------------- cache loaders
_raw = {}


def raw_train(m):
    """uint8 [4 sessions, 2748 chars, 4 reps, units, 50] (chars sorted by label, reps in file order)."""
    if m not in _raw:
        out = []
        for s in range(1, 5):
            d = np.load(cfg.cache(f"train_{m}_{s}.npz")); o = np.argsort(d["y"], kind="stable")
            out.append(d["X"][o].reshape(2748, 4, MICE[m], 50))
        _raw[m] = np.stack(out)
    return _raw[m]


def raw_t1(m, s):
    d = np.load(cfg.cache(f"t1_{m}_{s}.npz")); return d["X"], d["ids"]          # [340,20,U,50]


def raw_t2(m):
    d = np.load(cfg.cache(f"t2_{m}_5.npz")); return d["X"], d["ids"]            # [2748,4,U,50]


def raw_t3(m, s):
    d = np.load(cfg.cache(f"t3_{m}_{s}.npz")); return d["X"], d["ids"]          # [2748,U,50]


def train_z(m, edges, offset):
    """-> Z [4,2748,4,D] z-scored per session and feature over all train trials of the session; mu, sd [4,D]."""
    Zr = feat(raw_train(m), edges, offset)
    mu = Zr.mean((1, 2)); sd = Zr.std((1, 2)) + 1e-6
    return ((Zr - mu[:, None, None]) / sd[:, None, None]).astype(np.float32), mu, sd


_G = {}


def glyphs():
    """bool [2748,64,64] training glyphs (ink = True)."""
    if "g" not in _G:
        _G["g"] = np.load(os.path.join(cfg.DATA, "train", "pictures.npz"))["images"] >= 128
    return _G["g"]


def cands():
    """bool [340,64,64] Task-1 candidate glyphs, names [340]."""
    if "c" not in _G:
        d = np.load(cfg.cache("dict340.npz")); _G["c"] = (d["img"] >= 128, d["names"])
    return _G["c"]


def imfeats():
    """Gabor-energy features (run_pipeline.image_features) of the train glyphs and the 340 candidates; cached in WORK."""
    if "f" not in _G:
        p = cfg.work("gabor_feat.npz")
        if os.path.exists(p):
            d = np.load(p); _G["f"] = (d["Ftr"], d["Fc"])
        else:
            _G["f"] = (RP.image_features(glyphs()), RP.image_features(cands()[0]))
            np.savez(p, Ftr=_G["f"][0], Fc=_G["f"][1])
    return _G["f"]


# folds of the encoder stream (permutation-based, balanced) -- used by enc_* and run_t3
PERM = np.random.default_rng(0).permutation(2748)
FOLDS = np.zeros(2748, int); FOLDS[PERM] = np.arange(2748) % 5


# ----------------------------------------------------------------------------- small numerics
def hung(LL):
    return linear_sum_assignment(-np.asarray(LL, dtype=np.float64))[1]


def mahal(x, T, Si):
    return (x @ Si) @ T.T - 0.5 * np.einsum("cd,de,ce->c", T, Si, T)[None]


def dg(A):
    return np.diag(np.diag(A))


def shrinkcov(S, a):
    return (1 - a) * S + a * np.diag(np.diag(S))


def noise_cov(Zs):
    """Zs (N,R,D) -> unbiased within-char covariance (float64)."""
    N, R, D = Zs.shape; r = (Zs - Zs.mean(1, keepdims=True)).reshape(-1, D).astype(np.float64)
    return r.T @ r / (N * (R - 1))


def sinkhorn(LL, it=100, dtype=torch.float32):
    """Doubly-stochastic posterior of a square log-likelihood matrix."""
    L = torch.as_tensor(LL, dtype=dtype)
    L = L - L.max(1, keepdim=True)[0]
    v = torch.zeros(1, L.shape[1], dtype=dtype)
    for _ in range(it):
        u = -torch.logsumexp(L + v, 1, keepdim=True)
        v = -torch.logsumexp(L + u, 0, keepdim=True)
    return torch.exp(L + u + v).numpy()


def log(msg, f=None):
    print(msg, flush=True)
    if f:
        with open(f, "a") as fh:
            fh.write(msg + "\n")
