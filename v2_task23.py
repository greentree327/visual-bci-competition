"""v2_task23.py -- Task 2 / Task 3 decoding on top of calibrated Gaussian log-likelihoods.

Inline-able (numpy / torch only). Pipeline per test block (N rows, C=2748 seen glyphs):

  1. loglik (N, C)  -- from the encoder's calibrated full-covariance Gaussian scorer.
  2. Sinkhorn posteriors P = Sinkhorn(loglik / T)  (every seen char appears exactly once per
     Task 2 / Task 3 block, so the square doubly-stochastic constraint is exact).
  3. Expected-OCF selection  j* = argmax_j sum_i P[r, i] * O[j, i]  with O a (C, C) OCF matrix
     (contour-feature cosine, optionally calibrated to the official scorer on a few thousand
     pairs -> close to Bayes-optimal crisp pick).
  4. Confidence gate: if max_i P[r, i] >= conf_thresh -> crisp {0,255} glyph j*.
     Otherwise optimise a GRAY image x in [0,1]^(64x64) maximising
         E(x) = sum_k w_k * OCF~(x, T_k)   over the top-K posterior candidates,
     where OCF~ is the differentiable sec24 contour score (9-shift orientation agreement,
     border 8). Batched on GPU, factorised so the prediction's fields are computed once per
     sample and shared across its K targets. The gray image is kept only if its expected score
     beats the crisp pick's expected score (safety check), so the gate can never hurt the
     surrogate objective. The host scorer does NOT binarise predictions -> gray PNGs are valid.
"""
import base64
import csv
import io
import math
import time
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

GLYPH_SIZE = (64, 64)
EXPECTED_COUNTS = {"task1": 2720, "task2": 5496, "task3": 21984}

# --------------------------------------------------------------------------------------
# Config (all knobs exposed to the notebook)
# --------------------------------------------------------------------------------------
T23_DEFAULTS = dict(
    temperature=1.5,      # Sinkhorn temperature on the calibrated log-likelihoods (fit_temperature can tune)
    sinkhorn_iters=60,
    select="expocf",      # "expocf" (Bayes crisp pick) or "argmax" (MAP of Sinkhorn posterior)
    expocf_top_m=32,      # restrict expected-OCF sum to top-M posterior classes (prevents hub-glyph collapse;
                          # verified +20 OCF vs full-tail sum when P is diffuse; None = full C)
    gray=True,            # enable confidence-gated gray expected-OCF images
    conf_thresh=0.60,     # p_top1 >= thresh -> crisp glyph, no optimisation
    top_k=12,             # candidates in the gray objective
    gray_init="norm_wmean",  # "norm_wmean" (contrast-normalised posterior mean) or "top1_blend"
    gray_steps=32,        # Adam steps per batch
    gray_shift_steps=8,   # last N steps use the official 9-way orientation shifts (earlier steps
                          # use the unshifted score: ~9x cheaper, same optimum direction)
    gray_lr=0.35,
    gray_batch=96,        # samples per optimisation batch (L4/T4 safe ~5-6 GB peak; CPU smoke: 16)
    gray_border=8,
    gray_margin=0.002,    # gray must beat crisp expected score by this much (final 9-shift score)
)


def _to_tensor(x, dtype, device):
    """Accept numpy array, sequence, or CPU/CUDA torch tensor without crashing on CUDA->numpy."""
    if isinstance(x, torch.Tensor):
        return x.detach().to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


# --------------------------------------------------------------------------------------
# 1. Posteriors
# --------------------------------------------------------------------------------------
@torch.no_grad()
def sinkhorn_posteriors(loglik, temperature=1.5, n_iter=60, device=None):
    """Log-domain Sinkhorn on exp(loglik / T). Rows sum to 1, columns to N/C.
    Returns a float32 torch tensor on `device` (N, C)."""
    dev = device if device is not None else torch.device("cpu")
    x = _to_tensor(loglik, torch.float32, dev) / float(temperature)
    x = x - x.amax(dim=1, keepdim=True)
    n, c = x.shape
    log_col = float(math.log(n / c))
    for _ in range(int(n_iter)):
        x = x - torch.logsumexp(x, dim=1, keepdim=True)
        x = x - (torch.logsumexp(x, dim=0, keepdim=True) - log_col)
    x = x - torch.logsumexp(x, dim=1, keepdim=True)
    return x.exp()


@torch.no_grad()
def row_softmax_posteriors(loglik, temperature=1.5, device=None):
    """Row-wise softmax exp(loglik / T) / Z without column balancing.
    Use on subset proxies (n < C or non-uniform class coverage) where uniform column marginals fail."""
    dev = device if device is not None else torch.device("cpu")
    x = _to_tensor(loglik, torch.float32, dev) / float(temperature)
    return F.softmax(x, dim=1)


@torch.no_grad()
def fit_temperature(loglik, true_idx, grid=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0),
                    n_iter=60, device=None, use_sinkhorn="auto"):
    """Pick the temperature minimising NLL of `true_idx` on a labelled proxy block.
    use_sinkhorn='auto' uses Sinkhorn only when `true_idx` covers all C classes 1-to-1 (e.g. a full
    2748-row block); on held-out fold subsets (e.g. encoder's proxy_scores with n < C) it uses
    row-softmax so absent columns are not forced to receive probability mass.
    Returns (best_T, {T: (nll, top1)})."""
    dev = device if device is not None else torch.device("cpu")
    ll = _to_tensor(loglik, torch.float32, dev)
    t_idx = _to_tensor(true_idx, torch.long, torch.device("cpu"))
    n_rows, n_cols = ll.shape
    if use_sinkhorn == "auto":
        do_sh = (n_rows == n_cols) and (int(torch.unique(t_idx).numel()) == n_cols)
    else:
        do_sh = bool(use_sinkhorn)
    table = {}
    for T in grid:
        P = (sinkhorn_posteriors(ll, T, n_iter, dev) if do_sh else row_softmax_posteriors(ll, T, dev)).cpu()
        p_true = P[torch.arange(len(t_idx)), t_idx].clamp_min(1e-12)
        table[float(T)] = (float(-p_true.log().mean()), float((P.argmax(1) == t_idx).float().mean()))
    best = min(table, key=lambda t: table[t][0])
    return best, table


# --------------------------------------------------------------------------------------
# 2. Differentiable contour (OCF-surrogate) machinery -- inlined from sec24_contour.py
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=16)
def _contour_ops(size, device_str):
    """Separable Gaussian derivative operators for scales 1, 2, 4 (zero outside canvas)."""
    r = torch.arange(size, dtype=torch.float64)
    d = r[:, None] - r[None, :]
    ops = []
    for s in (1, 2, 4):
        g = (-0.5 * (d / s).square()).exp() * (d.abs() <= 4 * s)
        g /= g[size // 2].sum().clone()
        ops.extend([g, -d * g / s ** 2, (d.square() / s ** 4 - 1 / s ** 2) * g])
    x = torch.stack(ops).to(device=torch.device(device_str), dtype=torch.float32)
    y = x[[2, 1, 0, 5, 4, 3, 8, 7, 6]]
    return x.transpose(-1, -2).contiguous(), y, x[3]


def contour_fields(images, border=8):
    """images (B, 64, 64) or (B, 1, 64, 64) float in [0,1] -> (B, 3 scales, 4 dirs, H, W)."""
    if images.ndim == 3:
        images = images[:, None]
    x = F.pad(images.float(), [border] * 4)
    horizontal, vertical, _ = _contour_ops(x.size(-1), str(x.device))
    hessian = vertical @ (x @ horizontal)                       # (B, 9, H, W)
    yy, xy, xx = hessian.reshape(len(x), 3, 3, *x.shape[-2:]).unbind(2)
    avg = (xx + yy) * 0.5
    return torch.stack([xx, avg + xy, yy, avg - xy], dim=2)


def _blur(x, g):
    return g @ x @ g


def target_bank(glyphs01, border=8):
    """Pre-compute target fields + pooled energies for binary glyphs (B, 64, 64)."""
    t = contour_fields((glyphs01 >= 0.5).float(), border)
    _, _, g = _contour_ops(t.shape[-1], str(t.device))
    return t, _blur(t.square().sum(2), g)


@torch.no_grad()
def precompute_target_bank(glyphs01, border=8, device=None, store_device="cpu", batch=256):
    """Precompute (tf_all, te_all) once for the full C-glyph bank in float32.
    Storing on CPU (~1.0 GB RAM for C=2748, 0 VRAM) avoids recomputing target fields on every
    gray-optimisation batch while keeping GPU VRAM free."""
    dev = device if device is not None else torch.device("cpu")
    sdev = torch.device(store_device)
    tfs, tes = [], []
    with torch.autocast(device_type=dev.type, enabled=False):
        for s in range(0, len(glyphs01), batch):
            x = _to_tensor(glyphs01[s:s + batch], torch.float32, dev)
            tf, te = target_bank(x, border)
            tfs.append(tf.to(sdev))
            tes.append(te.to(sdev))
    return torch.cat(tfs, dim=0), torch.cat(tes, dim=0)


def expected_contour_scores(pred, t_fields, t_energy, border=8, shifts=True):
    """Factorised batched sec24 contour_scores.
    pred:     (B, 64, 64) or (B, 1, 64, 64) float in [0, 1] (may require grad)
    t_fields: (B, K, 3, 4, H, W) target fields;  t_energy: (B, K, 3, H, W)
    Returns (B, K) overlap scores in [0, 1] (identical to sec24 contour_scores pairwise)."""
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p = contour_fields(pred, border)                       # (B, 3, 4, H, W)
        h = p.shape[-1]
        _, _, g = _contour_ops(h, str(p.device))
        a = _blur(p.square().sum(2), g)[:, None]                # (B, 1, 3, H, W)
        p = p[:, None]                                          # (B, 1, 3, 4, H, W)
        if shifts:
            wide_t = F.pad(t_fields, (1, 1, 1, 1))
            wide_b = F.pad(t_energy, (1, 1, 1, 1))
            offsets = [(i, j) for i in range(3) for j in range(3)]
        else:
            wide_t, wide_b, offsets = t_fields, t_energy, [(0, 0)]
        agreement = None
        for i, j in offsets:
            shifted = wide_t[..., i:i + h, j:j + h]
            energy = wide_b[..., i:i + h, j:j + h]
            cross = _blur((p * shifted).sum(3), g)              # (B, K, 3, H, W)
            cos2 = (cross.relu().square() / (a * energy).clamp_min(1e-18)).clamp_max(1)
            agreement = cos2 if agreement is None else torch.maximum(agreement, cos2)
        shared = (torch.minimum(a, t_energy) * agreement).sum((2, 3, 4))
        union = (a + t_energy).sum((2, 3, 4)) - shared
        return torch.where(union > 0, shared / union.clamp_min(1e-12), torch.ones_like(union))


# --------------------------------------------------------------------------------------
# 3. (C, C) OCF matrix for expected-OCF selection
# --------------------------------------------------------------------------------------
@torch.no_grad()
def contour_descriptors(glyphs01, device, grid=8, batch=512):
    """sec24 contour_features: unit vectors whose dot products approximate visual similarity."""
    dev = torch.device(device)
    out = []
    with torch.autocast(device_type=dev.type, enabled=False):
        for s in range(0, len(glyphs01), batch):
            x = _to_tensor(glyphs01[s:s + batch], torch.float32, dev)
            f = contour_fields(x, 0).flatten(1, 2)              # (B, 12, 64, 64)
            signed = torch.cat([f.relu(), (-f).relu()], dim=1)
            pooled = F.adaptive_avg_pool2d(signed, grid)
            pooled = pooled.view(len(x), 2, 3, -1).transpose(1, 2).flatten(2)
            out.append(F.normalize(F.normalize(pooled, dim=2).flatten(1), dim=1))
    return torch.cat(out)


def _ocf_poly_feats(c8, c4):
    return np.stack([np.ones_like(c8), c8, c8 ** 2, c8 ** 3, c8 ** 8, c4, c4 ** 2, c8 * c4], axis=-1)


@torch.no_grad()
def build_ocf_matrix(glyphs01, device, score_fn=None, n_pairs=3000, seed=0, verbose=True):
    """(C, C) float32 matrix O[j, i] ~ OCF(pred=glyph_j, target=glyph_i) / 100, diag = 1.
    Without score_fn: clamp(cos8, 0) (uncalibrated, monotone proxy).
    With score_fn(pred01 (n,64,64), tgt01 (n,64,64)) -> OCF in [0, 100] (e.g. the inlined
    official GPU scorer): least-squares polynomial calibration on random + near-neighbour pairs."""
    t0 = time.time()
    d8 = contour_descriptors(glyphs01, device, grid=8)
    d4 = contour_descriptors(glyphs01, device, grid=4)
    c8 = (d8 @ d8.T).clamp_min(0)
    c4 = (d4 @ d4.T).clamp_min(0)
    C = len(glyphs01)
    if score_fn is None:
        O = c8.clone()
        O.fill_diagonal_(1.0)
        return O.float(), {"calibrated": False}
    rng = np.random.default_rng(seed)
    n_rand = n_pairs // 2
    ia = rng.integers(0, C, n_rand)
    ib = rng.integers(0, C, n_rand)
    # near neighbours (where posterior mass concentrates): rank 1..min(30, C-1) by cos8
    k_nn = min(31, C)
    if k_nn > 1:
        nn_idx = torch.topk(c8, k_nn, dim=1).indices[:, 1:].cpu().numpy()
        ja = rng.integers(0, C, n_pairs - n_rand)
        jb = nn_idx[ja, rng.integers(0, nn_idx.shape[1], len(ja))]
        pa = np.concatenate([ia, ja])
        pb = np.concatenate([ib, jb])
    else:
        pa, pb = ia, ib
    keep = pa != pb
    pa, pb = pa[keep], pb[keep]
    y = np.asarray(score_fn(glyphs01[pa].astype(np.float32), glyphs01[pb].astype(np.float32)),
                   dtype=np.float64) / 100.0
    c8n, c4n = c8.cpu().numpy(), c4.cpu().numpy()
    X = _ocf_poly_feats(c8n[pa, pb].astype(np.float64), c4n[pa, pb].astype(np.float64))
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = np.clip(X @ coef, 0, 1)
    r2 = 1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    ct = torch.as_tensor(coef, dtype=torch.float32, device=c8.device)
    O = (ct[0] + ct[1] * c8 + ct[2] * c8 ** 2 + ct[3] * c8 ** 3 + ct[4] * c8 ** 8
         + ct[5] * c4 + ct[6] * c4 ** 2 + ct[7] * c8 * c4).clamp(0.0, 0.99)
    O.fill_diagonal_(1.0)
    info = {"calibrated": True, "r2": float(r2), "n_pairs": int(len(pa)), "sec": time.time() - t0}
    if verbose:
        print(f"  [OCF matrix] calibrated on {len(pa)} official-scored pairs: R2={r2:.3f} "
              f"(off-diag mean {float(O.mean()):.3f}, {time.time()-t0:.1f}s)", flush=True)
    return O.float(), info


@torch.no_grad()
def expected_ocf_select(P, O, top_m=32, chunk=1024):
    """P (N, C) torch, O (C, C) torch (O[j, i]) -> (sel (N,) long, exp_score (N,) float).
    When top_m is an int < C, renormalises P over each row's top-M candidates before multiplying
    by O.T so near-zero tail mass cannot bias selection toward high-row-mean hub glyphs."""
    sels, scores = [], []
    C = P.shape[1]
    use_top = top_m is not None and int(top_m) < C
    m = int(top_m) if use_top else C
    for s in range(0, len(P), chunk):
        ps = P[s:s + chunk]
        if use_top:
            w, idx = torch.topk(ps, m, dim=1)
            w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
            # (chunk, m) @ (m, C) via sparse scatter or gather; chunk*C is tiny (~1024*2748 = 11 MB)
            p_top = torch.zeros_like(ps).scatter_(1, idx, w)
            e = p_top @ O.T
        else:
            e = ps @ O.T
        v, j = e.max(dim=1)
        sels.append(j)
        scores.append(v)
    return torch.cat(sels), torch.cat(scores)


# --------------------------------------------------------------------------------------
# 4. Gated gray expected-OCF images
# --------------------------------------------------------------------------------------
def optimize_gray_images(cand_idx, cand_w, glyph_t, crisp_idx, cfg, target_cache=None, verbose=False):
    """cand_idx (B, K) long, cand_w (B, K) float (rows sum to 1), glyph_t (C, 64, 64) float {0,1}
    on device, crisp_idx (B,) long. Optional target_cache=(tf_all, te_all) from precompute_target_bank.
    Returns (gray_u8 (B,64,64) uint8 tensor, e_gray (B,), e_crisp (B,))."""
    border = int(cfg["gray_border"])
    n_steps = int(cfg["gray_steps"])
    shift_from = n_steps - int(cfg["gray_shift_steps"])
    B, K = cand_idx.shape
    dev = glyph_t.device
    flat_idx = cand_idx.reshape(-1)
    t_imgs = glyph_t[flat_idx]                                             # (B*K, 64, 64)
    with torch.no_grad():
        if target_cache is not None:
            tf_all, te_all = target_cache
            idx_c = flat_idx.to(tf_all.device)
            tf = tf_all[idx_c].to(dev, non_blocking=True)
            te = te_all[idx_c].to(dev, non_blocking=True)
        else:
            tf, te = target_bank(t_imgs, border)
        tf = tf.reshape(B, K, *tf.shape[1:])
        te = te.reshape(B, K, *te.shape[1:])
        wmean = (cand_w[:, :, None, None] * t_imgs.reshape(B, K, 64, 64)).sum(1)
        # Normalise peak contrast to 1.0: OCF energy scales quadratically with pixel contrast,
        # so raw blurred wmean (~0.1-0.2) starts in a tiny-gradient valley.
        norm_wmean = wmean / wmean.amax(dim=(1, 2), keepdim=True).clamp_min(1e-3)
        if cfg.get("gray_init", "norm_wmean") == "top1_blend":
            init = 0.5 * glyph_t[crisp_idx] + 0.5 * norm_wmean
        else:
            init = norm_wmean
        logits = torch.logit(init.clamp(0.03, 0.97))
    logits = logits.detach().requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=float(cfg["gray_lr"]))
    for step in range(n_steps):
        x = torch.sigmoid(logits)
        s = expected_contour_scores(x, tf, te, border, step >= shift_from)  # (B, K)
        loss = -(cand_w * s).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        gray_u8 = (torch.sigmoid(logits) * 255.0).round().clamp(0, 255).to(torch.uint8)
        x_q = gray_u8.float() / 255.0
        e_gray = (cand_w * expected_contour_scores(x_q, tf, te, border, True)).sum(1)
        e_crisp = (cand_w * expected_contour_scores(glyph_t[crisp_idx], tf, te, border, True)).sum(1)
    return gray_u8, e_gray, e_crisp


def decode_task23_block(loglik, glyph01, O, cfg=None, device=None, label="", verbose=True,
                        gray_rows=None, use_sinkhorn=True, target_cache=None):
    """Full Task 2/3 decode for one block.
    loglik (N, C) numpy/torch (CPU or CUDA), glyph01 (C, 64, 64) float {0,1}, O (C, C) torch.
    gray_rows: optional subset of row indices eligible for gray optimisation (proxy evaluation).
    use_sinkhorn: True for full 2748-row blocks; False for subset proxies (n < C).
    target_cache: optional (tf_all, te_all) from precompute_target_bank.
    Returns (pred_u8 (N,64,64) numpy uint8, sel (N,) numpy crisp idx, diag dict)."""
    cfg = {**T23_DEFAULTS, **(cfg or {})}
    dev = device if device is not None else torch.device("cpu")
    t0 = time.time()
    if use_sinkhorn:
        P = sinkhorn_posteriors(loglik, cfg["temperature"], cfg["sinkhorn_iters"], dev)
    else:
        P = row_softmax_posteriors(loglik, cfg["temperature"], dev)
    N, C = P.shape
    O = O.to(dev)
    p1, amax = P.max(dim=1)
    if cfg["select"] == "expocf":
        sel, exp_sc = expected_ocf_select(P, O, top_m=cfg.get("expocf_top_m", 32))
    else:
        sel = amax
        exp_sc = (P * O[sel]).sum(1)
    glyph_t = _to_tensor(glyph01, torch.float32, dev)
    pred = (glyph_t[sel] * 255.0).to(torch.uint8)
    n_opt = n_gray = 0
    e_gain = 0.0
    if cfg["gray"]:
        unc_mask = p1 < float(cfg["conf_thresh"])
        if gray_rows is not None:
            keep = torch.zeros_like(unc_mask)
            keep[_to_tensor(gray_rows, torch.long, dev)] = True
            unc_mask &= keep
        unc = torch.nonzero(unc_mask).flatten()
        n_opt = int(len(unc))
        K = int(min(cfg["top_k"], C))
        bs = int(cfg["gray_batch"])
        for s in range(0, n_opt, bs):
            rows = unc[s:s + bs]
            w, idx = torch.topk(P[rows], K, dim=1)
            w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
            g_u8, e_g, e_c = optimize_gray_images(idx, w, glyph_t, sel[rows], cfg, target_cache=target_cache)
            use = e_g > e_c + float(cfg["gray_margin"])
            pred[rows[use]] = g_u8[use]
            n_gray += int(use.sum())
            e_gain += float((e_g - e_c).clamp_min(0)[use].sum())
    diag = {
        "block": label, "n": int(N), "mean_p1": float(p1.mean()),
        "frac_conf": float((p1 >= float(cfg["conf_thresh"])).float().mean()),
        "agree_argmax": float((sel == amax).float().mean()),
        "unique": int(len(torch.unique(sel))),
        "exp_ocf_proxy": float(exp_sc.mean()) * 100.0,
        "n_opt": n_opt, "n_gray": n_gray,
        "mean_gray_gain": e_gain / max(n_gray, 1) * 100.0,
        "sec": time.time() - t0,
    }
    if verbose:
        print(f"    [{label}] mean_p1={diag['mean_p1']:.3f} conf={diag['frac_conf']:.1%} "
              f"agree(MAP)={diag['agree_argmax']:.1%} uniq={diag['unique']} "
              f"ExpOCF_proxy={diag['exp_ocf_proxy']:.1f} | gray {n_gray}/{n_opt} "
              f"(+{diag['mean_gray_gain']:.2f} surrogate) | {diag['sec']:.1f}s", flush=True)
    return pred.cpu().numpy(), sel.cpu().numpy(), diag


# --------------------------------------------------------------------------------------
# 5. Labelled proxy evaluation (official scorer) -- optional Colab diagnostic
# --------------------------------------------------------------------------------------
def proxy_eval_task23(loglik, true_idx, glyph01, O, score_fn, cfg=None, n_eval=300,
                      device=None, seed=0, use_sinkhorn="auto", target_cache=None):
    """Compare MAP crisp / expected-OCF crisp / gated-gray outputs with the official scorer on a
    labelled proxy block (rows = held-out trials with known glyph index). Automatically uses
    row-softmax when `true_idx` does not cover all C classes 1-to-1. Returns dict of mean OCF."""
    cfg = {**T23_DEFAULTS, **(cfg or {})}
    dev = device if device is not None else torch.device("cpu")
    rng = np.random.default_rng(seed)
    t_idx = _to_tensor(true_idx, torch.long, torch.device("cpu")).numpy()
    ll_t = _to_tensor(loglik, torch.float32, dev)
    n_rows, n_cols = ll_t.shape
    if use_sinkhorn == "auto":
        do_sh = (n_rows == n_cols) and (len(np.unique(t_idx)) == n_cols)
    else:
        do_sh = bool(use_sinkhorn)
    rows = np.sort(rng.choice(len(t_idx), min(n_eval, len(t_idx)), replace=False))
    pred_g, sel, diag = decode_task23_block(
        ll_t, glyph01, O, cfg, dev, "proxy", verbose=False,
        gray_rows=rows, use_sinkhorn=do_sh, target_cache=target_cache,
    )
    P = (sinkhorn_posteriors(ll_t, cfg["temperature"], cfg["sinkhorn_iters"], dev)
         if do_sh else row_softmax_posteriors(ll_t, cfg["temperature"], dev))
    amax = P.argmax(1).cpu().numpy()
    tgt = glyph01[t_idx[rows]].astype(np.float32)
    res = {
        "map_crisp": float(np.mean(score_fn(glyph01[amax[rows]].astype(np.float32), tgt))),
        "expocf_crisp": float(np.mean(score_fn(glyph01[sel[rows]].astype(np.float32), tgt))),
        "gated_gray": float(np.mean(score_fn(pred_g[rows].astype(np.float32) / 255.0, tgt))),
        "top1": float((amax == t_idx).mean()),
        "n_eval": int(len(rows)), "n_gray": int(diag["n_gray"]), "mean_p1": diag["mean_p1"],
        "used_sinkhorn": do_sh,
    }
    return res


# --------------------------------------------------------------------------------------
# 6. Task 2 (cross-day) & Task 3 block runners using encoder's API
# --------------------------------------------------------------------------------------
def decode_task2_crossday(ens, blk, cand_desc_seen, glyph01, O, cfg=None, device=None,
                          block_features_fn=None, ensemble_scores_fn=None, label="task2",
                          verbose=True, target_cache=None, gray_rows=None):
    """Cross-day Task 2 (session5, 4-rep) decode using encoder's session-ID-free generic slot.
    `block_features(blk, ens, slot=ens['generic_slot'])` applies unsupervised per-block z-score
    (`stats='self'`) automatically to align cross-day drift."""
    bf_fn = block_features_fn if block_features_fn is not None else globals()["block_features"]
    es_fn = ensemble_scores_fn if ensemble_scores_fn is not None else globals()["ensemble_scores"]
    slot = int(ens["generic_slot"])
    flat, seq = bf_fn(blk, ens, slot)
    loglik = es_fn(ens, flat, seq, slot, cand_desc_seen, blk["n_reps"])
    pred_u8, sel, diag = decode_task23_block(loglik, glyph01, O, cfg=cfg, device=device, label=label,
                                             verbose=verbose, gray_rows=gray_rows, target_cache=target_cache)
    return pred_u8, sel, diag, loglik


def decode_task3_block(ens, blk, session_slot, cand_desc_seen, glyph01, O, cfg=None, device=None,
                       block_features_fn=None, ensemble_scores_fn=None, label="task3",
                       verbose=True, target_cache=None, gray_rows=None):
    """Single-trial Task 3 (session1..4, 1-rep) decode using the block's per-session adapter slot."""
    bf_fn = block_features_fn if block_features_fn is not None else globals()["block_features"]
    es_fn = ensemble_scores_fn if ensemble_scores_fn is not None else globals()["ensemble_scores"]
    slot = int(session_slot)
    flat, seq = bf_fn(blk, ens, slot)
    loglik = es_fn(ens, flat, seq, slot, cand_desc_seen, blk["n_reps"])
    pred_u8, sel, diag = decode_task23_block(loglik, glyph01, O, cfg=cfg, device=device, label=label,
                                             verbose=verbose, gray_rows=gray_rows, target_cache=target_cache)
    return pred_u8, sel, diag, loglik


# --------------------------------------------------------------------------------------
# 7. Submission packaging (gray uint8 PNGs allowed for Tasks 2/3; Task 1 binary {0, 255})
# --------------------------------------------------------------------------------------
def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    b = buf.getvalue()
    if len(b) > 65536:
        raise ValueError(f"PNG exceeds 64 KB limit ({len(b)} bytes)")
    return b


def validate_predictions(preds_by_task: dict, binary_tasks=("task1",)):
    """Validate exact sample-ID coverage and (64, 64) uint8 arrays.
    Tasks in `binary_tasks` must be crisp {0, 255}; Tasks 2/3 allow gray uint8 PNGs
    (the host OCF scorer reads PNG/255 directly and does not binarise)."""
    stats = {}
    for task, expected_n in EXPECTED_COUNTS.items():
        got = preds_by_task.get(task, {})
        expected_ids = {f"test_{task}_pic{i}" for i in range(expected_n)}
        if set(got.keys()) != expected_ids:
            raise ValueError(
                f"[{task}] sample-ID mismatch: got {len(got)}, expected {expected_n} "
                f"(missing={len(expected_ids - set(got))}, extra={len(set(got) - expected_ids)})"
            )
        n_gray = n_blank = 0
        for sid, arr in got.items():
            if arr.shape != GLYPH_SIZE or arr.dtype != np.uint8:
                raise ValueError(f"{sid}: expected (64, 64) uint8, got {arr.shape} {arr.dtype}")
            is_bin = bool(np.all((arr == 0) | (arr == 255)))
            if task in binary_tasks and not is_bin:
                raise ValueError(f"{sid}: {task} prediction must be binary {{0, 255}}")
            n_gray += int(not is_bin)
            n_blank += int(arr.max() == 0)
        stats[task] = dict(n=expected_n, gray=n_gray, blank=n_blank)
    return stats


def write_submissions(preds_by_task: dict, out_dir, png_zip_name="submission.zip",
                      kaggle_zip_name="kaggle_submission.zip", write_png_zip=True):
    """Write validated 30,200-image `submission.zip` and `kaggle_submission.zip` (`submission.csv`).
    Allows gray uint8 PNGs for Tasks 2/3 while enforcing binary {0, 255} for Task 1."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = validate_predictions(preds_by_task, binary_tasks=("task1",))
    kaggle_zip = out_dir / kaggle_zip_name
    sub_zip = out_dir / png_zip_name if write_png_zip else None
    rows = [(task, f"test_{task}_pic{i}") for task, n in EXPECTED_COUNTS.items() for i in range(n)]
    cache = {}  # identical arrays (crisp glyphs / blanks) are PNG-encoded once
    z_png = zipfile.ZipFile(sub_zip, "w", compression=zipfile.ZIP_STORED) if write_png_zip else None
    try:
        with zipfile.ZipFile(kaggle_zip, "w", compression=zipfile.ZIP_DEFLATED) as z_kag:
            with z_kag.open("submission.csv", "w") as raw_csv, io.TextIOWrapper(raw_csv, newline="") as dest:
                writer = csv.writer(dest)
                writer.writerow(["sample_id", "prediction"])
                for task, sid in rows:
                    arr = preds_by_task[task][sid]
                    key = arr.tobytes()
                    if key not in cache:
                        b = _png_bytes(arr)
                        cache[key] = (b, base64.b64encode(b).decode("ascii"))
                    b, b64 = cache[key]
                    if z_png is not None:
                        z_png.writestr(f"{task}/{sid}.png", b)
                    writer.writerow([sid, b64])
    finally:
        if z_png is not None:
            z_png.close()
    print(
        f"\n[Packaging] {len(rows):,} verified 64x64 mode='L' PNGs "
        f"(gray: task2={stats['task2']['gray']}, task3={stats['task3']['gray']}; "
        f"blank: {sum(s['blank'] for s in stats.values())})",
        flush=True,
    )
    for p in (sub_zip, kaggle_zip):
        if p is not None:
            print(f"  - {p} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)
    return sub_zip, kaggle_zip


def verify_kaggle_zip(kaggle_zip, expect_black_tasks=()):
    """Decode every unique PNG in submission.csv and verify exact 30,200-row order, IDs, mode='L' 64x64."""
    order = [(task, f"test_{task}_pic{i}") for task, n in EXPECTED_COUNTS.items() for i in range(n)]
    counts = {t: dict(rows=0, gray=0, blank=0) for t in EXPECTED_COUNTS}
    with zipfile.ZipFile(kaggle_zip) as z:
        assert z.namelist() == ["submission.csv"], f"Unexpected entries: {z.namelist()}"
        with z.open("submission.csv") as f:
            reader = csv.reader(io.TextIOWrapper(f, newline=""))
            assert next(reader) == ["sample_id", "prediction"], "bad header"
            rows = list(reader)
    assert len(rows) == 30200, f"Expected 30200 rows, got {len(rows)}"
    decoded = {}
    for (task, sid_exp), (sid, b64) in zip(order, rows):
        assert sid == sid_exp, f"row order mismatch: {sid} != {sid_exp}"
        if b64 not in decoded:
            im = Image.open(io.BytesIO(base64.b64decode(b64)))
            assert im.format == "PNG" and im.mode == "L" and im.size == (64, 64), sid
            arr = np.asarray(im, dtype=np.uint8)
            decoded[b64] = (bool(np.all((arr == 0) | (arr == 255))), arr.max() == 0)
        is_bin, is_blank = decoded[b64]
        if task == "task1":
            assert is_bin, f"Task 1 PNG must be binary {{0, 255}}: {sid}"
        if task in expect_black_tasks:
            assert is_blank, f"{task} row must be all-black: {sid}"
        counts[task]["rows"] += 1
        counts[task]["gray"] += int(not is_bin)
        counts[task]["blank"] += int(is_blank)
    for t, c in counts.items():
        assert c["rows"] == EXPECTED_COUNTS[t], (t, c)
    print(
        f"Verified {kaggle_zip}: 30,200 rows | "
        + " | ".join(f"{t}: {c['rows']} rows, {c['gray']} gray, {c['blank']} blank" for t, c in counts.items()),
        flush=True,
    )
    return counts


def save_prediction_preview(preds_by_task: dict, out_dir, n_cols: int = 12,
                            tasks=("task1", "task2", "task3"), name: str = "preview_predictions.png") -> Path:
    """Save a (len(tasks) x n_cols) visual preview grid for Colab inspection."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pad, cell = 4, 68
    canvas = np.full((len(tasks) * cell + pad, n_cols * cell + pad), 40, dtype=np.uint8)
    for r, task in enumerate(tasks):
        for c in range(n_cols):
            arr = preds_by_task.get(task, {}).get(f"test_{task}_pic{c}")
            if arr is not None:
                canvas[pad + r * cell:pad + r * cell + 64, pad + c * cell:pad + c * cell + 64] = arr
    path = out_dir / name
    Image.fromarray(canvas, mode="L").save(path)
    return path
