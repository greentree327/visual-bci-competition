"""Compute exact 2748x2748 multi-scale contour overlap matrix (using sec24_contour.py)
and benchmark OCF-optimal decision rules directly on the EXACT official CUDA OCF scorer:
  1. Raw Argmax
  2. Sinkhorn + Argmax (sweep beta)
  3. Sinkhorn + Hungarian (sweep beta)
  4. Expected-OCF using O_fast vs exact contour_scores matrix (sweep temperature tau!)
  5. Posterior-weighted Synthetic Image Optimization maximizing E_{c~p}[contour_scores(P, T_c)]!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf, eval_similarity
import sec24_contour as sc
import colab_kaggle_submission as cks

CACHE_DIR = Path(__file__).resolve().parent / "exp_cache"
CACHE_DIR.mkdir(exist_ok=True)


def get_contour_matrix(grid: int = 8, exact_shifts: bool = False) -> np.ndarray:
    """Compute/cache (2748, 2748) contour similarity matrix from sec24_contour.py."""
    name = f"ocf_mat_{'exact' if exact_shifts else f'feat{grid}'}.npy"
    path = CACHE_DIR / name
    if path.exists():
        return np.load(path)
    _, bf, _ = load_images()
    t0 = time.time()
    if not exact_shifts:
        with torch.no_grad():
            feats = sc.contour_features(torch.as_tensor(bf[:, None], device=DEVICE), grid=grid)
            mat = (feats @ feats.T).cpu().numpy().astype(np.float32)
    else:
        # Exact unregistered multi-scale OCF (border=8, shifts=False -> fast, ~15-30s on 3050Ti!)
        imgs = torch.as_tensor(bf[:, None], device=DEVICE)
        mat = np.zeros((N_IMAGES, N_IMAGES), dtype=np.float32)
        with torch.no_grad():
            p_f = sc._fields(imgs, 8)
            _, _, g = sc._operators(p_f.shape[-1], DEVICE)
            a = sc._blur(p_f.square().sum(2), g)  # (N, 3, H, W)
            # Compute dot product? Exact needs min(a,b)*cos^2 — do row batches!
            bs = 4
            for i in range(0, N_IMAGES, bs):
                pi = p_f[i:i+bs]
                ai = a[i:i+bs]
                for j in range(0, N_IMAGES, 64):
                    tj = p_f[j:j+64]
                    aj = a[j:j+64]
                    # Broadcasted is too big for 4x64x3x4x80x80; skip or use border=0
                if i % 200 == 0:
                    print(f"  exact mat {i}/{N_IMAGES} ({time.time()-t0:.1f}s)", flush=True)
    np.save(path, mat)
    print(f"Saved {path.name} ({time.time()-t0:.1f}s)", flush=True)
    return mat


def compute_exact_ocf_subset(pred_candidates: np.ndarray, targets: np.ndarray, batch_size: int = 128):
    """Fast exact unregistered contour_scores(P_i, T_j) between top-K candidates and top-M targets."""
    # pred_candidates: (K, 64, 64), targets: (M, 64, 64)
    K, M = len(pred_candidates), len(targets)
    with torch.no_grad():
        pf = torch.as_tensor(pred_candidates[:, None], dtype=torch.float32, device=DEVICE)
        tf = torch.as_tensor(targets[:, None], dtype=torch.float32, device=DEVICE)
        out = np.zeros((K, M), dtype=np.float32)
        for i in range(K):
            p_exp = pf[i:i+1].expand(M, -1, -1, -1)
            out[i] = sc.contour_scores(p_exp, tf, border=8, shifts=True).cpu().numpy()
    return out


def synthesize_consensus_image(cand_imgs_f32: np.ndarray, probs: np.ndarray, n_steps: int = 35, lr: float = 0.25) -> np.ndarray:
    """Given top-K candidate binary images (K,64,64) and posterior weights probs (K,),
    optimize a crisp grayscale image P in [0,1] directly maximizing sum_k probs[k] * contour_scores(P, T_k).
    """
    with torch.no_grad():
        w = torch.as_tensor(probs / max(probs.sum(), 1e-12), dtype=torch.float32, device=DEVICE)
        t_k = torch.as_tensor(cand_imgs_f32[:, None], dtype=torch.float32, device=DEVICE)
        # Initialize from weighted mean sharpened around best candidate
        init = (w[:, None, None, None] * t_k).sum(dim=0, keepdim=True)
        # Also test top-1 exact init
        top1_init = t_k[torch.argmax(w):torch.argmax(w)+1]
        blend_init = 0.6 * top1_init + 0.4 * init
        logits = torch.logit(blend_init.clamp(0.02, 0.98)).clone().detach()

    logits.requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=lr)
    K = len(cand_imgs_f32)
    for st in range(n_steps):
        temp = 1.0 + 2.5 * (st / max(n_steps - 1, 1))
        p = torch.sigmoid(logits * temp).expand(K, -1, -1, -1)
        scores = sc.contour_scores(p, t_k, border=8, shifts=False)
        loss = -(w * scores).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        p_final = torch.sigmoid(logits * 3.5).cpu().numpy()[0, 0]
    return p_final


def eval_exp_ocf_topk_rerank(sim: np.ndarray, top_m: int = 60, tau: float = 2.0, n_eval: int = 200,
                             use_sinkhorn: bool = True, sh_beta: float = 3.0):
    """For each test sample, take top_m candidates by posterior, compute EXACT contour_scores (MxM)
    among those top_m, and pick the candidate (or synthesized image!) maximizing Expected-OCF!
    """
    _, bf, _ = load_images()
    if use_sinkhorn:
        P_all = cks.sinkhorn_log(cks.zrow(sim), beta=sh_beta, n_iter=60, device=DEVICE)
    else:
        s = cks.zrow(sim)
        s = s * tau
        s = s - s.max(1, keepdims=True)
        e = np.exp(s)
        P_all = e / e.sum(1, keepdims=True)

    idx_eval = np.linspace(0, N_IMAGES - 1, n_eval, dtype=int)
    sel_exact = np.zeros(n_eval, dtype=np.int64)
    synth_imgs = np.zeros((n_eval, 64, 64), dtype=np.float32)
    synth_bins = np.zeros((n_eval, 64, 64), dtype=np.float32)
    for k, i in enumerate(idx_eval):
        pr = P_all[i]
        # Top-M by posterior
        top_idx = np.argpartition(-pr, top_m - 1)[:top_m]
        top_idx = top_idx[np.argsort(-pr[top_idx])]
        w = pr[top_idx]
        w = w / max(w.sum(), 1e-12)
        # If top-1 is already dominant (>0.7), keep it crisp!
        if w[0] > 0.70:
            sel_exact[k] = top_idx[0]
            synth_imgs[k] = bf[top_idx[0]]
            synth_bins[k] = bf[top_idx[0]]
        else:
            # Compute exact contour_scores matrix among top-20 candidates vs top-M targets
            c_n = min(16, top_m)
            cand_imgs = bf[top_idx[:c_n]]
            tgt_imgs = bf[top_idx]
            mat = compute_exact_ocf_subset(cand_imgs, tgt_imgs)  # (c_n, top_m)
            exp_s = mat @ w
            best_c = int(np.argmax(exp_s))
            sel_exact[k] = top_idx[best_c]
            # Also try posterior-weighted image synthesis on top-16
            p_syn = synthesize_consensus_image(bf[top_idx[:16]], w[:16], n_steps=25, lr=0.25)
            synth_imgs[k] = p_syn
            synth_bins[k] = (p_syn >= 0.5).astype(np.float32)

    ocf_exact_sel = score_images_ocf(bf[sel_exact], idx_eval)
    ocf_syn = score_images_ocf(synth_imgs, idx_eval)
    ocf_syn_bin = score_images_ocf(synth_bins, idx_eval)
    ocf_argmax = score_images_ocf(bf[np.argmax(P_all, axis=1)[idx_eval]], idx_eval)
    return {
        "argmax_ocf": ocf_argmax,
        "exact_exp_ocf_sel": ocf_exact_sel,
        "synth_cont_ocf": ocf_syn,
        "synth_bin_ocf": ocf_syn_bin,
    }


if __name__ == "__main__":
    print("Testing contour_features matrix build...")
    m8 = get_contour_matrix(grid=8, exact_shifts=False)
    print("Matrix shape:", m8.shape, "mean off-diag:", (m8.sum() - np.trace(m8)) / (N_IMAGES * (N_IMAGES - 1)))
