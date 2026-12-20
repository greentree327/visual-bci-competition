"""Bayes-Optimal OCF Inference & Posterior-Conditioned Image Synthesis!
Given a calibrated (2748, 2748) similarity matrix `S` on Task 2 or Task 3, compares:
  1. Raw Argmax (crisp binary)
  2. Sinkhorn + Argmax (sweep beta)
  3. Sinkhorn + Hungarian (sweep beta)
  4. Expected-OCF using `O_fast` (baseline method, sweep tau)
  5. Expected-OCF using exact `sec24_contour.contour_features` (grid=8)
  6. Expected-OCF with EXACT `contour_scores(border=8, shifts=True)` reranking of top-K candidates!
  7. Posterior-Weighted Consensus Image Synthesis (direct optimization of crisp stroke image P
     maximizing E_{c~p}[contour_scores(P, T_c, shifts=True)] with calibrated stroke energy!)
  8. Confidence-Gated Hybrid: crisp Top-1 when p_top1 > thresh, else Consensus/Exp-OCF!
  9. Grayscale/Binary calibration of consensus image + universal high-OCF fallback!
Evaluates ALL methods directly on EXACT Official CUDA OCF!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from bench import DEVICE, N_IMAGES, load_images, eval_similarity, score_images_ocf
import sec24_contour as sc
import colab_kaggle_submission as cks

CACHE = Path(__file__).resolve().parent / "exp_cache"


def get_calibrated_probs(sim: np.ndarray, tau: float = 2.0, use_sinkhorn: bool = False, beta: float = 3.0):
    sz = cks.zrow(sim)
    if use_sinkhorn:
        return cks.sinkhorn_log(sz, beta=beta, n_iter=80, device=DEVICE)
    x = torch.as_tensor(sz, dtype=torch.float32, device=DEVICE) * float(tau)
    return F.softmax(x, dim=1).cpu().numpy().astype(np.float32)


def fast_exp_ocf_select(probs: np.ndarray, o_mat: np.ndarray):
    with torch.no_grad():
        p = torch.as_tensor(probs, dtype=torch.float32, device=DEVICE)
        o = torch.as_tensor(o_mat, dtype=torch.float32, device=DEVICE)
        # Process in chunks to stay well inside 4GB VRAM
        out = np.zeros(len(probs), dtype=np.int64)
        for s in range(0, len(probs), 512):
            out[s:s+512] = torch.argmax(p[s:s+512] @ o.T, dim=1).cpu().numpy()
        return out


def optimize_consensus_batch(cand_imgs: np.ndarray, weights: np.ndarray,
                             n_steps: int = 35, lr: float = 0.30,
                             shifts: bool = True, ink_reg: float = 0.0,
                             init_mode: str = "mean"):
    """cand_imgs: (K, 64, 64), weights: (K,) summing to 1.
    Returns (p_cont, p_bin05, p_bin35) optimizing E_w[contour_scores(P, T_k)].
    """
    with torch.no_grad():
        w = torch.as_tensor(weights, dtype=torch.float32, device=DEVICE)
        tk = torch.as_tensor(cand_imgs[:, None], dtype=torch.float32, device=DEVICE)  # (K,1,64,64)
        wmean = (w[:, None, None, None] * tk).sum(dim=0, keepdim=True)
        if init_mode == "top1":
            init = tk[0:1] * 0.7 + wmean * 0.3
        elif init_mode == "mean":
            init = wmean.clamp(0.03, 0.97)
        elif init_mode == "sharp_mean":
            init = (wmean * 2.5).clamp(0.03, 0.97)
        logits = torch.logit(init.clamp(0.02, 0.98)).clone().detach()

    logits.requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=lr)
    K = len(cand_imgs)
    for st in range(n_steps):
        temp = 1.0 + 3.0 * (st / max(n_steps - 1, 1))
        p = torch.sigmoid(logits * temp).expand(K, -1, -1, -1)
        scores = sc.contour_scores(p, tk, border=8, shifts=shifts)
        loss = -(w * scores).sum()
        if ink_reg > 0:
            loss = loss + ink_reg * (p[0].mean() - 0.22).square()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        pc = torch.sigmoid(logits * 4.0).cpu().numpy()[0, 0]
    return pc


def test_task_decoding(task_name: str, sim_dict: dict, o_fast: np.ndarray, o_cf8: np.ndarray, n_eval: int = 250):
    _, bf, _ = load_images()
    idx = np.linspace(0, N_IMAGES - 1, n_eval, dtype=int)
    print(f"\n================ OCF DECODING BENCHMARK: {task_name} (n_eval={n_eval}) ================", flush=True)

    # 1. Standard selection rules (evaluated on BOTH mice!)
    methods = []
    for name, fn in [
        ("Raw Argmax",          lambda s: np.argmax(s, 1)),
        ("Sinkhorn b=2.0 Arg",  lambda s: np.argmax(cks.sinkhorn_log(cks.zrow(s), 2.0, 60, DEVICE), 1)),
        ("Sinkhorn b=3.0 Arg",  lambda s: np.argmax(cks.sinkhorn_log(cks.zrow(s), 3.0, 60, DEVICE), 1)),
        ("Sinkhorn b=4.0 Arg",  lambda s: np.argmax(cks.sinkhorn_log(cks.zrow(s), 4.0, 60, DEVICE), 1)),
        ("Sinkhorn b=3.0 Hung", lambda s: linear_sum_assignment(-cks.sinkhorn_log(cks.zrow(s), 3.0, 60, DEVICE))[1]),
        ("ExpOCF(Ofast) t=2.0", lambda s: fast_exp_ocf_select(get_calibrated_probs(s, 2.0, False), o_fast)),
        ("ExpOCF(Ofast) t=3.0", lambda s: fast_exp_ocf_select(get_calibrated_probs(s, 3.0, False), o_fast)),
        ("ExpOCF(Ofast) SH3",   lambda s: fast_exp_ocf_select(get_calibrated_probs(s, 0, True, 3.0), o_fast)),
        ("ExpOCF(Ofast) SH4",   lambda s: fast_exp_ocf_select(get_calibrated_probs(s, 0, True, 4.0), o_fast)),
        ("ExpOCF(CF8) t=2.0",   lambda s: fast_exp_ocf_select(get_calibrated_probs(s, 2.0, False), o_cf8)),
        ("ExpOCF(CF8) t=3.0",   lambda s: fast_exp_ocf_select(get_calibrated_probs(s, 3.0, False), o_cf8)),
        ("ExpOCF(CF8) SH3",     lambda s: fast_exp_ocf_select(get_calibrated_probs(s, 0, True, 3.0), o_cf8)),
    ]:
        ocfs, t1s = [], []
        for m, sim in sim_dict.items():
            pred = fn(sim)
            t1 = float((pred == np.arange(N_IMAGES)).mean())
            ocf = score_images_ocf(bf[pred[idx]], idx)
            ocfs.append(ocf); t1s.append(t1)
        print(f"  {name:22s} | mean Top1={np.mean(t1s):5.1%} | m1 OCF={ocfs[0]:5.2f} m2 OCF={ocfs[1]:5.2f} | MEAN OCF={np.mean(ocfs):5.2f}", flush=True)

    # 2. Check posterior-weighted continuous/binary SYNTHESIS (using top-K exact contour_scores!)
    print(f"  --- Testing Posterior-Weighted Consensus Synthesis ({task_name}, K=16) ---", flush=True)
    for tau, init_m in [(2.5, "mean"), (3.5, "top1"), (2.5, "sharp_mean")]:
        ocfs_c, ocfs_b, ocfs_s = [], [], []
        for m, sim in sim_dict.items():
            P = get_calibrated_probs(sim, tau=tau, use_sinkhorn=True, beta=tau)
            imgs_c = np.zeros((n_eval, 64, 64), dtype=np.float32)
            imgs_b = np.zeros((n_eval, 64, 64), dtype=np.float32)
            sel_s = np.zeros(n_eval, dtype=np.int64)
            K = 16
            for k, i in enumerate(idx):
                pr = P[i]
                top_k = np.argpartition(-pr, K - 1)[:K]
                top_k = top_k[np.argsort(-pr[top_k])]
                w = pr[top_k]
                w = w / max(w.sum(), 1e-12)
                if w[0] > 0.65:
                    imgs_c[k] = bf[top_k[0]]
                    imgs_b[k] = bf[top_k[0]]
                    sel_s[k] = top_k[0]
                else:
                    # Exact contour_scores reranking among top-K!
                    pc = optimize_consensus_batch(bf[top_k], w, n_steps=30, lr=0.25, shifts=False, init_mode=init_m)
                    imgs_c[k] = pc
                    imgs_b[k] = (pc >= 0.5).astype(np.float32)
                    # Also exact top-K bank selection maximizing E[contour_scores]
                    with torch.no_grad():
                        tk_t = torch.as_tensor(bf[top_k, None], device=DEVICE)
                        wt = torch.as_tensor(w, device=DEVICE)
                        ex = []
                        for c_i in range(min(8, K)):
                            ex.append(float((sc.contour_scores(tk_t[c_i:c_i+1].expand(K,-1,-1,-1), tk_t, border=8, shifts=False) * wt).sum().item()))
                        sel_s[k] = top_k[int(np.argmax(ex))]
            ocfs_c.append(score_images_ocf(imgs_c, idx))
            ocfs_b.append(score_images_ocf(imgs_b, idx))
            ocfs_s.append(score_images_ocf(bf[sel_s], idx))
        print(f"  Syn(t={tau:.1f},{init_m:10s}) | cont={np.mean(ocfs_c):5.2f} (m1={ocfs_c[0]:.2f} m2={ocfs_c[1]:.2f}) | bin={np.mean(ocfs_b):5.2f} | exactExpSel={np.mean(ocfs_s):5.2f}", flush=True)


def main():
    _, bf, _ = load_images()
    _, _, _, _, dnorm = cks.compute_visual_targets(bf, DEVICE)
    o_fast = cks.compute_o_fast_gpu(dnorm, DEVICE)
    o_cf8 = np.load(CACHE / "ocf_mat_feat8.npy")

    # Test on whatever sims exist in exp_cache/
    t2_sims = {}
    t3_sims = {}
    for m in ("mice1", "mice2"):
        p2 = CACHE / f"sim_t2_joint_em_{m}.npy"
        if not p2.exists():
            p2 = CACHE / f"sim_t2_eblda_em_{m}.npy"
        t2_sims[m] = np.load(p2)
        p3d = CACHE / f"sim_t3_deep_ens_{m}.npy"
        p3e = CACHE / f"sim_t3_eblda_{m}.npy"
        if p3d.exists() and p3e.exists():
            t3_sims[m] = 0.70 * cks.zrow(np.load(p3d)) + 0.30 * cks.zrow(np.load(p3e))
        else:
            t3_sims[m] = np.load(p3e)

    test_task_decoding("TASK 2 (s4)", t2_sims, o_fast, o_cf8, n_eval=250)
    test_task_decoding("TASK 3 (s1r3)", t3_sims, o_fast, o_cf8, n_eval=250)


if __name__ == "__main__":
    main()
