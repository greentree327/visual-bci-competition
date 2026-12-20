"""TEST 1: Top-K Truncated P @ M_v3.T (eliminates 2,700-char tail hub bias!)
  - On BOTH Task 2 (s4, 22-view, prev 40.54) & Task 3 (s1r3, v5.2, prev 22.64)!
  - Zero retraining! Evaluates full 2,748 Official CUDA OCF on winning K!
TEST 2: Same-Session Fine-Tuned `AlBiGRU` + `Aligned FastDilated-CLIP` (ocf=0.00, 40-250ms!)
  on Task 3 s1r3!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import v5_core as vc

CACHE = Path("exp_cache")


def topk_mcal_select(P_t: torch.Tensor, M_t: torch.Tensor, K: int, diag_b: float = 1.0):
    """Truncate P_t to top-K per row, renormalize, then select argmax_j (P_k @ M_t.T) — kills tail hub bias!"""
    if K >= P_t.shape[1]:
        Pk = P_t
    else:
        vals, idxs = torch.topk(P_t, K, dim=1)
        vals = vals / vals.sum(dim=1, keepdim=True).clamp_min(1e-12)
        Pk = torch.zeros_like(P_t)
        Pk.scatter_(1, idxs, vals)
    Mb = M_t if diag_b == 1.0 else (M_t + (diag_b - 1.0) * torch.eye(P_t.shape[1], device=P_t.device))
    return (Pk @ Mb.T).argmax(1).cpu().numpy()


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    idx_all = np.arange(N_IMAGES)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)

    # ===== 1. TASK 2 [22-VIEW]: Top-K Truncated P @ M_v3.T (FULL 2,748 fast screen at n=500 -> full 2,748!) =====
    idx_500 = np.linspace(0, N_IMAGES - 1, 500, dtype=int)
    print("================ TASK 2 s4 [22-VIEW]: TOP-K TRUNCATED P @ M_v3.T (n=500 -> FULL 2,748) ================", flush=True)
    s_t2 = {m: np.load(CACHE / f"sim_t2_v53_gru_{m}.npy") for m in ("mice1", "mice2")}
    P_t2 = {b: {m: torch.as_tensor(vc.sinkhorn_log(vc.zrow(s_t2[m]), beta=b, n_iter=80, device=DEVICE), device=DEVICE) for m in ("mice1", "mice2")} for b in (4.0, 6.0, 7.5)}
    best_t2 = (0.0,)
    for b in (4.0, 6.0, 7.5):
        for K in (8, 16, 32, 64, 2748):
            for db in (1.0, 1.3):
                ocfs, t1s = [], []
                for m in ("mice1", "mice2"):
                    sel = topk_mcal_select(P_t2[b][m], M_v3, K, db)
                    ocfs.append(score_images_ocf(bf[sel[idx_500]], idx_500))
                    t1s.append((sel == idx_all).mean())
                mn = float(np.mean(ocfs))
                if K in (8, 16, 32, 2748):
                    print(f"  T2 b={b:.1f} K={K:4d} d={db:.1f} | m1={ocfs[0]:5.2f}({t1s[0]:.2%}) m2={ocfs[1]:5.2f}({t1s[1]:.2%}) | MEAN={mn:5.2f}", flush=True)
                if mn > best_t2[0]:
                    best_t2 = (mn, b, K, db)

    # ===== 2. TASK 3 [v5.2]: Top-K Truncated P @ M_v3.T (n=500 -> FULL 2,748!) =====
    print("\n================ TASK 3 s1r3 [v5.2]: TOP-K TRUNCATED P @ M_v3.T (n=500 -> FULL 2,748) ================", flush=True)
    s_t3 = {m: np.load(CACHE / f"sim_t3_v52_final_{m}.npy") for m in ("mice1", "mice2")}
    P_t3 = {b: {m: torch.as_tensor(vc.sinkhorn_log(vc.zrow(s_t3[m]), beta=b, n_iter=80, device=DEVICE), device=DEVICE) for m in ("mice1", "mice2")} for b in (2.5, 3.0, 4.0)}
    best_t3 = (0.0,)
    for b in (2.5, 3.0, 4.0):
        for K in (8, 16, 32, 64, 2748):
            for db in (1.0, 1.3):
                ocfs, t1s = [], []
                for m in ("mice1", "mice2"):
                    sel = topk_mcal_select(P_t3[b][m], M_v3, K, db)
                    ocfs.append(score_images_ocf(bf[sel[idx_500]], idx_500))
                    t1s.append((sel == idx_all).mean())
                mn = float(np.mean(ocfs))
                if K in (8, 16, 32, 2748):
                    print(f"  T3 b={b:.1f} K={K:4d} d={db:.1f} | m1={ocfs[0]:5.2f}({t1s[0]:.2%}) m2={ocfs[1]:5.2f}({t1s[1]:.2%}) | MEAN={mn:5.2f}", flush=True)
                if mn > best_t3[0]:
                    best_t3 = (mn, b, K, db)

    # FULL 2,748 VERIFICATION ON BOTH WINNERS!!
    print(f"\n================ EXACT FULL 2,748 (T2 best={best_t2[1:]}, T3 best={best_t3[1:]}) ================", flush=True)
    for lbl, Pd, (b, K, db), base in [("TASK 2 [22-VIEW]", P_t2, best_t2[1:], 29.98), ("TASK 3 [v5.2]", P_t3, best_t3[1:], 20.44)]:
        ocfs, t1s, ws = [], [], []
        for m in ("mice1", "mice2"):
            sel = topk_mcal_select(Pd[b][m], M_v3, K, db)
            t1 = float((sel == idx_all).mean())
            ocf = score_images_ocf(bf[sel], idx_all)
            ocfs.append(ocf); t1s.append(t1); ws.append((ocf - 100*t1) / max(1 - t1, 1e-6))
        print(f"  {lbl:18s} b={b:.1f} K={K:4d} d={db:.1f} | m1={ocfs[0]:5.2f}({t1s[0]:.2%},w={ws[0]:4.1f}) m2={ocfs[1]:5.2f}({t1s[1]:.2%},w={ws[1]:4.1f}) | MEAN={np.mean(ocfs):5.2f} ({np.mean(ocfs)-base:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
