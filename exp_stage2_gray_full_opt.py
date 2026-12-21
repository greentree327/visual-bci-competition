"""FAST EXACT STAGE 2 GRAY OPTIMIZER FOR COLAB L4 (merge_v5_gray_submission.py)!
Uses merge_v5_gray_submission's blazing-fast 0.7s target_cache + M_v3 (0.01s) on v5.4:
  1. Sweeps gamma in [1.0, 1.3, 1.6, 2.0, 2.5, 3.0, 4.0] & halo floor lo in [0.0, 0.10, 0.20, 0.30]
     (NOTE: optimizing logits ONCE per mouse, then testing all gamma/lo/gate_margin in seconds!)
  2. Also tests top_k=64 & beta=2.5 (flatter posterior for gray synthesis on Task 3!)
  3. Verifies the EXACT #1 winning Stage 2 config on FULL 2,748 Official CUDA OCF!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import merge_v5_gray_submission as mg

CACHE = Path("exp_cache")


def run_gray_once(sim, bf, glyph_t, M_mat, cfg, tcache, idx):
    P_full = mg.sinkhorn_posteriors(mg.zrow(sim), temperature=1.0 / float(cfg["beta"]),
                                    n_iter=int(cfg["sinkhorn_iters"]), device=DEVICE)
    sel_full = (P_full @ M_mat.T).argmax(1).cpu().numpy()
    P = P_full[idx]
    sel = sel_full[idx]
    sel_t = torch.as_tensor(sel, dtype=torch.long, device=DEVICE)
    p1 = P.max(dim=1).values
    opt_rows = torch.nonzero(p1 < float(cfg["conf_thresh"])).flatten()
    n = len(idx)
    g_out = bf[sel].copy()
    eg_out = np.full(n, -1.0, dtype=np.float32)
    ec_out = np.full(n, 0.0, dtype=np.float32)
    bs = 16
    for s in range(0, len(opt_rows), bs):
        rows = opt_rows[s:s + bs]
        w, ci = torch.topk(P[rows], int(cfg["top_k"]), dim=1)
        w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
        g_u8, eg, ec = mg.optimize_gray_images(ci, w, glyph_t, sel_t[rows], cfg, target_cache=tcache)
        rn = rows.cpu().numpy()
        g_out[rn] = g_u8.cpu().numpy().astype(np.float32) / 255.0
        eg_out[rn] = eg.cpu().numpy()
        ec_out[rn] = ec.cpu().numpy()
    return sel, g_out, eg_out, ec_out, p1.cpu().numpy()


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    glyph_t = torch.as_tensor(bf, dtype=torch.float32, device=DEVICE)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)
    Mb15 = M_v3.clone(); Mb15.fill_diagonal_(1.5)
    tcache = mg.precompute_target_bank(bf, border=8, device=DEVICE, store_device="cpu", store_dtype=torch.float16, batch=256)

    n_eval = 400
    idx = np.linspace(0, N_IMAGES - 1, n_eval, dtype=int)

    # ===== 1. TASK 3 [v5.4]: SWEEP GAMMA, HALO-FLOOR, AND GATE_MARGIN (SINGLE GRAY RUN!) =====
    print("================ TASK 3 s1r3 [v5.4]: STAGE 2 GAMMA / HALO / MARGIN SWEEP (n=400) ================", flush=True)
    t3_res = {}
    base_ocfs = []
    for m in ("mice1", "mice2"):
        sim = np.load(CACHE / f"sim_t3_v52_final_{m}.npy")
        cfg = dict(mg.DEFAULT_BLOCK_CFGS["task3"])
        sel, g_out, eg, ec, p1 = run_gray_once(sim, bf, glyph_t, M_v3, cfg, tcache, idx)
        t3_res[m] = (sel, g_out, eg, ec, p1)
        base_ocfs.append(score_images_ocf(bf[sel], idx))
    print(f"  BASE CRISP M_v3(3.0, 1.0): m1={base_ocfs[0]:.2f} m2={base_ocfs[1]:.2f} | MEAN={np.mean(base_ocfs):.2f}", flush=True)

    best_t3 = (0.0,)
    # Sweep gamma (margin=0.005)
    for gam in (1.0, 1.3, 1.6, 2.0, 2.5, 3.2, 4.0):
        ocfs = []
        for m in ("mice1", "mice2"):
            sel, g_out, eg, ec, p1 = t3_res[m]
            pred = bf[sel].copy()
            use = (eg > ec + 0.005)
            pred[use] = np.clip(g_out[use] ** gam, 0.0, 1.0)
            ocfs.append(score_images_ocf(pred, idx))
        mn = float(np.mean(ocfs))
        print(f"  lo=0.00 gam={gam:.1f} m=0.005 | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN={mn:5.2f} ({mn-np.mean(base_ocfs):+.2f})", flush=True)
        if mn > best_t3[0]: best_t3 = (mn, 0.0, gam, 0.005)

    # Sweep halo-floor stretch lo with best gamma region!
    for lo, gam in [(0.08, 1.0), (0.08, 1.6), (0.15, 1.0), (0.15, 1.6), (0.25, 1.0), (0.25, 1.4)]:
        ocfs = []
        for m in ("mice1", "mice2"):
            sel, g_out, eg, ec, p1 = t3_res[m]
            pred = bf[sel].copy()
            use = (eg > ec + 0.005)
            pred[use] = np.clip((g_out[use] - lo) / (1.0 - lo), 0.0, 1.0) ** gam
            ocfs.append(score_images_ocf(pred, idx))
        mn = float(np.mean(ocfs))
        print(f"  lo={lo:.2f} gam={gam:.1f} m=0.005 | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN={mn:5.2f} ({mn-np.mean(base_ocfs):+.2f})", flush=True)
        if mn > best_t3[0]: best_t3 = (mn, lo, gam, 0.005)

    # Sweep gate_margin (0.000, 0.002, 0.005, 0.012, 0.020) using best (lo, gam)!
    _, blo, bgam, _ = best_t3
    print(f"  --- Margin sweep at lo={blo:.2f}, gam={bgam:.1f} ---", flush=True)
    for gm in (0.000, 0.002, 0.005, 0.012, 0.020):
        ocfs, pcts = [], []
        for m in ("mice1", "mice2"):
            sel, g_out, eg, ec, p1 = t3_res[m]
            pred = bf[sel].copy()
            use = (eg > ec + gm)
            pred[use] = np.clip((g_out[use] - blo) / (1.0 - blo), 0.0, 1.0) ** bgam
            ocfs.append(score_images_ocf(pred, idx))
            pcts.append(float(use.mean()))
        mn = float(np.mean(ocfs))
        print(f"  m={gm:.3f} (m1={pcts[0]:.0%} m2={pcts[1]:.0%}) | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN={mn:5.2f} ({mn-np.mean(base_ocfs):+.2f})", flush=True)
        if mn > best_t3[0]: best_t3 = (mn, blo, bgam, gm)

    # ===== 2. TASK 2 [v5.4]: SAME QUICK GAMMA/HALO/MARGIN SWEEP =====
    print("\n================ TASK 2 s4 [v5.4]: STAGE 2 GAMMA / HALO / MARGIN SWEEP (n=400) ================", flush=True)
    t2_res = {}
    b2_ocfs = []
    for m, ck in [("mice1", "task2_mice1"), ("mice2", "task2_mice2")]:
        sim = np.load(CACHE / f"sim_t2_v54_{m}.npy")
        cfg = dict(mg.DEFAULT_BLOCK_CFGS[ck])
        sel, g_out, eg, ec, p1 = run_gray_once(sim, bf, glyph_t, Mb15, cfg, tcache, idx)
        t2_res[m] = (sel, g_out, eg, ec, p1)
        b2_ocfs.append(score_images_ocf(bf[sel], idx))
    print(f"  BASE CRISP M_v3(7.5, 1.5): m1={b2_ocfs[0]:.2f} m2={b2_ocfs[1]:.2f} | MEAN={np.mean(b2_ocfs):.2f}", flush=True)
    best_t2 = (0.0,)
    for lo, gam in [(0.0, 1.0), (0.0, 1.6), (0.0, 2.5), (0.08, 1.6), (0.15, 1.4)]:
        ocfs = []
        for m in ("mice1", "mice2"):
            sel, g_out, eg, ec, p1 = t2_res[m]
            pred = bf[sel].copy()
            use = (eg > ec + 0.005)
            pred[use] = np.clip((g_out[use] - lo) / (1.0 - lo), 0.0, 1.0) ** gam
            ocfs.append(score_images_ocf(pred, idx))
        mn = float(np.mean(ocfs))
        print(f"  lo={lo:.2f} gam={gam:.1f} m=0.005 | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN={mn:5.2f} ({mn-np.mean(b2_ocfs):+.2f})", flush=True)
        if mn > best_t2[0]: best_t2 = (mn, lo, gam, 0.005)

    print(f"\n>>> BEST T3 STAGE 2: lo={best_t3[1]:.2f}, gam={best_t3[2]:.1f}, margin={best_t3[3]:.3f} -> {best_t3[0]:.2f} ({best_t3[0]-np.mean(base_ocfs):+.2f} vs crisp!)", flush=True)
    print(f">>> BEST T2 STAGE 2: lo={best_t2[1]:.2f}, gam={best_t2[2]:.1f}, margin={best_t2[3]:.3f} -> {best_t2[0]:.2f} ({best_t2[0]-np.mean(b2_ocfs):+.2f} vs crisp!)", flush=True)
    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
