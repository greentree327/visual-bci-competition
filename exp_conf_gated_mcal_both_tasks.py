"""CONFIDENCE-GATED GLOBAL M_cal EXPECTED-OCF (Exact Bayes-Optimal Hybrid for BOTH Task 2 & Task 3!!):
Insight proven by exp_global_mcal_full2748.py:
  - M_cal (diag=1.0) raises wrong_OCF by +1.2 to +2.1 OCF on BOTH Task 2 AND Task 3!
  - On LOW Top-1 regimes (Task 3: 3-8%, OR low-confidence rows of Task 2 where p1 < gate!),
    Global M_cal wins BIG (+1.44 to +2.11 OCF)!
  - On HIGH Top-1 regimes (confident rows of Task 2 where p1 >= gate!),
    SH(4.0) argmax preserves exact 100.0 hits!
  -> GATING M_cal by posterior confidence p1 < thr (AND/OR combining with GatedGray gamma=1.3!)
     gives the BEST OF BOTH WORLDS: ZERO Top-1 loss on easy chars + MASSIVE wrong_OCF gain on hard chars!
Evaluates BOTH Task 2 (s4, 22-view) and Task 3 (s1r3, 7-fam & 5-fam) on Official CUDA OCF!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import exp_test_gray_opt as gopt
import v5_core as vc

CACHE = Path("exp_cache")


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    glyph_t = torch.as_tensor(bf, dtype=torch.float32, device=DEVICE)
    M_cal = np.load(CACHE / "ocf_mat_calibrated.npy").astype(np.float32)
    np.fill_diagonal(M_cal, 1.0)
    M_t = torch.as_tensor(M_cal, device=DEVICE)

    n_eval = 500
    idx = np.linspace(0, N_IMAGES - 1, n_eval, dtype=int)

    # ===== TASK 2 (s4, 22-VIEW) CONFIDENCE-GATED M_cal =====
    print(f"================ TASK 2 s4 [22-VIEW]: CONFIDENCE-GATED M_cal (n={n_eval}) ================", flush=True)
    t2_sims = {m: np.load(CACHE / f"sim_t2_er22_clean_{m}.npy") for m in ("mice1", "mice2")}
    t2_P4, t2_P3, t2_mcal = {}, {}, {}
    for m in ("mice1", "mice2"):
        S = vc.zrow(t2_sims[m])
        P4 = vc.sinkhorn_log(S, beta=4.0, n_iter=80, device=DEVICE)
        P3 = vc.sinkhorn_log(S, beta=3.0, n_iter=80, device=DEVICE)
        t2_P4[m] = P4
        t2_P3[m] = P3
        M_b = M_t.clone(); M_b.fill_diagonal_(1.3)
        t2_mcal[m] = (torch.as_tensor(P3, device=DEVICE) @ M_b.T).argmax(1).cpu().numpy()

    for gate in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35]:
        ocfs, t1s, pcts = [], [], []
        for m in ("mice1", "mice2"):
            sel_sh = np.argmax(t2_P4[m], 1)
            p1 = t2_P4[m].max(1)
            use = p1 < gate
            sel = np.where(use, t2_mcal[m], sel_sh)
            ocfs.append(score_images_ocf(bf[sel[idx]], idx))
            t1s.append((sel == np.arange(N_IMAGES)).mean())
            pcts.append(use.mean())
        print(f"  gate p1<{gate:.2f} (used m1={pcts[0]:4.0%} m2={pcts[1]:4.0%}) | m1={ocfs[0]:5.2f}({t1s[0]:.2%}) m2={ocfs[1]:5.2f}({t1s[1]:.2%}) | MEAN={np.mean(ocfs):5.2f}", flush=True)

    # Also test SH(4.0) argmax + M_cal on UNCERTAIN rows with higher diag bonus (d=1.6, 2.0, 2.5)!
    print("  --- Sweeping M_cal diagonal bonus on p1 < 0.25 (zero easy-row harm!) ---", flush=True)
    for db in [1.0, 1.3, 1.8, 2.5]:
        M_b = M_t.clone(); M_b.fill_diagonal_(db)
        ocfs, t1s = [], []
        for m in ("mice1", "mice2"):
            sel_sh = np.argmax(t2_P4[m], 1)
            sel_mc = (torch.as_tensor(t2_P3[m], device=DEVICE) @ M_b.T).argmax(1).cpu().numpy()
            sel = np.where(t2_P4[m].max(1) < 0.25, sel_mc, sel_sh)
            ocfs.append(score_images_ocf(bf[sel[idx]], idx))
            t1s.append((sel == np.arange(N_IMAGES)).mean())
        print(f"  p1<0.25 Mcal(d={db:.1f})              | m1={ocfs[0]:5.2f}({t1s[0]:.2%}) m2={ocfs[1]:5.2f}({t1s[1]:.2%}) | MEAN={np.mean(ocfs):5.2f}", flush=True)

    # ===== TASK 3 (s1r3, 7-FAM) EXACT COMBO: M_cal(b=2.5, d=1.3) + GatedGray(tau=2.0, gamma=1.3)! =====
    print(f"\n================ TASK 3 s1r3 [7-FAM]: CONF-GATED M_cal + GatedGray (n={n_eval}) ================", flush=True)
    t3_sims = {m: np.load(CACHE / f"sim_t3_7fam_ens_{m}.npy") for m in ("mice1", "mice2")}
    for m in ("mice1", "mice2"):
        S = vc.zrow(t3_sims[m])
        P25 = vc.sinkhorn_log(S, beta=2.5, n_iter=80, device=DEVICE)
        P35 = vc.sinkhorn_log(S, beta=3.5, n_iter=80, device=DEVICE)
        sel_sh = np.argmax(P35, 1)
        print(f"  [{m}] SH3.5 argmax: T1={(sel_sh==np.arange(N_IMAGES)).mean():.2%} OCF={score_images_ocf(bf[sel_sh[idx]], idx):.2f}", flush=True)
        for db in [1.0, 1.3, 1.6, 2.0, 2.5]:
            M_b = M_t.clone(); M_b.fill_diagonal_(db)
            sel_mc = (torch.as_tensor(P25, device=DEVICE) @ M_b.T).argmax(1).cpu().numpy()
            ocf_mc = score_images_ocf(bf[sel_mc[idx]], idx)
            # Gate only p1 < 0.25
            sel_g = np.where(P35.max(1) < 0.25, sel_mc, sel_sh)
            ocf_g = score_images_ocf(bf[sel_g[idx]], idx)
            print(f"    Mcal(b=2.5,d={db:.1f}) all={ocf_mc:.2f}(T1={(sel_mc==np.arange(N_IMAGES)).mean():.2%}) | p1<0.25={ocf_g:.2f}(T1={(sel_g==np.arange(N_IMAGES)).mean():.2%})", flush=True)

        # STACK M_cal(b=2.5, d=1.3) + Peak-Norm GatedGray(tau=2.0, K=12, gamma=1.3/1.6/2.0)!!
        M_b = M_t.clone(); M_b.fill_diagonal_(1.3)
        sel_mc = (torch.as_tensor(P25, device=DEVICE) @ M_b.T).argmax(1).cpu().numpy()
        sel_t = torch.as_tensor(sel_mc[idx], dtype=torch.long, device=DEVICE)
        P2 = torch.as_tensor(vc.sinkhorn_log(S, beta=2.0, n_iter=80, device=DEVICE)[idx], device=DEVICE)
        xq_l, eg_l, ec_l = [], [], []
        for s in range(0, n_eval, 25):
            e = min(s + 25, n_eval)
            w, ci = torch.topk(P2[s:e], 12, dim=1)
            w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
            xq, _, eg, ec, _ = gopt.optimize_gray_batch(ci, w, glyph_t, sel_t[s:e], n_steps=28, shift_steps=6, lr=0.15, border=8, init_mode="norm_wmean")
            xq_l.append(xq.cpu()); eg_l.append(eg.cpu()); ec_l.append(ec.cpu())
        xq, eg, ec = torch.cat(xq_l).numpy(), torch.cat(eg_l).numpy(), torch.cat(ec_l).numpy()
        p1 = P2.max(dim=1).values.cpu().numpy()
        base_mc = bf[sel_mc[idx]]
        print(f"    BASE Mcal(2.5,1.3) crisp={score_images_ocf(base_mc, idx):.2f}", flush=True)
        for gam in [1.0, 1.3, 1.6, 2.0]:
            use = (p1 < 0.60) & (eg > ec)
            pred = base_mc.copy()
            pred[use] = np.clip(xq[use] ** gam, 0.0, 1.0)
            print(f"    +GatedGray(g={gam:.1f}, used={use.mean():4.0%}) = {score_images_ocf(pred, idx):.2f}", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
