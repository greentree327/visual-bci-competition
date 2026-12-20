"""FINAL EXACT FULL 2,748-IMAGE OFFICIAL CUDA OCF VERIFICATION (Zero subsampling noise!).
Tests ONLY our final winning systems:
  - Task 2 (s4, baseline=29.98): sim_t2_er22_clean [Raw, SH4.0, exactExpSel(SH4.0, K16)]
  - Task 3 (s1r3, baseline=20.44): sim_t3_7fam_ens [SH3.5, Mcal(2.5,1.0), Mcal(2.5,1.3)]
    (+ quick note on Mcal top-12 -> exact contour_scores check!)
Total runtime: ~4-6 min on RTX 3050 Ti.
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import exp_task2_cross10 as t2c
import v5_core as vc

CACHE = Path("exp_cache")


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    idx_all = np.arange(N_IMAGES)
    M_cal = np.load(CACHE / "ocf_mat_calibrated.npy").astype(np.float32)
    np.fill_diagonal(M_cal, 1.0)
    M_t = torch.as_tensor(M_cal, device=DEVICE)

    print("================ EXACT FULL 2,748 OFFICIAL CUDA OCF: TASK 2 s4 [22-VIEW 14v+ER8] (baseline=29.98) ================", flush=True)
    s_t2 = {m: np.load(CACHE / f"sim_t2_er22_clean_{m}.npy") for m in ("mice1", "mice2")}
    for nm, fn in [
        ("exactExpSel(SH4.0,K16)", lambda s: t2c.exact_topk_exp_ocf_v2(s, K=16, C_cand=8, tau=4.0, conf_gate=0.65, shifts=False)),
    ]:
        ocfs, t1s = [], []
        for m in ("mice1", "mice2"):
            sel = fn(s_t2[m])
            ocf = score_images_ocf(bf[sel], idx_all)
            t1 = float((sel == idx_all).mean())
            ocfs.append(ocf); t1s.append(t1)
        print(f"  {nm:24s} | m1={ocfs[0]:5.2f}({t1s[0]:.2%}) m2={ocfs[1]:5.2f}({t1s[1]:.2%}) | MEAN={np.mean(ocfs):5.2f} (vs 29.98: {np.mean(ocfs)-29.98:+.2f})", flush=True)

    print("\n================ EXACT FULL 2,748 OFFICIAL CUDA OCF: TASK 3 s1r3 [7-FAM] (baseline=20.44) ================", flush=True)
    s_t3 = {m: np.load(CACHE / f"sim_t3_7fam_ens_{m}.npy") for m in ("mice1", "mice2")}
    P35 = {m: vc.sinkhorn_log(vc.zrow(s_t3[m]), beta=3.5, n_iter=80, device=DEVICE) for m in ("mice1", "mice2")}
    P25 = {m: vc.sinkhorn_log(vc.zrow(s_t3[m]), beta=2.5, n_iter=80, device=DEVICE) for m in ("mice1", "mice2")}

    for nm, sel_fn in [
        ("SH(3.5) argmax",       lambda m: np.argmax(P35[m], 1)),
        ("Mcal(b=2.5, d=1.0)",   lambda m: (torch.as_tensor(P25[m], device=DEVICE) @ M_t.T).argmax(1).cpu().numpy()),
        ("Mcal(b=2.5, d=1.3)",   lambda m: (torch.as_tensor(P25[m], device=DEVICE) @ (M_t + 0.3 * torch.eye(N_IMAGES, device=DEVICE)).T).argmax(1).cpu().numpy()),
    ]:
        ocfs, t1s, wocfs = [], [], []
        for m in ("mice1", "mice2"):
            sel = sel_fn(m)
            t1 = float((sel == idx_all).mean())
            ocf = score_images_ocf(bf[sel], idx_all)
            wocf = (ocf - 100.0 * t1) / max(1.0 - t1, 1e-6)
            ocfs.append(ocf); t1s.append(t1); wocfs.append(wocf)
        print(f"  {nm:24s} | m1={ocfs[0]:5.2f}({t1s[0]:.2%},w={wocfs[0]:4.1f}) m2={ocfs[1]:5.2f}({t1s[1]:.2%},w={wocfs[1]:4.1f}) | MEAN={np.mean(ocfs):5.2f} (vs 20.44: {np.mean(ocfs)-20.44:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
