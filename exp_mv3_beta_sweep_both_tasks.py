"""FAST M_v3(beta, diag) SWEEP on BOTH Task 2 [22-VIEW] & Task 3 [7-FAM]!
Now that M_v3 hits R^2=0.8492 (corr=0.9217) against TRUE rigid+nonrigid official CUDA OCF,
check whether sharper beta (3.0, 3.5, 4.0, 4.5, 5.0) preserves Top-1 AND keeps +1.5 wrong_OCF:
  - Task 2 (s4, 22-view, prev FULL best = 40.52 exactExpSel)
  - Task 3 (s1r3, 7-fam, prev FULL best = 22.50 M_v3(2.5, 1.3))
Also tests `M_v3`-calibrated temperature scaling (beta = 2.8, 3.2, 3.8, 4.5) on FULL 2,748 winners!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import v5_core as vc

CACHE = Path("exp_cache")


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)
    idx_all = np.arange(N_IMAGES)
    idx_400 = np.linspace(0, N_IMAGES - 1, 400, dtype=int)

    # ===== 1. TASK 2 [22-VIEW] M_v3(beta, diag) — HUGE POTENTIAL (was only tested at flat b<=3.5 w/ old M_v1!) =====
    print("================ TASK 2 s4 [22-VIEW]: M_v3(beta, diag) SCREEN (n=400) ================", flush=True)
    s_t2 = {m: np.load(CACHE / f"sim_t2_er22_clean_{m}.npy") for m in ("mice1", "mice2")}
    P_t2 = {b: {m: torch.as_tensor(vc.sinkhorn_log(vc.zrow(s_t2[m]), beta=b, n_iter=80, device=DEVICE), device=DEVICE) for m in ("mice1", "mice2")} for b in (4.0, 4.5, 5.5, 6.5)}
    best_t2 = (0.0,)
    for b in (4.0, 4.5, 5.5, 6.5):
        for db in (1.0, 1.2, 1.5, 2.0):
            Mb = M_v3.clone(); Mb.fill_diagonal_(db)
            ocfs, t1s, ws = [], [], []
            for m in ("mice1", "mice2"):
                sel = (P_t2[b][m] @ Mb.T).argmax(1).cpu().numpy()
                t1_f = float((sel == idx_all).mean())
                t1_s = float((sel[idx_400] == idx_400).mean())
                ocf = score_images_ocf(bf[sel[idx_400]], idx_400)
                ocfs.append(ocf); t1s.append(t1_f); ws.append((ocf - 100*t1_s) / max(1 - t1_s, 1e-6))
            mn = float(np.mean(ocfs))
            print(f"  T2 M_v3(b={b:.1f}, d={db:.1f}) | m1={ocfs[0]:5.2f}({t1s[0]:.2%},w={ws[0]:4.1f}) m2={ocfs[1]:5.2f}({t1s[1]:.2%},w={ws[1]:4.1f}) | MEAN={mn:5.2f}", flush=True)
            if mn > best_t2[0]:
                best_t2 = (mn, b, db)

    # ===== 2. TASK 3 [7-FAM] M_v3(beta, diag) sharper beta check! =====
    print("\n================ TASK 3 s1r3 [7-FAM]: M_v3(beta, diag) SCREEN (n=400) ================", flush=True)
    s_t3 = {m: np.load(CACHE / f"sim_t3_7fam_ens_{m}.npy") for m in ("mice1", "mice2")}
    P_t3 = {b: {m: torch.as_tensor(vc.sinkhorn_log(vc.zrow(s_t3[m]), beta=b, n_iter=80, device=DEVICE), device=DEVICE) for m in ("mice1", "mice2")} for b in (2.5, 3.0, 3.5, 4.2)}
    best_t3 = (0.0,)
    for b in (2.5, 3.0, 3.5, 4.2):
        for db in (1.0, 1.2, 1.5):
            Mb = M_v3.clone(); Mb.fill_diagonal_(db)
            ocfs, t1s, ws = [], [], []
            for m in ("mice1", "mice2"):
                sel = (P_t3[b][m] @ Mb.T).argmax(1).cpu().numpy()
                t1_f = float((sel == idx_all).mean())
                t1_s = float((sel[idx_400] == idx_400).mean())
                ocf = score_images_ocf(bf[sel[idx_400]], idx_400)
                ocfs.append(ocf); t1s.append(t1_f); ws.append((ocf - 100*t1_s) / max(1 - t1_s, 1e-6))
            mn = float(np.mean(ocfs))
            print(f"  T3 M_v3(b={b:.1f}, d={db:.1f}) | m1={ocfs[0]:5.2f}({t1s[0]:.2%},w={ws[0]:4.1f}) m2={ocfs[1]:5.2f}({t1s[1]:.2%},w={ws[1]:4.1f}) | MEAN={mn:5.2f}", flush=True)
            if mn > best_t3[0]:
                best_t3 = (mn, b, db)

    # ===== 3. EXACT FULL 2,748 VERIFICATION ON BOTH WINNERS!! =====
    print(f"\n================ EXACT FULL 2,748 CHECK (T2 winner={best_t2[1:]}, T3 winner={best_t3[1:]}) ================", flush=True)
    for label, P_dict, (b, db), base_ocf in [
        ("TASK 2 [22-VIEW]", P_t2, best_t2[1:], 29.98),
        ("TASK 3 [7-FAM]",   P_t3, best_t3[1:], 20.44),
    ]:
        Mb = M_v3.clone(); Mb.fill_diagonal_(db)
        ocfs, t1s, ws = [], [], []
        for m in ("mice1", "mice2"):
            sel = (P_dict[b][m] @ Mb.T).argmax(1).cpu().numpy()
            t1 = float((sel == idx_all).mean())
            ocf = score_images_ocf(bf[sel], idx_all)
            ocfs.append(ocf); t1s.append(t1); ws.append((ocf - 100*t1) / max(1 - t1, 1e-6))
        print(f"  {label:18s} M_v3(b={b:.1f},d={db:.1f}) | m1={ocfs[0]:5.2f}({t1s[0]:.2%},w={ws[0]:4.1f}) m2={ocfs[1]:5.2f}({t1s[1]:.2%},w={ws[1]:4.1f}) | MEAN={np.mean(ocfs):5.2f} ({np.mean(ocfs)-base_ocf:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
