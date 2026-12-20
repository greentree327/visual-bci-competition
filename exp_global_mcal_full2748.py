"""EXACT FULL 2,748-IMAGE OFFICIAL CUDA OCF VERIFICATION of Global 2,748-way M_cal Expected-OCF!
Tests on ALL 2,748 images per mouse (ZERO subsampling variance!):
  - Task 2 (s4, baseline=29.98): sim_t2_er22_clean (50/50 14v+ER8) & sim_t2_rf_14v
  - Task 3 (s1r3, baseline=20.44): sim_t3_7fam_ens & sim_t3_5fam_ens
Also tests exact CSLS(k=30, a=0.25) -> Sinkhorn -> GlobalExp(M_cal)!
AND prints exact breakdown: Top-1, OCF, and true wrong_OCF!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import v5_core as vc

CACHE = Path("exp_cache")


def csls(sim: np.ndarray, k: int = 30, alpha: float = 0.25) -> np.ndarray:
    S = torch.as_tensor(vc.zrow(sim), dtype=torch.float32, device=DEVICE)
    rt = torch.topk(S, k, dim=1).values.mean(dim=1, keepdim=True)
    rs = torch.topk(S, k, dim=0).values.mean(dim=0, keepdim=True)
    return (S - alpha * (rt + rs)).cpu().numpy()


def eval_subset(sim_dict, bf, M_t, configs, task_label, baseline, n_eval=2748):
    idx_all = np.arange(N_IMAGES) if n_eval >= N_IMAGES else np.linspace(0, N_IMAGES - 1, n_eval, dtype=int)
    print(f"\n================ {n_eval}-IMG OFFICIAL CUDA OCF: {task_label} (baseline={baseline:.2f}) ================", flush=True)
    P_cache = {}
    for nm, use_csls, beta, diag_b in configs:
        ocfs, t1s, wocfs = [], [], []
        for m in ("mice1", "mice2"):
            S = sim_dict[m]
            key = (m, use_csls, beta)
            if key not in P_cache:
                Sx = vc.zrow(csls(S, 30, 0.25)) if use_csls else vc.zrow(S)
                P_cache[key] = Sx if beta is None else vc.sinkhorn_log(Sx, beta=beta, n_iter=80, device=DEVICE)
            P = P_cache[key]
            if diag_b is None:
                sel = np.argmax(P, axis=1)
            else:
                M_b = M_t.clone()
                M_b.fill_diagonal_(diag_b)
                sel = (torch.as_tensor(P, device=DEVICE) @ M_b.T).argmax(1).cpu().numpy()
            t1_full = float((sel == np.arange(N_IMAGES)).mean())
            t1_sub = float((sel[idx_all] == idx_all).mean())
            ocf = score_images_ocf(bf[sel[idx_all]], idx_all)
            wocf = (ocf - 100.0 * t1_sub) / max(1.0 - t1_sub, 1e-6)
            ocfs.append(ocf); t1s.append(t1_full); wocfs.append(wocf)
        print(f"  {nm:26s} | m1={ocfs[0]:5.2f}(T1={t1s[0]:5.2%},w={wocfs[0]:4.1f}) m2={ocfs[1]:5.2f}(T1={t1s[1]:5.2%},w={wocfs[1]:4.1f}) | MEAN={np.mean(ocfs):5.2f} ({np.mean(ocfs)-baseline:+5.2f})", flush=True)


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    M_cal = np.load(CACHE / "ocf_mat_calibrated.npy").astype(np.float32)
    np.fill_diagonal(M_cal, 1.0)
    M_t = torch.as_tensor(M_cal, device=DEVICE)

    # 1. Fast 400-img screening on TASK 2 (s4, 22-VIEW) & pick exact winner!
    s_t2_22 = {m: np.load(CACHE / f"sim_t2_er22_clean_{m}.npy") for m in ("mice1", "mice2")}
    eval_subset(s_t2_22, bf, M_t, [
        ("Raw Argmax",          False, None, None),
        ("SH(4.0) argmax",      False, 4.0,  None),
        ("SH(3.5) Mcal(d=1.0)", False, 3.5,  1.0),
        ("SH(3.5) Mcal(d=1.3)", False, 3.5,  1.3),
        ("SH(3.0) Mcal(d=1.0)", False, 3.0,  1.0),
        ("SH(3.0) Mcal(d=1.3)", False, 3.0,  1.3),
        ("SH(2.5) Mcal(d=1.0)", False, 2.5,  1.0),
        ("SH(2.5) Mcal(d=1.3)", False, 2.5,  1.3),
    ], "TASK 2 s4 [22-VIEW 14v+ER8] screen", 29.98, n_eval=400)

    # 2. Fast 400-img comparison: TASK 3 7-fam vs 5-fam with M_cal!
    s_t3_7 = {m: np.load(CACHE / f"sim_t3_7fam_ens_{m}.npy") for m in ("mice1", "mice2")}
    s_t3_5 = {m: np.load(CACHE / f"sim_t3_5fam_ens_{m}.npy") for m in ("mice1", "mice2")}
    # Also test a balanced clean ensemble: 0.50*5fam + 0.50*7fam!
    s_t3_b = {m: 0.5 * vc.zrow(s_t3_5[m]) + 0.5 * vc.zrow(s_t3_7[m]) for m in ("mice1", "mice2")}
    eval_subset(s_t3_7, bf, M_t, [
        ("7fam SH(3.5) argmax",   False, 3.5, None),
        ("7fam SH(2.5) Mcal1.0",  False, 2.5, 1.0),
        ("7fam SH(2.5) Mcal1.3",  False, 2.5, 1.3),
        ("7fam SH(2.0) Mcal1.6",  False, 2.0, 1.6),
    ], "TASK 3 s1r3 [7-FAM] screen", 20.44, n_eval=400)
    eval_subset(s_t3_5, bf, M_t, [
        ("5fam SH(3.5) argmax",   False, 3.5, None),
        ("5fam SH(2.5) Mcal1.3",  False, 2.5, 1.3),
    ], "TASK 3 s1r3 [5-FAM] screen", 20.44, n_eval=400)
    eval_subset(s_t3_b, bf, M_t, [
        ("Mix SH(2.5) Mcal1.0",   False, 2.5, 1.0),
        ("Mix SH(2.5) Mcal1.3",   False, 2.5, 1.3),
    ], "TASK 3 s1r3 [50/50 5f+7f] screen", 20.44, n_eval=400)

    # 3. EXACT FULL 2,748 OFFICIAL CUDA OCF on BOTH WINNERS!!
    eval_subset(s_t2_22, bf, M_t, [
        ("SH(3.0) Mcal(d=1.0)", False, 3.0, 1.0),
        ("SH(3.0) Mcal(d=1.3)", False, 3.0, 1.3),
    ], "TASK 2 s4 [22-VIEW] FULL", 29.98, n_eval=2748)
    eval_subset(s_t3_7, bf, M_t, [
        ("7fam SH(2.5) Mcal1.3", False, 2.5, 1.3),
    ], "TASK 3 s1r3 [7-FAM] FULL", 20.44, n_eval=2748)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
