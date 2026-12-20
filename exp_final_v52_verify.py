"""FINAL EXACT FULL 2,748-IMAGE OFFICIAL CUDA OCF VERIFICATION (v5.2):
  1. Task 3 (s1r3, baseline=20.44): clean 0.80 * 7fam + 0.20 * AlBiGRU4-CE (no Mv3-KL blur!)
     + M_v3(b=2.5, d=1.3) vs M_v3(b=2.7, d=1.3) vs 7-fam (22.50)
  2. Task 2 (s4, baseline=29.98): 22-view [14v+ER8] + M_v3(b=7.5, d=1.5) (0.01s!) vs prev 40.43/40.52!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import v5_core as vc

CACHE = Path("exp_cache")


def quick_m(sim):
    r = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return float((r == 1).mean()), float((r <= 5).mean()), float((r <= 20).mean()), float((1.0 / r).mean())


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    idx_all = np.arange(N_IMAGES)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)

    # 1. Task 3 clean v5.2 = 0.80 * 7fam + 0.20 * AlBiGRU4-CE (beat 7fam on BOTH mice!)
    print("================ TASK 3 s1r3 [v5.2 = 0.80*7f + 0.20*AlBiGRU4-CE] FULL 2,748 (baseline=20.44) ================", flush=True)
    s_t3 = {}
    for m in ("mice1", "mice2"):
        s7 = vc.zrow(np.load(CACHE / f"sim_t3_7fam_ens_{m}.npy"))
        sg = vc.zrow(np.load(CACHE / f"sim_t3_albigru4_ce_{m}.npy"))
        sc = 0.80 * s7 + 0.20 * sg
        s_t3[m] = sc
        np.save(CACHE / f"sim_t3_v52_final_{m}.npy", sc)
        t1, t5, t20, mrr = quick_m(sc)
        print(f"  {m:5s} Raw: Top1={t1:.2%} Top5={t5:.2%} Top20={t20:.2%} MRR={mrr:.4f}", flush=True)

    for nm, b, db in [
        ("v5.2 M_v3(2.5, 1.3)", 2.5, 1.3),
        ("v5.2 M_v3(2.7, 1.3)", 2.7, 1.3),
    ]:
        Mb = M_v3.clone(); Mb.fill_diagonal_(db)
        ocfs, t1s, ws = [], [], []
        for m in ("mice1", "mice2"):
            P = torch.as_tensor(vc.sinkhorn_log(vc.zrow(s_t3[m]), beta=b, n_iter=80, device=DEVICE), device=DEVICE)
            sel = (P @ Mb.T).argmax(1).cpu().numpy()
            t1 = float((sel == idx_all).mean())
            ocf = score_images_ocf(bf[sel], idx_all)
            ocfs.append(ocf); t1s.append(t1); ws.append((ocf - 100*t1) / max(1 - t1, 1e-6))
        print(f"  {nm:22s} | m1={ocfs[0]:5.2f}({t1s[0]:.2%},w={ws[0]:4.1f}) m2={ocfs[1]:5.2f}({t1s[1]:.2%},w={ws[1]:4.1f}) | MEAN={np.mean(ocfs):5.2f} (vs 20.44: {np.mean(ocfs)-20.44:+.2f})", flush=True)

    # 2. Task 2 faster 0.01s M_v3(b=7.5, d=1.5) check vs M_v3(6.5,1.5)=40.43 & exactExpSel=40.52!
    print("\n================ TASK 2 s4 [22-VIEW] M_v3(b=7.5, d=1.5) FULL 2,748 (baseline=29.98) ================", flush=True)
    s_t2 = {m: np.load(CACHE / f"sim_t2_er22_clean_{m}.npy") for m in ("mice1", "mice2")}
    Mb = M_v3.clone(); Mb.fill_diagonal_(1.5)
    ocfs, t1s, ws = [], [], []
    for m in ("mice1", "mice2"):
        P = torch.as_tensor(vc.sinkhorn_log(vc.zrow(s_t2[m]), beta=7.5, n_iter=80, device=DEVICE), device=DEVICE)
        sel = (P @ Mb.T).argmax(1).cpu().numpy()
        t1 = float((sel == idx_all).mean())
        ocf = score_images_ocf(bf[sel], idx_all)
        ocfs.append(ocf); t1s.append(t1); ws.append((ocf - 100*t1) / max(1 - t1, 1e-6))
    print(f"  T2 M_v3(7.5, 1.5)      | m1={ocfs[0]:5.2f}({t1s[0]:.2%},w={ws[0]:4.1f}) m2={ocfs[1]:5.2f}({t1s[1]:.2%},w={ws[1]:4.1f}) | MEAN={np.mean(ocfs):5.2f} (vs 29.98: {np.mean(ocfs)-29.98:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
