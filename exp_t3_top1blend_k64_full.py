"""SURGICAL 5-MIN TEST: v52_final top1_blend K=64 (since top1_blend hit m1=26.66 at K=48!)
+ K=64 exact full-2748 check if m1 or mean beats norm_wmean K=64 (m1=26.57, m2=21.65, MEAN=24.11 n=400; 23.16 full 2,748)!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images
from exp_t3_s2_v54clean_k96_top1blend import run_one_mouse, score_one
import merge_v5_gray_submission as mg

CACHE = Path("exp_cache")


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    glyph_t = torch.as_tensor(bf, dtype=torch.float32, device=DEVICE)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)
    tcache = mg.precompute_target_bank(bf, border=8, device=DEVICE, store_device="cpu", store_dtype=torch.float16, batch=256)
    sims = {m: np.load(CACHE / f"sim_t3_v52_final_{m}.npy") for m in ("mice1", "mice2")}
    idx_400 = np.linspace(0, N_IMAGES - 1, 400, dtype=int)

    print("=== v52 top1_blend K=64 (n=400) vs norm_wmean K=64 (m1=26.57, m2=21.65, MEAN=24.11) ===", flush=True)
    packs = {m: run_one_mouse(sims[m], bf, glyph_t, M_v3, tcache, idx_400, 2.5, 64, 0.35, "top1_blend", 36, bs=8) for m in ("mice1", "mice2")}
    best_m1 = (0.0, 1.6, 0.005)
    best_mn = (0.0, 1.6, 0.005)
    for gam, marg in [(1.3, 0.005), (1.6, 0.005), (1.8, 0.005), (1.6, 0.003), (1.6, 0.008)]:
        s1, p1 = score_one(packs["mice1"], bf, idx_400, gam, marg)
        s2, p2 = score_one(packs["mice2"], bf, idx_400, gam, marg)
        mn = 0.5 * (s1 + s2)
        print(f"  top1_blend K=64 g={gam:.1f} mg={marg:.3f} ({p1:.0%}/{p2:.0%}) | m1={s1:5.2f} m2={s2:5.2f} | MEAN={mn:5.2f}", flush=True)
        if s1 > best_m1[0]: best_m1 = (s1, gam, marg)
        if mn > best_mn[0]: best_mn = (mn, gam, marg)

    # Full 2,748 verification on m1 top1_blend K=64 if it beats 26.57 on n=400!
    if best_m1[0] > 26.57:
        idx_all = np.arange(N_IMAGES)
        _, gam, marg = best_m1
        print(f"\n=== FULL 2,748 VERIFICATION: mice1 top1_blend K=64 (g={gam:.1f}, mg={marg:.3f}) vs norm_wmean 25.23 ===", flush=True)
        p1 = run_one_mouse(sims["mice1"], bf, glyph_t, M_v3, tcache, idx_all, 2.5, 64, 0.35, "top1_blend", 36, bs=8)
        o1, u1 = score_one(p1, bf, idx_all, gam, marg)
        print(f"  FULL 2,748 m1 top1_blend K=64 ({u1:.0%}) = {o1:5.2f} (vs norm_wmean 25.23: {o1-25.23:+.2f})", flush=True)
    # Also test exact full 2,748 mice1 top1_blend K=48 (which hit 26.66 on n=400!)
    else:
        print(f"\n  top1_blend K=64 best m1={best_m1[0]:.2f} <= 26.57; checking top1_blend K=48 (26.66 n=400!) on FULL 2,748 m1...", flush=True)
        idx_all = np.arange(N_IMAGES)
        p1 = run_one_mouse(sims["mice1"], bf, glyph_t, M_v3, tcache, idx_all, 2.5, 48, 0.35, "top1_blend", 36, bs=8)
        o1, u1 = score_one(p1, bf, idx_all, 1.6, 0.005)
        print(f"  FULL 2,748 m1 top1_blend K=48 g=1.6 mg=0.005 ({u1:.0%}) = {o1:5.2f} (vs norm_wmean K=64 25.23: {o1-25.23:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
