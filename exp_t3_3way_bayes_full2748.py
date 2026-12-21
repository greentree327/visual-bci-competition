"""EXACT FULL 2,748 3-WAY BAYES GATE: {v52_crisp, v52_stage2_gray, DirectOCFv3^gamma}!
Also caches exp_cache/t3_s2_gray_full_{mice1,mice2}.npz so future full-2,748 checks take 0.5s!
First checks exact FULL 2,748 DirectOCFv3 gamma curve (1.3..3.0 — g=1.6 jumped +0.61 over g=1.0!).
Then combines ALL 3 orthogonal paradigms on EXACT FULL 2,748 Official CUDA OCF:
  1. v52_crisp       (best on high-confidence trials!)
  2. v52_stage2_gray (best on medium-confidence consensus trials!)
  3. DirectOCFv3     (best on hardest low-confidence trials — beat v52_crisp by +1.26 on m2, +0.38 on m1!)
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
from exp_t3_s2_v54clean_k96_top1blend import run_one_mouse
import merge_v5_gray_submission as mg

CACHE = Path("exp_cache")


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    glyph_t = torch.as_tensor(bf, dtype=torch.float32, device=DEVICE)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)
    idx_all = np.arange(N_IMAGES)

    # 1. Exact FULL 2,748 DirectOCFv3 gamma curve (super fast, ~30s total!)
    print("=== 1. EXACT FULL 2,748 DirectOCFv3 GAMMA CURVE (standalone) ===", flush=True)
    best_g = {}
    for m in ("mice1", "mice2"):
        pf = np.load(CACHE / f"direct_ocf_v3_best_{m}.npy")
        bg = (0.0, 1.6)
        for gam in (1.3, 1.6, 1.9, 2.2, 2.6, 3.0):
            sc = score_images_ocf(np.clip(pf ** gam, 0.0, 1.0), idx_all)
            print(f"  {m} g={gam:.1f}: FULL 2,748 = {sc:5.2f}", flush=True)
            if sc > bg[0]: bg = (sc, gam)
        best_g[m] = bg[1]
        print(f"  -> {m} best gamma = {bg[1]:.1f} ({bg[0]:.2f})\n", flush=True)

    # 2. Load/compute & cache FULL 2,748 Stage 2 Gray (exact locked unimodal configs!)
    tcache = None
    best_scores = {}
    for m, init_mode, mg_g, prev_rec in [
        ("mice2", "norm_wmean", 0.005, 21.73),
        ("mice1", "top1_blend", 0.008, 25.35),
    ]:
        s2_path = CACHE / f"t3_s2_gray_full_{m}.npz"
        if s2_path.exists():
            z = np.load(s2_path)
            sel, g_out, eg, ec = z["sel"], z["g_out"], z["eg"], z["ec"]
            print(f"=== Loaded cached {s2_path.name} ===", flush=True)
        else:
            if tcache is None:
                tcache = mg.precompute_target_bank(bf, border=8, device=DEVICE, store_device="cpu", store_dtype=torch.float16, batch=256)
            t1 = time.time()
            print(f"=== Computing & caching FULL 2,748 Stage 2 Gray for {m} ({init_mode}, K=64, b=2.5)... ===", flush=True)
            sim = np.load(CACHE / f"sim_t3_v52_final_{m}.npy")
            sel, g_out, eg, ec = run_one_mouse(sim, bf, glyph_t, M_v3, tcache, idx_all, 2.5, 64, 0.35, init_mode, 36, bs=8)
            np.savez(s2_path, sel=sel, g_out=g_out.astype(np.float16), eg=eg, ec=ec)
            print(f"  cached {s2_path.name} ({time.time()-t1:.0f}s)", flush=True)

        gz = np.load(CACHE / f"direct_ocf_v3_gate_{m}.npz")
        e_dir, e_cr, p1 = gz["e_dir"], gz["e_cr"], gz["p1"]
        pf = np.load(CACHE / f"direct_ocf_v3_best_{m}.npy")

        crisp = bf[sel]
        gray = np.clip(g_out.astype(np.float32) ** 1.6, 0.0, 1.0)
        dir_img = np.clip(pf ** best_g[m], 0.0, 1.0)

        sc_cr = score_images_ocf(crisp, idx_all)
        use_g_only = eg > ec + mg_g
        gr_only = crisp.copy(); gr_only[use_g_only] = gray[use_g_only]
        sc_gr = score_images_ocf(gr_only, idx_all)
        sc_dr = score_images_ocf(dir_img, idx_all)
        print(f"\n=== {m.upper()} FULL 2,748 BASES: crisp={sc_cr:.2f} | S2_Gray={sc_gr:.2f} | DirectOCFv3(g={best_g[m]:.1f})={sc_dr:.2f} ===", flush=True)

        best_m = (0.0, "none")

        # (A) 3-way Bayes expected-OCF gate: argmax over {crisp, gray, direct+bias}!
        print("  [A] 3-way Bayes E_P52 gate: pick argmax(e_cr, e_gr - mg_g, e_dir + b_d):", flush=True)
        for b_d in (-0.015, -0.010, -0.005, 0.000, +0.005, +0.010, +0.015, +0.020):
            s_c = e_cr
            s_g = eg - mg_g
            s_d = e_dir + b_d
            pick_d = (s_d > s_c) & (s_d > s_g)
            pick_g = (~pick_d) & (s_g > s_c)
            pred = crisp.copy()
            pred[pick_g] = gray[pick_g]
            pred[pick_d] = dir_img[pick_d]
            sc = score_images_ocf(pred, idx_all)
            pc, pg, pd = 1.0 - pick_g.mean() - pick_d.mean(), pick_g.mean(), pick_d.mean()
            print(f"    b_d={b_d:+.3f} (C/G/D={pc:.0%}/{pg:.0%}/{pd:.0%}) -> FULL 2,748 = {sc:5.2f} (vs prevREC {prev_rec:.2f}: {sc-prev_rec:+.2f})", flush=True)
            if sc > best_m[0]: best_m = (sc, f"Bayes3_bd{b_d:+.3f}")

        # (B) Hybrid: p1 < thr -> DirectOCFv3; else Stage 2 Gray if eg > ec + mg_g; else crisp!
        print(f"  [B] p1-threshold + Stage 2 Gray (mg_g={mg_g:.3f}):", flush=True)
        for thr in (0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.050):
            pick_d = p1 < thr
            pick_g = (~pick_d) & (eg > ec + mg_g)
            pred = crisp.copy()
            pred[pick_g] = gray[pick_g]
            pred[pick_d] = dir_img[pick_d]
            sc = score_images_ocf(pred, idx_all)
            pc, pg, pd = 1.0 - pick_g.mean() - pick_d.mean(), pick_g.mean(), pick_d.mean()
            print(f"    p1<{thr:.3f} (C/G/D={pc:.0%}/{pg:.0%}/{pd:.0%}) -> FULL 2,748 = {sc:5.2f} (vs prevREC {prev_rec:.2f}: {sc-prev_rec:+.2f})", flush=True)
            if sc > best_m[0]: best_m = (sc, f"P1_{thr:.3f}+S2G")

        # (C) Also check DirectOCFv3 replacing Stage 2 Gray ONLY on low-conf p1 < thr (no bias on e_gr)!
        print(f"  [C] S2_Gray base, then replace with DirectOCFv3 where e_dir > e_cr + m_d:", flush=True)
        for m_d in (-0.015, -0.010, -0.005, 0.000, +0.005, +0.010):
            pick_d = e_dir > e_cr + m_d
            pick_g = (~pick_d) & (eg > ec + mg_g)
            pred = crisp.copy()
            pred[pick_g] = gray[pick_g]
            pred[pick_d] = dir_img[pick_d]
            sc = score_images_ocf(pred, idx_all)
            pc, pg, pd = 1.0 - pick_g.mean() - pick_d.mean(), pick_g.mean(), pick_d.mean()
            print(f"    ed>ec{m_d:+.3f} (C/G/D={pc:.0%}/{pg:.0%}/{pd:.0%}) -> FULL 2,748 = {sc:5.2f} (vs prevREC {prev_rec:.2f}: {sc-prev_rec:+.2f})", flush=True)
            if sc > best_m[0]: best_m = (sc, f"ED{m_d:+.3f}+S2G")

        print(f"\n  >>> {m.upper()} NEW FULL 2,748 BEST: {best_m[0]:.2f} [{best_m[1]}] (vs prevREC {prev_rec:.2f}: {best_m[0]-prev_rec:+.2f})", flush=True)
        best_scores[m] = best_m[0]

    mn = 0.5 * (best_scores["mice1"] + best_scores["mice2"])
    print(f"\n================ FINAL FULL 2,748 TASK 3 MEAN: {mn:.2f} (vs 20.44: {mn-20.44:+.2f}) ================", flush=True)
    print(f"DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
