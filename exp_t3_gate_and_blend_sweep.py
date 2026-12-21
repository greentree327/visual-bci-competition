"""FAST (~5 min) GATE-MARGIN + GAMMA + CRISP-GRAY BLEND SWEEP on n=400:
  - mice1: v52_final top1_blend K=64 (verified FULL 2,748 = 25.35 at mg=0.008, g=1.6!)
  - mice2: v52_final norm_wmean K=64 (verified FULL 2,748 = 21.09 at mg=0.005, g=1.6!)
Computes (sel, g_out, eg, ec) ONCE per mouse (~2.5 min each), then sweeps:
  1. gate_margin in [0.003, 0.005, 0.008, 0.012, 0.016, 0.022, 0.030]
  2. gamma in [1.3, 1.6, 1.9, 2.2]
  3. crisp-gray blend lambda in [0.5, 0.7, 0.85, 1.0] (for replaced rows!)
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
    tcache = mg.precompute_target_bank(bf, border=8, device=DEVICE, store_device="cpu", store_dtype=torch.float16, batch=256)
    idx_400 = np.linspace(0, N_IMAGES - 1, 400, dtype=int)

    for m, init_mode, ref_mg in [("mice1", "top1_blend", 0.008), ("mice2", "norm_wmean", 0.005)]:
        sim = np.load(CACHE / f"sim_t3_v52_final_{m}.npy")
        t1 = time.time()
        sel, g_out, eg, ec = run_one_mouse(sim, bf, glyph_t, M_v3, tcache, idx_400, 2.5, 64, 0.35, init_mode, 36, bs=8)
        crisp = bf[sel]
        sc_crisp = score_images_ocf(crisp, idx_400)
        print(f"\n=== {m.upper()} ({init_mode} K=64, {time.time()-t1:.0f}s) | crisp={sc_crisp:.2f} ===", flush=True)

        # 1. Margin curve at g=1.6
        print("  [1] gate_margin @ g=1.6, lam=1.0:", flush=True)
        best_mg = (0.0, ref_mg)
        for marg in (0.003, 0.005, 0.008, 0.012, 0.016, 0.022, 0.030):
            pred = crisp.copy()
            use = eg > ec + marg
            pred[use] = np.clip(g_out[use] ** 1.6, 0.0, 1.0)
            sc = score_images_ocf(pred, idx_400)
            print(f"    mg={marg:.3f} (used={use.mean():4.0%}) -> {sc:5.2f} ({sc-sc_crisp:+.2f})", flush=True)
            if sc > best_mg[0]: best_mg = (sc, marg)

        # 2. Gamma curve at best_mg
        bm = best_mg[1]
        print(f"  [2] gamma @ mg={bm:.3f}, lam=1.0:", flush=True)
        best_g = (0.0, 1.6)
        for gam in (1.3, 1.6, 1.9, 2.2):
            pred = crisp.copy()
            use = eg > ec + bm
            pred[use] = np.clip(g_out[use] ** gam, 0.0, 1.0)
            sc = score_images_ocf(pred, idx_400)
            print(f"    g={gam:.1f} -> {sc:5.2f} ({sc-sc_crisp:+.2f})", flush=True)
            if sc > best_g[0]: best_g = (sc, gam)

        # 3. Crisp-gray blend lambda @ best_mg, best_g
        bg = best_g[1]
        print(f"  [3] crisp-gray blend @ mg={bm:.3f}, g={bg:.1f}:", flush=True)
        for lam in (0.5, 0.7, 0.85, 1.0):
            pred = crisp.copy()
            use = eg > ec + bm
            gf = np.clip(g_out[use] ** bg, 0.0, 1.0)
            pred[use] = np.clip((1.0 - lam) * crisp[use] + lam * gf, 0.0, 1.0)
            sc = score_images_ocf(pred, idx_400)
            print(f"    lam={lam:.2f} -> {sc:5.2f} ({sc-sc_crisp:+.2f})", flush=True)

        # 4. Also check soft margin-scaled blend: w = clip((eg - ec) / scale, 0, 1)
        print(f"  [4] soft linear gate (eg-ec)/scale @ g={bg:.1f}:", flush=True)
        for scale in (0.015, 0.030, 0.050):
            pred = crisp.copy()
            w = np.clip((eg - ec) / scale, 0.0, 1.0)[:, None, None]
            gf = np.clip(g_out ** bg, 0.0, 1.0)
            pred = np.clip((1.0 - w) * crisp + w * gf, 0.0, 1.0)
            sc = score_images_ocf(pred, idx_400)
            print(f"    scale={scale:.3f} (mean_w={w.mean():.2f}) -> {sc:5.2f} ({sc-sc_crisp:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
