"""INSTANT (~30s) EXACT FULL 2,748 CHECK using our cached t3_s2_gray_full_*.npz!
Tests:
  1. wce=0.14 vs wce=0.06 in exact 3-way gate (wce=0.14 beat wce=0.06 on m1 n=400: 21.90 vs 21.67!)
  2. Pixel-avg vs max-expected-OCF selection between wce06 & wce14 (zero blur!)
  3. 4-way gate: {crisp, S2_Gray, DirOCF_wce06, DirOCF_wce14}!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
from exp_t3_direct_ocf_v3_breakthrough import eval_expected_ocf
import merge_v5_gray_submission as mg

CACHE = Path("exp_cache")


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    idx_all = np.arange(N_IMAGES)
    tf_all, te_all = mg.precompute_target_bank(bf, border=8, device=DEVICE, store_device="cpu", store_dtype=torch.float16, batch=256)

    for m, gam, mg_g, prev_rec in [
        ("mice2", 1.9, 0.005, 21.93),
        ("mice1", 1.6, 0.008, 25.50),
    ]:
        z = np.load(CACHE / f"t3_s2_gray_full_{m}.npz")
        sel, g_out, eg, ec = z["sel"], z["g_out"], z["eg"], z["ec"]
        gz = np.load(CACHE / f"direct_ocf_v3_gate_{m}.npz")
        e_dir06, e_cr, p1 = gz["e_dir"], gz["e_cr"], gz["p1"]
        d06 = np.clip(np.load(CACHE / f"direct_ocf_v3_wce06_{m}.npy") ** gam, 0.0, 1.0)
        d14 = np.clip(np.load(CACHE / f"direct_ocf_v3_wce14_{m}.npy") ** gam, 0.0, 1.0)
        sim52 = np.load(CACHE / f"sim_t3_v52_final_{m}.npy")
        P_g = mg.sinkhorn_posteriors(mg.zrow(sim52), temperature=1.0 / 2.5, n_iter=80, device=DEVICE)

        crisp = bf[sel]
        gray = np.clip(g_out.astype(np.float32) ** 1.6, 0.0, 1.0)
        print(f"\n=== {m.upper()} FULL 2,748 (prevBEST={prev_rec:.2f}) ===", flush=True)
        print(f"  standalone: wce06={score_images_ocf(d06, idx_all):.2f} | wce14={score_images_ocf(d14, idx_all):.2f} | avg={score_images_ocf(0.5*(d06+d14), idx_all):.2f}", flush=True)
        e_dir14 = eval_expected_ocf(d14, P_g, tf_all, te_all, K=64, bs=12)
        pick14 = e_dir14 > e_dir06
        d_sel = d06.copy(); d_sel[pick14] = d14[pick14]
        e_dsel = np.maximum(e_dir06, e_dir14)
        print(f"  max-E_P52(wce06, wce14) pick14={pick14.mean():.0%} -> standalone = {score_images_ocf(d_sel, idx_all):.2f}", flush=True)

        # Test wce14 AND max-E(06,14) in the exact winning 3-way gate!
        for name, d_img, ed in [("wce06", d06, e_dir06), ("wce14", d14, e_dir14), ("maxE(06,14)", d_sel, e_dsel), ("avg(06,14)", 0.5*(d06+d14), e_dsel)]:
            if m == "mice2":
                pick_d = p1 < 0.035
                pick_g = (~pick_d) & (eg > ec + mg_g)
                pred = crisp.copy(); pred[pick_g] = gray[pick_g]; pred[pick_d] = d_img[pick_d]
                sc = score_images_ocf(pred, idx_all)
                print(f"  [P1<0.035+S2G] {name:12s} -> {sc:5.2f} (vs {prev_rec:.2f}: {sc-prev_rec:+.2f})", flush=True)
            else:
                for md in (0.000, 0.005, 0.010):
                    pick_d = ed > e_cr + md
                    pick_g = (~pick_d) & (eg > ec + mg_g)
                    pred = crisp.copy(); pred[pick_g] = gray[pick_g]; pred[pick_d] = d_img[pick_d]
                    sc = score_images_ocf(pred, idx_all)
                    print(f"  [ed>ec{md:+.3f}+S2G] {name:12s} (D={pick_d.mean():.0%}) -> {sc:5.2f} (vs {prev_rec:.2f}: {sc-prev_rec:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
