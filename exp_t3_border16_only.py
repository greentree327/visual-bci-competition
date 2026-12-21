"""FAST (~6 min) CHECK: gray_border=16 (full sigma=4 Gaussian radius!) vs gray_border=8 (24.23 n=400)."""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
from exp_t3_border_and_s2_polish import run_cfg
import merge_v5_gray_submission as mg

CACHE = Path("exp_cache")


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    glyph_t = torch.as_tensor(bf, dtype=torch.float32, device=DEVICE)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)
    sims = {m: np.load(CACHE / f"sim_t3_v52_final_{m}.npy") for m in ("mice1", "mice2")}
    idx_400 = np.linspace(0, N_IMAGES - 1, 400, dtype=int)
    tc16 = mg.precompute_target_bank(bf, border=16, device=DEVICE, store_device="cpu", store_dtype=torch.float16, batch=128)
    ocfs, pcts = [], []
    for m, im, mg_val in [("mice1", "top1_blend", 0.008), ("mice2", "norm_wmean", 0.005)]:
        sel, g_out, eg, ec = run_cfg(sims[m], bf, glyph_t, M_v3, tc16, idx_400, im, 16, 8, bs=4)
        pred = bf[sel].copy()
        use = eg > ec + mg_val
        pred[use] = np.clip(g_out[use] ** 1.6, 0.0, 1.0)
        ocfs.append(score_images_ocf(pred, idx_400))
        pcts.append(float(use.mean()))
    mn = float(np.mean(ocfs))
    print(f"b16_sh8 ({pcts[0]:.0%}/{pcts[1]:.0%}) | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN={mn:5.2f} (vs b8 24.23: {mn-24.23:+.2f}) [{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
