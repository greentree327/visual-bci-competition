"""FAST (~7 min) SURGICAL CHECK OF TWO UNTRIED STAGE 2 GRAY DETAILS (n=400):
  1. gray_border: 8 (current, truncates sigma=4 kernel!) vs 16 (full radius!)
  2. gray_shift_steps: 8 (current) vs 20 vs 36 (shift-invariant on every Adam step!)
Using our exact locked unimodal winners:
  - mice1: v52_final, top1_blend, beta=2.5, K=64, lr=0.35, steps=36, g=1.6, mg=0.008 (FULL=25.35)
  - mice2: v52_final, norm_wmean, beta=2.5, K=64, lr=0.35, steps=36, g=1.6, mg=0.005 (FULL=21.09)
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import merge_v5_gray_submission as mg

CACHE = Path("exp_cache")


def run_cfg(sim, bf, glyph_t, M_v3, tcache, idx, init_mode, border, shift_steps, bs):
    cfg = dict(mg.DEFAULT_BLOCK_CFGS["task3"])
    cfg.update(beta=2.5, top_k=64, gray_lr=0.35, gray_init=init_mode,
               gray_steps=36, gray_border=border, gray_shift_steps=shift_steps)
    P_sel = mg.sinkhorn_posteriors(mg.zrow(sim), temperature=1.0 / 3.0, n_iter=80, device=DEVICE)
    sel = (P_sel @ M_v3.T).argmax(1).cpu().numpy()[idx]
    P_g = mg.sinkhorn_posteriors(mg.zrow(sim), temperature=1.0 / 2.5, n_iter=80, device=DEVICE)[idx]
    sel_t = torch.as_tensor(sel, dtype=torch.long, device=DEVICE)
    p1 = P_g.max(dim=1).values
    opt_rows = torch.nonzero(p1 < float(cfg["conf_thresh"])).flatten()
    g_out = bf[sel].copy()
    eg_out = np.full(len(idx), -1.0, dtype=np.float32)
    ec_out = np.full(len(idx), 0.0, dtype=np.float32)
    for s in range(0, len(opt_rows), bs):
        rows = opt_rows[s:s + bs]
        w, ci = torch.topk(P_g[rows], 64, dim=1)
        w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
        g_u8, eg, ec = mg.optimize_gray_images(ci, w, glyph_t, sel_t[rows], cfg, target_cache=tcache)
        rn = rows.cpu().numpy()
        g_out[rn] = g_u8.cpu().numpy().astype(np.float32) / 255.0
        eg_out[rn] = eg.cpu().numpy()
        ec_out[rn] = ec.cpu().numpy()
    return sel, g_out, eg_out, ec_out


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    glyph_t = torch.as_tensor(bf, dtype=torch.float32, device=DEVICE)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)
    sims = {m: np.load(CACHE / f"sim_t3_v52_final_{m}.npy") for m in ("mice1", "mice2")}
    idx_400 = np.linspace(0, N_IMAGES - 1, 400, dtype=int)

    tc8 = mg.precompute_target_bank(bf, border=8, device=DEVICE, store_device="cpu", store_dtype=torch.float16, batch=256)
    tc16 = mg.precompute_target_bank(bf, border=16, device=DEVICE, store_device="cpu", store_dtype=torch.float16, batch=128)

    # Known baseline at (border=8, shift_steps=8): m1=26.80, m2=21.65, MEAN=24.23
    print("=== BASELINE (border=8, shift_steps=8) n=400: m1=26.80, m2=21.65, MEAN=24.23 ===", flush=True)
    for label, border, sh, tc, bs in [
        ("b8_sh20",  8, 20, tc8,  6),
        ("b8_sh36",  8, 36, tc8,  6),
        ("b16_sh8", 16,  8, tc16, 4),
    ]:
        t1 = time.time()
        ocfs, pcts = [], []
        for m, im, mg_val in [("mice1", "top1_blend", 0.008), ("mice2", "norm_wmean", 0.005)]:
            sel, g_out, eg, ec = run_cfg(sims[m], bf, glyph_t, M_v3, tc, idx_400, im, border, sh, bs)
            pred = bf[sel].copy()
            use = eg > ec + mg_val
            pred[use] = np.clip(g_out[use] ** 1.6, 0.0, 1.0)
            ocfs.append(score_images_ocf(pred, idx_400))
            pcts.append(float(use.mean()))
        mn = float(np.mean(ocfs))
        print(f"  {label:8s} ({pcts[0]:.0%}/{pcts[1]:.0%}) | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN={mn:5.2f} (vs 24.23: {mn-24.23:+.2f}) [{time.time()-t1:.0f}s]", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
