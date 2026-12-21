"""TASK 3 STAGE 2 GRAY REFINEMENT AT (b=2.5, K=48, st=36, g=1.6) — prev FULL 2,748 = 23.10 (+2.66)!
Tests three surgical untried knobs using merge_v5_gray_submission's exact target_cache:
  1. gray_init: 'norm_wmean' (current) vs 'top1_blend' (0.5*c* + 0.5*norm_wmean)
  2. gray_lr: 0.20, 0.35 (current), 0.50
  3. gamma in [1.3, 1.6, 2.0, 2.5] AND halo-free threshold check
Screens on n=400, verifies winner on EXACT FULL 2,748 Official CUDA OCF vs 23.10!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import merge_v5_gray_submission as mg

CACHE = Path("exp_cache")


def run_cfg(sims, bf, glyph_t, M_v3, tcache, idx, beta_g=2.5, K=48, lr=0.35, init_mode="norm_wmean", steps=36, margin=0.005, bs=8):
    res = {}
    for m in ("mice1", "mice2"):
        cfg = dict(mg.DEFAULT_BLOCK_CFGS["task3"])
        cfg.update(beta=beta_g, top_k=K, gray_lr=lr, gray_init=init_mode, gray_steps=steps, gate_margin=margin)
        P_sel = mg.sinkhorn_posteriors(mg.zrow(sims[m]), temperature=1.0 / 3.0, n_iter=80, device=DEVICE)
        sel = (P_sel @ M_v3.T).argmax(1).cpu().numpy()[idx]
        P_g = mg.sinkhorn_posteriors(mg.zrow(sims[m]), temperature=1.0 / beta_g, n_iter=80, device=DEVICE)[idx]
        sel_t = torch.as_tensor(sel, dtype=torch.long, device=DEVICE)
        p1 = P_g.max(dim=1).values
        opt_rows = torch.nonzero(p1 < float(cfg["conf_thresh"])).flatten()
        g_out = bf[sel].copy()
        eg_out = np.full(len(idx), -1.0, dtype=np.float32)
        ec_out = np.full(len(idx), 0.0, dtype=np.float32)
        for s in range(0, len(opt_rows), bs):
            rows = opt_rows[s:s + bs]
            w, ci = torch.topk(P_g[rows], K, dim=1)
            w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
            g_u8, eg, ec = mg.optimize_gray_images(ci, w, glyph_t, sel_t[rows], cfg, target_cache=tcache)
            rn = rows.cpu().numpy()
            g_out[rn] = g_u8.cpu().numpy().astype(np.float32) / 255.0
            eg_out[rn] = eg.cpu().numpy()
            ec_out[rn] = ec.cpu().numpy()
        res[m] = (sel, g_out, eg_out, ec_out)
    return res


def score_res(res, bf, idx, gamma=1.6, margin=0.005):
    ocfs, pcts = [], []
    for m in ("mice1", "mice2"):
        sel, g_out, eg, ec = res[m]
        pred = bf[sel].copy()
        use = eg > ec + margin
        pred[use] = np.clip(g_out[use] ** gamma, 0.0, 1.0)
        ocfs.append(score_images_ocf(pred, idx))
        pcts.append(float(use.mean()))
    return ocfs, pcts


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    glyph_t = torch.as_tensor(bf, dtype=torch.float32, device=DEVICE)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)
    tcache = mg.precompute_target_bank(bf, border=8, device=DEVICE, store_device="cpu", store_dtype=torch.float16, batch=256)
    sims = {m: np.load(CACHE / f"sim_t3_v52_final_{m}.npy") for m in ("mice1", "mice2")}

    idx_400 = np.linspace(0, N_IMAGES - 1, 400, dtype=int)
    print("================ TASK 3 STAGE 2 REFINEMENT AT (b=2.5, K=48) (n=400) ================", flush=True)
    best = (0.0,)
    for init_mode, lr, K in [
        ("norm_wmean", 0.35, 48),
        ("norm_wmean", 0.20, 48),
        ("norm_wmean", 0.50, 48),
        ("top1_blend", 0.35, 48),
        ("top1_blend", 0.20, 48),
        ("norm_wmean", 0.35, 64),
    ]:
        res = run_cfg(sims, bf, glyph_t, M_v3, tcache, idx_400, 2.5, K, lr, init_mode, 36, 0.005, bs=8)
        for gam in (1.3, 1.6, 2.0):
            ocfs, pcts = score_res(res, bf, idx_400, gamma=gam, margin=0.005)
            mn = float(np.mean(ocfs))
            print(f"  {init_mode:10s} lr={lr:.2f} K={K} g={gam:.1f} ({pcts[0]:.0%}/{pcts[1]:.0%}) | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN={mn:5.2f}", flush=True)
            if mn > best[0]:
                best = (mn, init_mode, lr, K, gam)

    print(f"\n>>> WINNER (n=400): {best[1:]} -> {best[0]:.2f} — Checking EXACT FULL 2,748 vs prev 23.10!", flush=True)
    _, im, lr, K, gam = best
    if (im, lr, K, gam) != ("norm_wmean", 0.35, 48, 1.6):
        idx_all = np.arange(N_IMAGES)
        res_f = run_cfg(sims, bf, glyph_t, M_v3, tcache, idx_all, 2.5, K, lr, im, 36, 0.005, bs=8)
        ocfs, pcts = score_res(res_f, bf, idx_all, gamma=gam, margin=0.005)
        print(f"  FULL 2,748 {im} lr={lr:.2f} K={K} g={gam:.1f} ({pcts[0]:.0%}/{pcts[1]:.0%}) | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN={np.mean(ocfs):5.2f} (vs 20.44: {np.mean(ocfs)-20.44:+.2f})", flush=True)
    else:
        print("  Existing (norm_wmean, lr=0.35, K=48, g=1.6) = 23.10 full 2,748 remains #1!", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
