"""TASK 2 STAGE 2 GRAY SWEEP (beta_gray, top_k) @ gamma=1.6, margin=0.005!
Exact parallel of our Task 3 breakthrough (3.0,36,g=1.0: +0.14 -> 2.5,48,g=1.6: +0.42 full 2,748!).
On Task 2, Colab currently uses beta=7.5, K=32, g=1.0 (which LOST -0.14 on mice2!).
Keeping `sel` strictly from v5.4 M_v3(7.5, 1.5) (40.74 full 2,748), sweep softer beta_gray
and larger K=32/48 @ gamma=1.6, then verify the winner on EXACT FULL 2,748 Official CUDA OCF!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import merge_v5_gray_submission as mg

CACHE = Path("exp_cache")


def eval_t2_stage2(sims, bf, glyph_t, Mb15, beta_g, K, gamma, tcache, idx, bs=12):
    ocfs_c, ocfs_g, pcts = [], [], []
    for m, ck in [("mice1", "task2_mice1"), ("mice2", "task2_mice2")]:
        cfg = dict(mg.DEFAULT_BLOCK_CFGS[ck])
        cfg["beta"] = beta_g
        cfg["top_k"] = K
        P_sel = mg.sinkhorn_posteriors(mg.zrow(sims[m]), temperature=1.0 / 7.5, n_iter=80, device=DEVICE)
        sel = (P_sel @ Mb15.T).argmax(1).cpu().numpy()[idx]
        P_g = mg.sinkhorn_posteriors(mg.zrow(sims[m]), temperature=1.0 / beta_g, n_iter=80, device=DEVICE)[idx]
        sel_t = torch.as_tensor(sel, dtype=torch.long, device=DEVICE)
        p1 = P_g.max(dim=1).values
        opt_rows = torch.nonzero(p1 < float(cfg["conf_thresh"])).flatten()
        pred_c = bf[sel].copy()
        pred_g = pred_c.copy()
        n_used = 0
        for s in range(0, len(opt_rows), bs):
            rows = opt_rows[s:s + bs]
            w, ci = torch.topk(P_g[rows], K, dim=1)
            w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
            g_u8, eg, ec = mg.optimize_gray_images(ci, w, glyph_t, sel_t[rows], cfg, target_cache=tcache)
            use = (eg > ec + float(cfg["gate_margin"])).cpu().numpy()
            if use.any():
                rn = rows.cpu().numpy()[use]
                gf = g_u8.cpu().numpy()[use].astype(np.float32) / 255.0
                pred_g[rn] = np.clip(gf ** gamma, 0.0, 1.0)
                n_used += int(use.sum())
        ocfs_c.append(score_images_ocf(pred_c, idx))
        ocfs_g.append(score_images_ocf(pred_g, idx))
        pcts.append(n_used / len(idx))
    return ocfs_c, ocfs_g, pcts


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    glyph_t = torch.as_tensor(bf, dtype=torch.float32, device=DEVICE)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)
    Mb15 = M_v3.clone(); Mb15.fill_diagonal_(1.5)
    tcache = mg.precompute_target_bank(bf, border=8, device=DEVICE, store_device="cpu", store_dtype=torch.float16, batch=256)
    sims = {m: np.load(CACHE / f"sim_t2_v54_{m}.npy") for m in ("mice1", "mice2")}

    idx_400 = np.linspace(0, N_IMAGES - 1, 400, dtype=int)
    print("================ TASK 2 s4 [v5.4]: STAGE 2 (beta_gray, top_k) @ gamma=1.6 (n=400) ================", flush=True)
    best = (0.0,)
    for beta_g, K in [(7.5, 32), (6.0, 36), (5.0, 36), (5.0, 48), (4.0, 48), (3.5, 48)]:
        bs = 8 if K >= 48 else 16
        oc, og, pt = eval_t2_stage2(sims, bf, glyph_t, Mb15, beta_g, K, 1.6, tcache, idx_400, bs=bs)
        mn = float(np.mean(og)); d = mn - float(np.mean(oc))
        print(f"  b={beta_g:.1f} K={K:2d} g=1.6 (used {pt[0]:.0%}/{pt[1]:.0%}) | m1={og[0]:5.2f}({og[0]-oc[0]:+.2f}) m2={og[1]:5.2f}({og[1]-oc[1]:+.2f}) | MEAN={mn:5.2f} ({d:+.2f})", flush=True)
        if mn > best[0]:
            best = (mn, beta_g, K)

    # EXACT FULL 2,748 VERIFICATION ON WINNER vs CRISP 40.74!
    idx_all = np.arange(N_IMAGES)
    _, bg, bK = best
    print(f"\n================ EXACT FULL 2,748: TASK 2 [v5.4] STAGE 2 WINNER (b={bg:.1f}, K={bK}, g=1.6) vs CRISP (40.74) ================", flush=True)
    oc, og, pt = eval_t2_stage2(sims, bf, glyph_t, Mb15, bg, bK, 1.6, tcache, idx_all, bs=(8 if bK >= 48 else 16))
    print(f"  BEST (b={bg:.1f},K={bK},g=1.6) (used {pt[0]:.0%}/{pt[1]:.0%}) | m1={og[0]:5.2f}({og[0]-oc[0]:+.2f}) m2={og[1]:5.2f}({og[1]-oc[1]:+.2f}) | MEAN={np.mean(og):5.2f} (vs crisp {np.mean(oc):.2f}: {np.mean(og)-np.mean(oc):+.2f}, vs 29.98: {np.mean(og)-29.98:+.2f})", flush=True)
    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
