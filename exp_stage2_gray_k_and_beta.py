"""STAGE 2 GRAY HYPERPARAMETER SWEEP (top_k, beta_gray, gray_steps) at optimal gamma=1.6, margin=0.005!
Tests on Task 3 s1r3 [v5.4] with merge_v5_gray_submission's exact unmodified functions,
then verifies the #1 winner vs Crisp M_v3 (22.68) AND Colab default g=1.0 on FULL 2,748!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import merge_v5_gray_submission as mg

CACHE = Path("exp_cache")


def eval_stage2(sims, bf, glyph_t, M_mat, cfg, tcache, idx, gamma=1.6, bs=12):
    ocfs_c, ocfs_g, pcts = [], [], []
    for m in ("mice1", "mice2"):
        P_full = mg.sinkhorn_posteriors(mg.zrow(sims[m]), temperature=1.0 / float(cfg["beta"]),
                                        n_iter=int(cfg["sinkhorn_iters"]), device=DEVICE)
        # Keep selection strictly from baseline v5.4 beta=3.0 M_v3(3.0, 1.0)!
        P_sel = mg.sinkhorn_posteriors(mg.zrow(sims[m]), temperature=1.0 / 3.0, n_iter=80, device=DEVICE)
        sel = (P_sel @ M_mat.T).argmax(1).cpu().numpy()[idx]
        P = P_full[idx]
        sel_t = torch.as_tensor(sel, dtype=torch.long, device=DEVICE)
        p1 = P.max(dim=1).values
        opt_rows = torch.nonzero(p1 < float(cfg["conf_thresh"])).flatten()
        pred_c = bf[sel].copy()
        pred_g = pred_c.copy()
        n_used = 0
        for s in range(0, len(opt_rows), bs):
            rows = opt_rows[s:s + bs]
            w, ci = torch.topk(P[rows], int(cfg["top_k"]), dim=1)
            w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
            g_u8, eg, ec = mg.optimize_gray_images(ci, w, glyph_t, sel_t[rows], cfg, target_cache=tcache)
            use = (eg > ec + float(cfg["gate_margin"])).cpu().numpy()
            if use.any():
                rn = rows.cpu().numpy()[use]
                gf = (g_u8.cpu().numpy()[use].astype(np.float32) / 255.0)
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
    tcache = mg.precompute_target_bank(bf, border=8, device=DEVICE, store_device="cpu", store_dtype=torch.float16, batch=256)
    sims = {m: np.load(CACHE / f"sim_t3_v52_final_{m}.npy") for m in ("mice1", "mice2")}

    idx_400 = np.linspace(0, N_IMAGES - 1, 400, dtype=int)
    print("================ TASK 3 s1r3 [v5.4]: STAGE 2 (beta_gray, top_k, steps) @ gamma=1.6 (n=400) ================", flush=True)
    best = (0.0,)
    for beta, K, steps, gam in [
        (3.0, 36, 36, 1.6),
        (3.0, 48, 36, 1.6),
        (3.0, 64, 36, 1.6),
        (2.5, 36, 36, 1.6),
        (2.5, 48, 36, 1.6),
        (2.0, 48, 36, 1.6),
        (3.0, 36, 52, 1.6),
    ]:
        cfg = dict(mg.DEFAULT_BLOCK_CFGS["task3"])
        cfg["beta"] = beta; cfg["top_k"] = K; cfg["gray_steps"] = steps
        bs = 8 if K >= 48 else 16
        oc, og, pt = eval_stage2(sims, bf, glyph_t, M_v3, cfg, tcache, idx_400, gamma=gam, bs=bs)
        mn = float(np.mean(og)); d = mn - float(np.mean(oc))
        print(f"  b={beta:.1f} K={K:2d} st={steps} g={gam:.1f} (used {pt[0]:.0%}/{pt[1]:.0%}) | m1={og[0]:5.2f} m2={og[1]:5.2f} | MEAN={mn:5.2f} ({d:+.2f} vs crisp {np.mean(oc):.2f})", flush=True)
        if mn > best[0]:
            best = (mn, beta, K, steps, gam)

    # EXACT FULL 2,748 VERIFICATION on Colab default (g=1.0) vs BEST (g=1.6)!
    print(f"\n================ EXACT FULL 2,748 CHECK: TASK 3 [v5.4] STAGE 2 WINNER {best[1:]} ================", flush=True)
    idx_all = np.arange(N_IMAGES)
    for lbl, (beta, K, steps, gam) in [
        ("Colab default (3.0,36,g=1.0)", (3.0, 36, 36, 1.0)),
        ("Colab + g=1.6 (3.0,36,g=1.6)", (3.0, 36, 36, 1.6)),
    ] + ([(f"BEST ({best[1]:.1f},{best[2]},g={best[4]:.1f})", best[1:])] if best[1:4] != (3.0, 36, 36) else []):
        cfg = dict(mg.DEFAULT_BLOCK_CFGS["task3"])
        cfg["beta"] = beta; cfg["top_k"] = K; cfg["gray_steps"] = steps
        bs = 8 if K >= 48 else 16
        oc, og, pt = eval_stage2(sims, bf, glyph_t, M_v3, cfg, tcache, idx_all, gamma=gam, bs=bs)
        print(f"  {lbl:30s} (used {pt[0]:.0%}/{pt[1]:.0%}) | m1={og[0]:5.2f} m2={og[1]:5.2f} | MEAN={np.mean(og):5.2f} (vs crisp {np.mean(oc):.2f}: {np.mean(og)-np.mean(oc):+.2f}, vs 20.44: {np.mean(og)-20.44:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
