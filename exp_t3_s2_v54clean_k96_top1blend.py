"""HIGH-ROI TASK 3 STAGE 2 GRAY SWEEP:
  1. v54_clean (beats v52_final on Sinkhorn NLL on BOTH mice & +0.18% m2 T1!) vs v52_final
  2. K=64 vs K=96 vs K=128 (K=64 jumped +0.26 over K=48 at the top edge of task-1346!)
  3. norm_wmean vs top1_blend (top1_blend hit m1=26.66 at K=48 in task-1346!)
  4. Also checks fine margin in [0.000, 0.005, 0.010] and gamma in [1.5, 1.6, 1.8]
Screens on n=400, verifies winner on EXACT FULL 2,748 Official CUDA OCF vs 23.16!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import merge_v5_gray_submission as mg

CACHE = Path("exp_cache")


def run_one_mouse(sim, bf, glyph_t, M_v3, tcache, idx, beta_g=2.5, K=64, lr=0.35, init_mode="norm_wmean", steps=36, bs=8):
    cfg = dict(mg.DEFAULT_BLOCK_CFGS["task3"])
    cfg.update(beta=beta_g, top_k=K, gray_lr=lr, gray_init=init_mode, gray_steps=steps, gate_margin=0.005)
    P_sel = mg.sinkhorn_posteriors(mg.zrow(sim), temperature=1.0 / 3.0, n_iter=80, device=DEVICE)
    sel = (P_sel @ M_v3.T).argmax(1).cpu().numpy()[idx]
    P_g = mg.sinkhorn_posteriors(mg.zrow(sim), temperature=1.0 / beta_g, n_iter=80, device=DEVICE)[idx]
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
    return sel, g_out, eg_out, ec_out


def score_one(pack, bf, idx, gamma=1.6, margin=0.005):
    sel, g_out, eg, ec = pack
    pred = bf[sel].copy()
    use = eg > ec + margin
    pred[use] = np.clip(g_out[use] ** gamma, 0.0, 1.0)
    return score_images_ocf(pred, idx), float(use.mean())


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    glyph_t = torch.as_tensor(bf, dtype=torch.float32, device=DEVICE)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)
    tcache = mg.precompute_target_bank(bf, border=8, device=DEVICE, store_device="cpu", store_dtype=torch.float16, batch=256)

    sims_52 = {m: np.load(CACHE / f"sim_t3_v52_final_{m}.npy") for m in ("mice1", "mice2")}
    sims_54 = {m: np.load(CACHE / f"sim_t3_v54_clean_{m}.npy") for m in ("mice1", "mice2")}
    idx_400 = np.linspace(0, N_IMAGES - 1, 400, dtype=int)

    print("================ TASK 3 STAGE 2: v54_clean + K=64/96/128 + top1_blend (n=400) ================", flush=True)
    # Track best per-mouse AND best shared config!
    best_shared = (0.0,)
    best_m = {"mice1": (0.0,), "mice2": (0.0,)}

    # Exact grid (focus on highest ROI, fast!)
    jobs = [
        ("v54c", sims_54, "norm_wmean", 64, 8),
        ("v52", sims_52, "norm_wmean", 96, 4),
        ("v54c", sims_54, "norm_wmean", 96, 4),
        ("v52", sims_52, "top1_blend", 64, 8),
    ]
    for sname, sdict, init_mode, K, bs in jobs:
        t1 = time.time()
        packs = {m: run_one_mouse(sdict[m], bf, glyph_t, M_v3, tcache, idx_400, 2.5, K, 0.35, init_mode, 36, bs=bs) for m in ("mice1", "mice2")}
        dt = time.time() - t1
        for gam, marg in [(1.6, 0.005), (1.8, 0.005), (1.6, 0.000)]:
            s1, p1 = score_one(packs["mice1"], bf, idx_400, gam, marg)
            s2, p2 = score_one(packs["mice2"], bf, idx_400, gam, marg)
            mn = 0.5 * (s1 + s2)
            print(f"  {sname:4s} {init_mode:10s} K={K:3d} g={gam:.1f} mg={marg:.3f} ({p1:.0%}/{p2:.0%}) | m1={s1:5.2f} m2={s2:5.2f} | MEAN={mn:5.2f} [{dt:.0f}s]", flush=True)
            if mn > best_shared[0]:
                best_shared = (mn, sname, init_mode, K, gam, marg)
            if s1 > best_m["mice1"][0]:
                best_m["mice1"] = (s1, sname, init_mode, K, gam, marg)
            if s2 > best_m["mice2"][0]:
                best_m["mice2"] = (s2, sname, init_mode, K, gam, marg)

    print(f"\n>>> BEST SHARED (n=400): {best_shared[1:]} -> {best_shared[0]:.2f}", flush=True)
    print(f">>> BEST M1 (n=400):     {best_m['mice1'][1:]} -> {best_m['mice1'][0]:.2f}", flush=True)
    print(f">>> BEST M2 (n=400):     {best_m['mice2'][1:]} -> {best_m['mice2'][0]:.2f}", flush=True)

    # Full 2,748 verification on BEST SHARED if it beats (v52, norm_wmean, 64, 1.6, 0.005) = 24.11 on n=400!
    _, sname, im, K, gam, marg = best_shared
    if (sname, im, K, gam, marg) != ("v52", "norm_wmean", 64, 1.6, 0.005) and best_shared[0] > 24.12:
        print(f"\n=== EXACT FULL 2,748 VERIFICATION: {best_shared[1:]} vs 23.16 ===", flush=True)
        idx_all = np.arange(N_IMAGES)
        sdict = sims_54 if sname == "v54c" else sims_52
        bs = 8 if K <= 64 else (4 if K <= 96 else 3)
        p1 = run_one_mouse(sdict["mice1"], bf, glyph_t, M_v3, tcache, idx_all, 2.5, K, 0.35, im, 36, bs=bs)
        o1, u1 = score_one(p1, bf, idx_all, gam, marg)
        p2 = run_one_mouse(sdict["mice2"], bf, glyph_t, M_v3, tcache, idx_all, 2.5, K, 0.35, im, 36, bs=bs)
        o2, u2 = score_one(p2, bf, idx_all, gam, marg)
        mn = 0.5 * (o1 + o2)
        print(f"  FULL 2,748 {sname} {im} K={K} g={gam:.1f} mg={marg:.3f} ({u1:.0%}/{u2:.0%}) | m1={o1:5.2f} m2={o2:5.2f} | MEAN={mn:5.2f} (vs 20.44: {mn-20.44:+.2f}, vs 23.16: {mn-23.16:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
