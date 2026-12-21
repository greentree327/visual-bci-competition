"""SURGICAL BAYES-OCF PROBE ON TASK 3 (s1r3) & OFFICIAL CUDA SCORER.

1. Measures true calibration (NLL-optimal beta, Top-K mass captured) of v5.4 Task 3 posteriors.
2. Tests the exact unconditional Bayes-optimal image (optimizing expected OCF against a random
   stratified sample of C=2,748 glyphs, zero neural info) on EXACT OFFICIAL CUDA OCF!
   -> Tells us how much OCF comes from the metric's optimal prior template vs neural signal.
3. Measures whether blending our Stage 2 Gray image with the exact Bayes-optimal template
   (or directly optimizing against a larger K / lower beta / calibrated amplitude & border=24)
   crushes 23.16!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import merge_v5_gray_submission as mg

CACHE = Path("exp_cache")


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    glyph_t = torch.as_tensor(bf, dtype=torch.float32, device=DEVICE)
    idx_all = np.arange(N_IMAGES)
    idx_200 = np.linspace(0, N_IMAGES - 1, 200, dtype=int)
    idx_400 = np.linspace(0, N_IMAGES - 1, 400, dtype=int)

    # ---- 1. True calibration of Task 3 & Task 2 posteriors ----
    print("=== 1. TRUE POSTERIOR CALIBRATION (NLL & TOP-K MASS) ===", flush=True)
    for name, fname in [("T3_m1", "sim_t3_v52_final_mice1.npy"),
                        ("T3_m2", "sim_t3_v52_final_mice2.npy"),
                        ("T2_m1", "sim_t2_v54_mice1.npy"),
                        ("T2_m2", "sim_t2_v54_mice2.npy")]:
        sim = np.load(CACHE / fname)
        zr = mg.zrow(sim)
        best_nll, best_b = 1e9, 0.0
        for b in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5):
            P = mg.sinkhorn_posteriors(zr, temperature=1.0 / b, n_iter=80, device=DEVICE)
            diag = P[torch.arange(N_IMAGES, device=DEVICE), torch.arange(N_IMAGES, device=DEVICE)]
            nll = float(-torch.log(diag.clamp_min(1e-12)).mean().item())
            if nll < best_nll:
                best_nll, best_b = nll, b
        P = mg.sinkhorn_posteriors(zr, temperature=1.0 / best_b, n_iter=80, device=DEVICE)
        masses = {}
        for K in (36, 48, 64, 128, 256, 512):
            vals = torch.topk(P, K, dim=1).values.sum(1).mean().item()
            masses[K] = vals
        # Also check mass at beta=2.5 for T3
        P25 = mg.sinkhorn_posteriors(zr, temperature=1.0 / 2.5, n_iter=80, device=DEVICE)
        m25 = {K: torch.topk(P25, K, dim=1).values.sum(1).mean().item() for K in (36, 64, 128, 256)}
        t1 = float((torch.from_numpy(zr).argmax(1) == torch.arange(N_IMAGES)).float().mean().item())
        print(f"  {name}: T1={t1:.2%} | NLL-opt beta={best_b:.1f} (NLL={best_nll:.3f}, unif=7.919)", flush=True)
        print(f"    mass@b={best_b:.1f}: " + ", ".join(f"K{k}={v:.1%}" for k, v in masses.items()), flush=True)
        print(f"    mass@b=2.5: " + ", ".join(f"K{k}={v:.1%}" for k, v in m25.items()), flush=True)

    # ---- 2. Unconditional Bayes-optimal template (exact official OCF check!) ----
    print("\n=== 2. UNCONDITIONAL BAYES-OPTIMAL PRIOR TEMPLATE (ZERO NEURAL) ===", flush=True)
    # 2a. Plain mean glyph & contrast-stretched mean glyph
    mean_g = bf.mean(axis=0)
    mean_g_norm = mean_g / max(mean_g.max(), 1e-6)
    for label, img in [
        ("zero_blank", np.zeros((64, 64), np.float32)),
        ("mean_raw", mean_g),
        ("mean_norm", mean_g_norm),
        ("mean_norm^1.6", mean_g_norm ** 1.6),
        ("mean_norm^2.5", mean_g_norm ** 2.5),
        ("mean_norm*0.5", mean_g_norm * 0.5),
        ("mean_norm*0.7", mean_g_norm * 0.7),
        ("single_medoid_approx", bf[np.argmin(((bf - mean_g) ** 2).sum((1, 2)))]),
    ]:
        batch = np.broadcast_to(img[None], (len(idx_200), 64, 64)).copy()
        sc = score_images_ocf(batch, idx_200)
        print(f"  {label:22s}: OCF(n=200) = {sc:5.2f}", flush=True)

    # 2b. Directly optimize unconditional expected_contour_scores over random mini-batches of all 2,748 glyphs!
    print("\n  Optimizing universal template x* over all 2,748 glyphs (SGD mini-batch K=64)...", flush=True)
    tcache = mg.precompute_target_bank(bf, border=8, device=DEVICE, store_device="cpu", store_dtype=torch.float16, batch=256)
    tf_all, te_all = tcache
    rng = np.random.default_rng(42)

    for init_name, lr, steps, gam in [
        ("mean_norm", 0.20, 80, 1.0),
        ("random_sym", 0.25, 80, 1.0),
        ("mean_norm", 0.20, 120, 1.0),
    ]:
        if init_name == "mean_norm":
            init = torch.as_tensor(mean_g_norm, dtype=torch.float32, device=DEVICE).clamp(0.03, 0.97)
        else:
            x0 = 0.5 * mean_g_norm + 0.5 * rng.uniform(0.1, 0.9, size=(64, 64)).astype(np.float32)
            init = torch.as_tensor(x0, dtype=torch.float32, device=DEVICE).clamp(0.03, 0.97)
        logits = torch.logit(init).detach().requires_grad_(True)
        opt = torch.optim.Adam([logits], lr=lr)
        for st in range(steps):
            cidx = torch.as_tensor(rng.choice(N_IMAGES, size=64, replace=False), dtype=torch.long)
            tf = tf_all[cidx].to(device=DEVICE, dtype=torch.float32, non_blocking=True)[None]
            te = te_all[cidx].to(device=DEVICE, dtype=torch.float32, non_blocking=True)[None]
            x = torch.sigmoid(logits)[None]
            s = mg.expected_contour_scores(x, tf, te, border=8, shifts=True)
            loss = -s.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            x_opt = torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32)
        np.save(CACHE / f"univ_tmpl_{init_name}_s{steps}.npy", x_opt)
        for mult, g in [(1.0, 1.0), (1.0, 1.6), (1.0, 2.2), (1.0, 0.7), (0.7, 1.0), (0.5, 1.0)]:
            img = np.clip((x_opt ** g) * mult, 0.0, 1.0)
            batch = np.broadcast_to(img[None], (len(idx_200), 64, 64)).copy()
            sc = score_images_ocf(batch, idx_200)
            print(f"  univ({init_name:10s},s={steps:3d}) g={g:.1f} *{mult:.1f} | min={img.min():.2f} mean={img.mean():.2f} max={img.max():.2f} | OCF(n=200)={sc:5.2f}", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
