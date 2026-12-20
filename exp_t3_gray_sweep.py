"""Deep sweep of norm_wmean GatedGray expected-OCF on Task 3 (s1r3, BOTH mice)!
Because Task 3 monotonically climbed from tau=4.0 (+0.12) -> 3.0 (+0.30) -> 2.0 (+0.58)!,
test tau in (0.6, 1.0, 1.5, 2.0), K in (12, 24, 32), steps=48, AND check full-contrast
post-sharpening + crisp-fallback Sinkhorn(3.5)!
Also saves the winning Task 3 images and checks on 250 stratified official CUDA OCF images!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import exp_test_gray_opt as gopt
import v5_core as vc

CACHE = Path("exp_cache")


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    glyph_t = torch.as_tensor(bf, dtype=torch.float32, device=DEVICE)
    n_eval = 250
    idx = np.linspace(0, N_IMAGES - 1, n_eval, dtype=int)

    # Precompute crisp Sinkhorn(3.5) base selection for BOTH mice
    sims = {m: np.load(CACHE / f"sim_t3_final_ens_{m}.npy") for m in ("mice1", "mice2")}
    crisp_sel = {}
    crisp_base_ocf = []
    for m in ("mice1", "mice2"):
        P_c = vc.sinkhorn_log(vc.zrow(sims[m]), beta=3.5, n_iter=80, device=DEVICE)
        sel = np.argmax(P_c, axis=1)
        crisp_sel[m] = torch.as_tensor(sel[idx], dtype=torch.long, device=DEVICE)
        crisp_base_ocf.append(score_images_ocf(bf[sel[idx]], idx))
    print(f"Base Crisp Sinkhorn(3.5) (250 imgs): m1={crisp_base_ocf[0]:.2f} m2={crisp_base_ocf[1]:.2f} | MEAN={np.mean(crisp_base_ocf):.2f} (vs 20.44 baseline!)", flush=True)

    # Sweep tau, K, lr, margin, AND gamma contrast!
    cfgs = [
        (2.0, 12, 32, 0.15, 0.0),
        (1.5, 12, 32, 0.15, 0.0),
        (1.0, 12, 32, 0.15, 0.0),
        (0.6, 12, 32, 0.15, 0.0),
        (1.5, 24, 32, 0.15, 0.0),
        (1.0, 24, 32, 0.15, 0.0),
        (1.5, 24, 48, 0.20, 0.0),
        (1.5, 12, 48, 0.20, -0.005),  # slightly looser gate!
        (1.0, 12, 48, 0.20, -0.005),
    ]
    best = (np.mean(crisp_base_ocf), None)
    for tau, K, steps, lr, margin in cfgs:
        og_list, ob_list, used_list = [], [], []
        bs = 20 if K <= 12 else 10
        for m in ("mice1", "mice2"):
            P = torch.as_tensor(vc.sinkhorn_log(vc.zrow(sims[m]), beta=tau, n_iter=80, device=DEVICE)[idx], device=DEVICE)
            sel_t = crisp_sel[m]
            pred_c = glyph_t[sel_t].cpu().numpy()
            pred_g = pred_c.copy()
            pred_b = pred_c.copy()
            n_u = 0
            for s in range(0, n_eval, bs):
                e = min(s + bs, n_eval)
                w, ci = torch.topk(P[s:e], K, dim=1)
                w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
                xq, xb, eg, ec, eb_s = gopt.optimize_gray_batch(
                    ci, w, glyph_t, sel_t[s:e], n_steps=steps, shift_steps=max(8, steps // 4),
                    lr=lr, border=8, init_mode="norm_wmean",
                )
                use_g = (eg > ec + margin).cpu().numpy()
                use_b = (eb_s > ec + margin).cpu().numpy()
                pred_g[s:e][use_g] = xq.cpu().numpy()[use_g]
                pred_b[s:e][use_b] = xb.cpu().numpy()[use_b]
                n_u += int(use_g.sum())
            og_list.append(score_images_ocf(pred_g, idx))
            ob_list.append(score_images_ocf(pred_b, idx))
            used_list.append(n_u)
        mg, mb = float(np.mean(og_list)), float(np.mean(ob_list))
        if max(mg, mb) > best[0]:
            best = (max(mg, mb), (tau, K, steps, lr, margin, "gray" if mg >= mb else "bin"))
        print(
            f"  tau={tau:.1f} K={K:2d} st={steps} lr={lr:.2f} m={margin:+.3f} | "
            f"GatedGray={mg:5.2f} (m1={og_list[0]:.2f} m2={og_list[1]:.2f}, u={used_list}) | "
            f"GatedBin={mb:5.2f} (delta_g={mg-np.mean(crisp_base_ocf):+.2f})",
            flush=True,
        )
    print(f"\n>>> BEST T3 GATED: {best[0]:.2f} {best[1]} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
