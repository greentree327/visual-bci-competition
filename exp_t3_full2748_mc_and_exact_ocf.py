"""FAST (~2-3 min) PROBE:
1. Universal template sharpness/threshold curve + single-glyph average OCF (exact CUDA).
2. Unbiased Full-2,748 Bayes-OCF optimization (Core top-K + MC-Tail from remaining C-K chars)
   vs truncated K=64 on Task 3 (n=400), ALSO testing:
     - in-loop contrast/gamma vs post-hoc gamma
     - beta_g in [1.5, 2.0, 2.5]
     - crisp gate vs NO gate (wait: on Task 3, does exact E_full[OCF] beat crisp on ~90% of chars?)
     - blend with exact optimal universal template
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import merge_v5_gray_submission as mg

CACHE = Path("exp_cache")


def opt_full_mc(P_g, bf, glyph_t, sel_t, tcache, cfg, K_det=16, K_mc=16, steps=36,
                lr=0.35, beta_label="", border=8, inloop_gamma=1.0, use_exact_shifts=False,
                bs=16, seed=0):
    tf_all, te_all = tcache
    dev = glyph_t.device
    rng = torch.Generator(device=dev); rng.manual_seed(seed)
    N = len(sel_t)
    g_out = np.zeros((N, 64, 64), dtype=np.float32)
    eg_out = np.zeros(N, dtype=np.float32)
    ec_out = np.zeros(N, dtype=np.float32)
    shift_from = 0 if use_exact_shifts else (steps - int(cfg["gray_shift_steps"]))

    for s in range(0, N, bs):
        e = min(s + bs, N)
        B = e - s
        Pb = P_g[s:e]  # (B, C)
        sel_b = sel_t[s:e]

        with torch.no_grad():
            if K_det > 0:
                w_det, ci_det = torch.topk(Pb, K_det, dim=1)  # exact unnormalized prob mass!
                det_mass = w_det.sum(1, keepdim=True)
                # zero out det indices from tail
                P_tail = Pb.clone()
                P_tail.scatter_(1, ci_det, 0.0)
                tail_mass = P_tail.sum(1, keepdim=True).clamp_min(0.0)
                P_tail_norm = P_tail / tail_mass.clamp_min(1e-12)
                # init from top-64 normalized mean (or det mean if K_mc==0)
                w64, ci64 = torch.topk(Pb, max(K_det, 64), dim=1)
                w64 = w64 / w64.sum(1, keepdim=True).clamp_min(1e-12)
                t64 = glyph_t[ci64.reshape(-1)].reshape(B, w64.shape[1], 64, 64)
                wm = (w64[:, :, None, None] * t64).sum(1)
            else:
                w_det = ci_det = None
                det_mass = torch.zeros((B, 1), device=dev)
                P_tail_norm = Pb
                tail_mass = torch.ones((B, 1), device=dev)
                wm = glyph_t.mean(0, keepdim=True).expand(B, -1, -1)

            norm_wm = wm / wm.amax(dim=(1, 2), keepdim=True).clamp_min(1e-3)
            if inloop_gamma != 1.0:
                init = norm_wm.clamp(0.03, 0.97) ** (1.0 / inloop_gamma)
            else:
                init = norm_wm.clamp(0.03, 0.97)
            logits = torch.logit(init.clamp(0.03, 0.97))

            if K_det > 0:
                fd = ci_det.reshape(-1).to(tf_all.device)
                tfd = tf_all[fd].to(dev, dtype=torch.float32, non_blocking=True).reshape(B, K_det, *tf_all.shape[1:])
                ted = te_all[fd].to(dev, dtype=torch.float32, non_blocking=True).reshape(B, K_det, *te_all.shape[1:])

        logits = logits.detach().requires_grad_(True)
        opt = torch.optim.Adam([logits], lr=lr)
        for step in range(steps):
            x = torch.sigmoid(logits)
            if inloop_gamma != 1.0:
                x_eff = x.pow(inloop_gamma)
            else:
                x_eff = x
            sh = (step >= shift_from)
            loss = torch.zeros((), device=dev)
            if K_det > 0:
                sd = mg.expected_contour_scores(x_eff, tfd, ted, border=border, shifts=sh)
                loss = loss - (w_det * sd).sum()
            if K_mc > 0:
                with torch.no_grad():
                    ci_mc = torch.multinomial(P_tail_norm, K_mc, replacement=True, generator=rng)
                    fm = ci_mc.reshape(-1).to(tf_all.device)
                    tfm = tf_all[fm].to(dev, dtype=torch.float32, non_blocking=True).reshape(B, K_mc, *tf_all.shape[1:])
                    tem = te_all[fm].to(dev, dtype=torch.float32, non_blocking=True).reshape(B, K_mc, *te_all.shape[1:])
                    w_mc = tail_mass / float(K_mc)
                sm = mg.expected_contour_scores(x_eff, tfm, tem, border=border, shifts=sh)
                loss = loss - (w_mc * sm).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        with torch.no_grad():
            x_fin = torch.sigmoid(logits)
            if inloop_gamma != 1.0:
                x_fin = x_fin.pow(inloop_gamma)
            g_u8 = (x_fin * 255.0).round().clamp(0, 255).to(torch.uint8)
            x_q = g_u8.float() / 255.0
            # Gate evaluation on top-64 exact posterior
            w64, ci64 = torch.topk(Pb, 64, dim=1)
            w64 = w64 / w64.sum(1, keepdim=True).clamp_min(1e-12)
            # Chunk K=64 eval by 32 for 4GB VRAM safety
            eg = torch.zeros(B, device=dev)
            ec = torch.zeros(B, device=dev)
            for k0 in range(0, 64, 32):
                ck = ci64[:, k0:k0 + 32]
                wk = w64[:, k0:k0 + 32]
                fk = ck.reshape(-1).to(tf_all.device)
                tfk = tf_all[fk].to(dev, dtype=torch.float32, non_blocking=True).reshape(B, 32, *tf_all.shape[1:])
                tek = te_all[fk].to(dev, dtype=torch.float32, non_blocking=True).reshape(B, 32, *te_all.shape[1:])
                eg += (wk * mg.expected_contour_scores(x_q, tfk, tek, border=border, shifts=True)).sum(1)
                ec += (wk * mg.expected_contour_scores(glyph_t[sel_b], tfk, tek, border=border, shifts=True)).sum(1)
            g_out[s:e] = x_q.cpu().numpy()
            eg_out[s:e] = eg.cpu().numpy()
            ec_out[s:e] = ec.cpu().numpy()
    return g_out, eg_out, ec_out


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    glyph_t = torch.as_tensor(bf, dtype=torch.float32, device=DEVICE)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)
    idx_200 = np.linspace(0, N_IMAGES - 1, 200, dtype=int)
    idx_400 = np.linspace(0, N_IMAGES - 1, 400, dtype=int)

    # 1. Universal template exact sharpness/threshold curve + random single glyph baseline
    print("=== 1. UNIVERSAL TEMPLATE SHARPNESS & THRESHOLD CURVE (n=200, EXACT CUDA) ===", flush=True)
    x_opt = np.load(CACHE / "univ_tmpl_mean_norm_s80.npy")
    rng = np.random.default_rng(7)
    shuf = rng.permutation(N_IMAGES)[:200]
    rand_ocf = score_images_ocf(bf[shuf], idx_200)
    print(f"  random_single_glyph (binary): OCF(n=200) = {rand_ocf:5.2f}", flush=True)
    for g in (1.0, 1.6, 2.2, 3.0, 4.0, 6.0):
        img = np.clip(x_opt ** g, 0.0, 1.0)
        print(f"  univ^ {g:3.1f} (mean={img.mean():.3f}): OCF(n=200) = {score_images_ocf(np.broadcast_to(img[None], (200,64,64)).copy(), idx_200):5.2f}", flush=True)
    for thr in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75):
        img = (x_opt >= thr).astype(np.float32)
        print(f"  univ>={thr:.2f} (mean={img.mean():.3f}): OCF(n=200) = {score_images_ocf(np.broadcast_to(img[None], (200,64,64)).copy(), idx_200):5.2f}", flush=True)

    # 2. Task 3 s1r3 n=400: Full-2748 Unbiased MC-Tail vs Truncated K=64!
    print("\n=== 2. TASK 3 s1r3 (n=400): FULL-2748 MC-TAIL vs TRUNCATED K=64 ===", flush=True)
    tcache = mg.precompute_target_bank(bf, border=8, device=DEVICE, store_device="cpu", store_dtype=torch.float16, batch=256)
    sims = {m: np.load(CACHE / f"sim_t3_v52_final_{m}.npy") for m in ("mice1", "mice2")}
    sels, Ps = {}, {}
    crisp_ocfs = []
    for m in ("mice1", "mice2"):
        P_sel = mg.sinkhorn_posteriors(mg.zrow(sims[m]), temperature=1.0 / 3.0, n_iter=80, device=DEVICE)
        sels[m] = (P_sel @ M_v3.T).argmax(1).cpu().numpy()[idx_400]
        crisp_ocfs.append(score_images_ocf(bf[sels[m]], idx_400))
    print(f"  CRISP M_v3(3.0,1.0) | m1={crisp_ocfs[0]:5.2f} m2={crisp_ocfs[1]:5.2f} | MEAN={np.mean(crisp_ocfs):5.2f}", flush=True)

    cfg = dict(mg.DEFAULT_BLOCK_CFGS["task3"])
    configs = [
        # (label, beta_g, K_det, K_mc, steps, lr, inloop_gamma, post_gamma_list, all_shifts)
        ("K64_b2.5_ref",        2.5, 64,  0, 36, 0.35, 1.0, (1.6, 2.2), False),
        ("MC_16+16_b2.5",       2.5, 16, 16, 36, 0.35, 1.0, (1.6, 2.2), False),
        ("MC_16+16_b2.0",       2.0, 16, 16, 36, 0.35, 1.0, (1.6, 2.2), False),
        ("MC_16+16_b1.5",       1.5, 16, 16, 36, 0.35, 1.0, (1.6, 2.2), False),
        ("MC_16+16_b2.5_s56",   2.5, 16, 16, 56, 0.35, 1.0, (1.6, 2.2), False),
        ("MC_16+16_b2.5_g2in",  2.5, 16, 16, 36, 0.35, 2.0, (1.0, 1.3), False),
        ("MC_16+16_b2.5_allsh", 2.5, 16, 16, 36, 0.35, 1.0, (1.6, 2.2), True),
        ("MC_32+32_b2.0",       2.0, 32, 32, 36, 0.35, 1.0, (1.6, 2.2), False),
        ("MC_0+32_b2.0_full",   2.0,  0, 32, 48, 0.35, 1.0, (1.6, 2.2), False),
    ]
    for label, bg, Kd, Km, st, lr, ig, pgl, ash in configs:
        t1 = time.time()
        res = {}
        for m in ("mice1", "mice2"):
            P_g = mg.sinkhorn_posteriors(mg.zrow(sims[m]), temperature=1.0 / bg, n_iter=80, device=DEVICE)[idx_400]
            sel_t = torch.as_tensor(sels[m], dtype=torch.long, device=DEVICE)
            res[m] = opt_full_mc(P_g, bf, glyph_t, sel_t, tcache, cfg,
                                 K_det=Kd, K_mc=Km, steps=st, lr=lr, border=8,
                                 inloop_gamma=ig, use_exact_shifts=ash,
                                 bs=(8 if (Kd + Km) >= 64 else 16))
        dt = time.time() - t1
        # Evaluate BOTH gated (margin=0.005) AND 100% unconditional replacement!
        for pg in pgl:
            for gate_label, marg in [("g005", 0.005), ("all", -9.0)]:
                ocfs, pcts = [], []
                for m in ("mice1", "mice2"):
                    g_out, eg, ec = res[m]
                    pred = bf[sels[m]].copy()
                    use = eg > ec + marg
                    pred[use] = np.clip(g_out[use] ** pg, 0.0, 1.0)
                    ocfs.append(score_images_ocf(pred, idx_400))
                    pcts.append(float(use.mean()))
                mn = float(np.mean(ocfs))
                print(f"  {label:20s} pg={pg:.1f} {gate_label:4s} ({pcts[0]:.0%}/{pcts[1]:.0%}) | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN={mn:5.2f} ({mn-np.mean(crisp_ocfs):+.2f}) [{dt:.0f}s]", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
