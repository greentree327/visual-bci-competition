"""Clean non-double-counted 5-family Task 3 ensemble + GatedBin(tau=2.0, K=12)
across ALL 5 verified families (NO double-counting!):
  1. CLIP4 (4-model session-adapted FastDilated + tconv, 70% 1-rep)
  2. HybEns (AnchoredHybrid-Conv + Temporal Transformer + OCF-SoftTarget + CLIP-DP)
  3. BiGRU-5ms (2-model bidirectional GRU on unsmoothed 42-bin 5ms spikes)
  4. RF-EB-LDA (all-sessions Factorized V1-RF CNN + Ridge prior)
  5. 5-view Same-Session-Only RF-EB-LDA (+ sub_early arousal covariate regression)
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import exp_eb_lda_v2 as eb
import exp_task3_s1_breakthrough as t3s
import exp_test_gray_opt as gopt
import v5_core as vc

CACHE = Path("exp_cache")


def quick_m(sim):
    r = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return float((r == 1).mean()), float((r <= 5).mean()), float((r <= 20).mean()), float((1.0 / r).mean())


def main():
    t0 = time.time()
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE); Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)

    fams = {}
    for m in ("mice1", "mice2"):
        s_c4 = vc.zrow(np.load(CACHE / f"sim_t3_clip4_{m}.npy"))
        s_hyb = vc.zrow(np.load(CACHE / f"sim_t3_deep_ens_{m}.npy"))
        s_gru = vc.zrow(np.load(CACHE / f"sim_t3_bigru2_{m}.npy"))
        s_rf = vc.zrow(np.load(CACHE / f"sim_t3_rf_eblda_{m}.npy"))
        rf_p = torch.as_tensor(np.load(CACHE / f"rf_cnn_t3_s1r3_{'m1' if m=='mice1' else 'm2'}.npy"), device=DEVICE)
        mv = []
        for mode, tr, se, sp, ur in [
            ("ms_40_250_3bin", "sqrt", True, False, True),
            ("ms_40_250_3bin", "log1p", True, False, True),
            ("ms_40_250_3bin", "sqrt", True, True, True),
            ("ms_50_250_4bin", "sqrt", True, False, False),
            ("late_40_250_1bin", "sqrt", True, False, False),
        ]:
            (ss, _, _), _ = t3s.build_same_sess_eblda(
                data[m], 0, U_v, S_v, mode=mode, tr=tr, eb_scale=1.0, sc=0.5,
                sub_early=se, sub_pop=sp, cnn_prior=(rf_p if ur else None), w_cnn=0.55,
            )
            mv.append(vc.zrow(ss))
        s_sm = sum(mv) / len(mv)
        fams[m] = (s_c4, s_hyb, s_gru, s_rf, s_sm)
        print(f"=== {m.upper()} INDIVIDUAL FAMILIES ===", flush=True)
        for nm, s in [("CLIP4", s_c4), ("HybEns", s_hyb), ("BiGRU5ms", s_gru), ("RF-All", s_rf), ("5v-SameRF", s_sm)]:
            t1, t5, t20, mrr = quick_m(s)
            print(f"  {nm:10s}: Top1={t1:.2%} Top5={t5:.2%} Top20={t20:.2%} MRR={mrr:.4f}", flush=True)

    # Test clean weight combinations (same weights for BOTH mice!)
    print("\n=== CLEAN 5-FAMILY WEIGHT COMPARISON (mean across BOTH mice) ===", flush=True)
    best_w = (0,)
    for wc, wh, wg, wr, ws in [
        (0.28, 0.25, 0.17, 0.12, 0.18),
        (0.26, 0.26, 0.18, 0.10, 0.20),
        (0.25, 0.25, 0.20, 0.10, 0.20),
        (0.30, 0.25, 0.15, 0.10, 0.20),
        (0.28, 0.28, 0.14, 0.10, 0.20),
        (0.25, 0.30, 0.15, 0.10, 0.20),
    ]:
        rs = []
        for m in ("mice1", "mice2"):
            s_c4, s_hyb, s_gru, s_rf, s_sm = fams[m]
            s = wc * s_c4 + wh * s_hyb + wg * s_gru + wr * s_rf + ws * s_sm
            rs.append(quick_m(s))
        mt1, mt5, mt20, mmrr = [np.mean([x[i] for x in rs]) for i in range(4)]
        print(f"  w=({wc:.2f},{wh:.2f},{wg:.2f},{wr:.2f},{ws:.2f}) | mean Top1={mt1:.2%} (m1={rs[0][0]:.2%} m2={rs[1][0]:.2%}) Top5={mt5:.2%} MRR={mmrr:.4f}", flush=True)
        if mmrr > best_w[0]:
            best_w = (mmrr, (wc, wh, wg, wr, ws))

    wc, wh, wg, wr, ws = best_w[1]
    print(f"\n>>> BEST WEIGHTS (by MRR): {best_w[1]} — Scoring 1,000 imgs Official CUDA OCF!", flush=True)
    _, bf, _ = load_images()
    glyph_t = torch.as_tensor(bf, dtype=torch.float32, device=DEVICE)
    idx = np.linspace(0, N_IMAGES - 1, 1000, dtype=int)
    ocfs_c, ocfs_b, ocfs_g = [], [], []
    for m in ("mice1", "mice2"):
        s_c4, s_hyb, s_gru, s_rf, s_sm = fams[m]
        s_ens = wc * s_c4 + wh * s_hyb + wg * s_gru + wr * s_rf + ws * s_sm
        P_c = vc.sinkhorn_log(vc.zrow(s_ens), beta=3.5, n_iter=80, device=DEVICE)
        sel = np.argmax(P_c, axis=1)
        sel_t = torch.as_tensor(sel[idx], dtype=torch.long, device=DEVICE)
        pred_c = glyph_t[sel_t].cpu().numpy()
        pred_g, pred_b = pred_c.copy(), pred_c.copy()
        P_2 = torch.as_tensor(vc.sinkhorn_log(vc.zrow(s_ens), beta=2.0, n_iter=80, device=DEVICE)[idx], device=DEVICE)
        for s in range(0, len(idx), 25):
            e = min(s + 25, len(idx))
            w, ci = torch.topk(P_2[s:e], 12, dim=1)
            w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
            xq, xb, eg, ec, eb_s = gopt.optimize_gray_batch(ci, w, glyph_t, sel_t[s:e], n_steps=32, shift_steps=8, lr=0.15, border=8, init_mode="norm_wmean")
            ug = (eg > ec).cpu().numpy()
            ub = (eb_s > ec).cpu().numpy()
            pred_g[s:e][ug] = xq.cpu().numpy()[ug]
            pred_b[s:e][ub] = xb.cpu().numpy()[ub]
        rc, rg, rb = score_images_ocf(pred_c, idx), score_images_ocf(pred_g, idx), score_images_ocf(pred_b, idx)
        sh_t1 = float((sel == np.arange(N_IMAGES)).mean())
        print(f"  {m} (1k imgs): SH3.5 Top1={sh_t1:.2%} | Crisp={rc:.2f} | GatedGray={rg:.2f} | GatedBin={rb:.2f}", flush=True)
        ocfs_c.append(rc); ocfs_g.append(rg); ocfs_b.append(rb)
    print(f"\n>>> FINAL TASK 3 MEAN (baseline=20.44): Crisp={np.mean(ocfs_c):.2f} (+{np.mean(ocfs_c)-20.44:.2f}) | GatedGray={np.mean(ocfs_g):.2f} (+{np.mean(ocfs_g)-20.44:.2f}) | GatedBin={np.mean(ocfs_b):.2f} (+{np.mean(ocfs_b)-20.44:.2f})", flush=True)
    print(f"DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
