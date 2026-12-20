"""Clean NON-DOUBLE-COUNTED Task 3 Ensemble combining our #1 (#1 AlTF4) and #2 (#2 AlBiGRU4)
aligned families with our unaligned families (CLIP4, HybEns, BiGRU5ms, 4P-LDA+Al)!
Zero retraining (~2 min total for screening ALL 2,748 MRR + exact FULL 2,748 OCF on winner!).
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import v5_core as vc

CACHE = Path("exp_cache")


def quick_m(sim):
    r = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return float((r == 1).mean()), float((r <= 5).mean()), float((r <= 20).mean()), float((1.0 / r).mean())


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    idx_all = np.arange(N_IMAGES)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)

    fams = {}
    for m in ("mice1", "mice2"):
        s_c4 = vc.zrow(np.load(CACHE / f"sim_t3_clip4_{m}.npy"))
        s_hb = vc.zrow(np.load(CACHE / f"sim_t3_deep_ens_{m}.npy"))
        s_g0 = vc.zrow(np.load(CACHE / f"sim_t3_bigru2_{m}.npy"))
        s_r6 = vc.zrow(np.load(CACHE / f"sim_t3_resonly6_{m}.npy"))
        s_ga = vc.zrow(np.load(CACHE / f"sim_t3_albigru4_ce_{m}.npy"))
        s_tf = vc.zrow(np.load(CACHE / f"sim_t3_altf4_ce_{m}.npy"))
        s_lda = vc.zrow(np.load(CACHE / f"sim_t3_aligned_rf_{m}.npy"))
        s_rf = vc.zrow(np.load(CACHE / f"sim_t3_rf_eblda_{m}.npy"))
        s_sm = vc.zrow(np.load(CACHE / f"sim_t3_eblda_s1only_{m}.npy"))
        s_lda_mix = vc.zrow(0.35 * s_rf + 0.35 * s_lda + 0.30 * s_sm)
        fams[m] = (s_c4, s_hb, s_g0, s_lda_mix, s_r6, s_ga, s_tf)
        print(f"=== {m.upper()} INDIVIDUAL FAMILIES (Top-1 / Top-5 / Top-20 / MRR) ===", flush=True)
        for nm, sx in [("CLIP4", s_c4), ("HybEns", s_hb), ("BiGRU5ms", s_g0), ("LDA-mix", s_lda_mix), ("ResOnly6", s_r6), ("AlBiGRU4", s_ga), ("AlTF4", s_tf)]:
            t1, t5, t20, mrr = quick_m(sx)
            print(f"  {nm:10s}: {t1:.2%} / {t5:.2%} / {t20:.2%} / {mrr:.4f}", flush=True)

    # Compare clean non-double-counted weightings (same weights BOTH mice!)
    print("\n=== CLEAN NON-DOUBLE-COUNTED ENSEMBLES (mean across BOTH mice) ===", flush=True)
    cands = [
        ("prev_v5.3",     None),
        ("bal_6fam",      (0.22, 0.18, 0.08, 0.22, 0.00, 0.14, 0.16)),
        ("bal_7fam_eq",   (0.20, 0.16, 0.08, 0.20, 0.08, 0.13, 0.15)),
        ("deep_tf_gru",   (0.20, 0.18, 0.06, 0.20, 0.00, 0.16, 0.20)),
        ("hyb_heavy",     (0.20, 0.22, 0.06, 0.18, 0.00, 0.14, 0.20)),
        ("lda_heavy",     (0.20, 0.16, 0.06, 0.26, 0.00, 0.14, 0.18)),
        ("all7_no_oldg",  (0.20, 0.20, 0.00, 0.20, 0.08, 0.14, 0.18)),
    ]
    best = (0.0,)
    for nm, ws in cands:
        rs = []
        for m in ("mice1", "mice2"):
            if ws is None:
                s = np.load(CACHE / f"sim_t3_v52_final_{m}.npy")
            else:
                s = sum(w * x for w, x in zip(ws, fams[m]))
            rs.append(quick_m(s))
        mt1, mt5, mt20, mmrr = [np.mean([x[i] for x in rs]) for i in range(4)]
        print(f"  {nm:14s} | m1={rs[0][0]:.2%}/{rs[0][3]:.4f} m2={rs[1][0]:.2%}/{rs[1][3]:.4f} | MEAN T1={mt1:.2%} T5={mt5:.2%} T20={mt20:.2%} MRR={mmrr:.4f}", flush=True)
        if ws is not None and mmrr > best[0]:
            best = (mmrr, nm, ws)

    print(f"\n>>> FULL 2,748 EXACT OFFICIAL CUDA OCF: WINNER '{best[1]}' {best[2]} vs prev_v5.3 (22.68)", flush=True)
    for lbl, ws in [("prev_v5.3 (22.68)", None), (f"{best[1]}", best[2])]:
        ocfs, t1s, ws_o = [], [], []
        for m in ("mice1", "mice2"):
            s = np.load(CACHE / f"sim_t3_v52_final_{m}.npy") if ws is None else sum(w * x for w, x in zip(ws, fams[m]))
            if ws is not None:
                np.save(CACHE / f"sim_t3_v54_clean_{m}.npy", s)
            P = torch.as_tensor(vc.sinkhorn_log(vc.zrow(s), beta=3.0, n_iter=80, device=DEVICE), device=DEVICE)
            sel = (P @ M_v3.T).argmax(1).cpu().numpy()
            t1 = float((sel == idx_all).mean())
            ocf = score_images_ocf(bf[sel], idx_all)
            ocfs.append(ocf); t1s.append(t1); ws_o.append((ocf - 100*t1) / max(1 - t1, 1e-6))
        print(f"  {lbl:20s} | m1={ocfs[0]:5.2f}({t1s[0]:.2%},w={ws_o[0]:4.1f}) m2={ocfs[1]:5.2f}({t1s[1]:.2%},w={ws_o[1]:4.1f}) | MEAN={np.mean(ocfs):5.2f} (vs 20.44: {np.mean(ocfs)-20.44:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
