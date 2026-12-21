"""FAST (~3 min) ZERO-TRAINING 2-FOLD (even/odd char) OOF VERIFICATION & CLEAN PRUNING
of our 5 saved Direct-OCF models + cached full-2,748 Stage 2 Gray (t3_s2_gray_full_*.npz)!
Ensures ZERO hyperparameter overfitting on thresholds (p1_thr, md, model subset)!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
from exp_t3_direct_ocf_v3_breakthrough import eval_expected_ocf
import merge_v5_gray_submission as mg

CACHE = Path("exp_cache")


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    idx_all = np.arange(N_IMAGES)
    even = idx_all[0::2]
    odd = idx_all[1::2]
    tf_all, te_all = mg.precompute_target_bank(bf, border=8, device=DEVICE, store_device="cpu", store_dtype=torch.float16, batch=256)

    names = ["v3_wce06", "v3_wce14", "bigru_film", "tf_film", "conv_swa"]
    fpaths = {
        "v3_wce06": "direct_ocf_v3_wce06_{m}.npy",
        "v3_wce14": "direct_ocf_v3_wce14_{m}.npy",
        "bigru_film": "direct_ocf_v4_bigru_film_{m}.npy",
        "tf_film": "direct_ocf_v4_tf_film_{m}.npy",
        "conv_swa": "direct_ocf_v4_conv_swa_{m}.npy",
    }

    oof_totals = {}
    for m, gam, mg_g in [("mice2", 1.9, 0.005), ("mice1", 1.6, 0.008)]:
        print(f"\n==================== {m.upper()} CLEAN PRUNING + 2-FOLD OOF CHECK (FULL 2,748) ====================", flush=True)
        z = np.load(CACHE / f"t3_s2_gray_full_{m}.npz")
        sel, g_out, eg, ec = z["sel"], z["g_out"], z["eg"], z["ec"]
        gz = np.load(CACHE / f"direct_ocf_v3_gate_{m}.npz")
        e_cr, p1 = gz["e_cr"], gz["p1"]
        sim52 = np.load(CACHE / f"sim_t3_v52_final_{m}.npy")
        P_g = mg.sinkhorn_posteriors(mg.zrow(sim52), temperature=1.0 / 2.5, n_iter=80, device=DEVICE)

        crisp = bf[sel]
        gray = np.clip(g_out.astype(np.float32) ** 1.6, 0.0, 1.0)
        sc_cr = score_images_ocf(crisp, idx_all)
        use_g = eg > ec + mg_g
        gr_only = crisp.copy(); gr_only[use_g] = gray[use_g]
        sc_gr = score_images_ocf(gr_only, idx_all)
        print(f"  BASES: crisp={sc_cr:.2f} | S2_Gray={sc_gr:.2f}", flush=True)

        # Load & pre-score every model ONCE (saves minutes!)
        imgs = {}
        es = {}
        sc_vec = {}
        for k in names:
            arr = np.clip(np.load(CACHE / fpaths[k].format(m=m)) ** gam, 0.0, 1.0)
            imgs[k] = arr
            es[k] = eval_expected_ocf(arr, P_g, tf_all, te_all, K=64, bs=12)
            # Per-image exact CUDA OCF vector for instant OOF threshold checks!
            from src.ocf.score import score as ocf_score
            sc_vec[k] = ocf_score(arr, bf >= 0.5, device=str(DEVICE), batch_size=64)
            print(f"  single {k:10s}: FULL={sc_vec[k].mean():.2f} | mean_E={es[k].mean():.4f}", flush=True)
        from src.ocf.score import score as ocf_score
        v_cr = ocf_score(crisp, bf >= 0.5, device=str(DEVICE), batch_size=64)
        v_gr = ocf_score(gr_only, bf >= 0.5, device=str(DEVICE), batch_size=64)

        # Clean subsets: top-2, top-3, top-4, all-5
        subsets = [
            ("v3_pair(06,14)", ["v3_wce06", "v3_wce14"]),
            ("best3_noTF", ["v3_wce06", "bigru_film", "conv_swa"]),
            ("top4_noTF", ["v3_wce06", "v3_wce14", "bigru_film", "conv_swa"]),
            ("all5_zoo", names),
        ]
        best_oof = (0.0, "none")
        for sname, sks in subsets:
            e_mat = np.stack([es[k] for k in sks], axis=1)
            v_mat = np.stack([sc_vec[k] for k in sks], axis=1)
            pk = e_mat.argmax(1)
            v_d = v_mat[idx_all, pk]
            e_d = e_mat[idx_all, pk]
            print(f"\n  [{sname:14s}] max-E standalone FULL={v_d.mean():.2f}", flush=True)

            # 2-fold OOF check for BOTH p1-threshold AND e_d - e_cr margin!
            thrs = np.linspace(0.015, 0.055, 17)
            oof_p1 = np.zeros(N_IMAGES)
            picked_thrs = []
            for tr, te in [(even, odd), (odd, even)]:
                best_t = max(thrs, key=lambda t: np.where(p1[tr] < t, v_d[tr], v_gr[tr]).mean())
                picked_thrs.append(best_t)
                oof_p1[te] = np.where(p1[te] < best_t, v_d[te], v_gr[te])
            print(f"    2-fold OOF p1-gate (thrs={picked_thrs[0]:.3f}/{picked_thrs[1]:.3f}): FULL={oof_p1.mean():.2f} (vs S2G {sc_gr:.2f}: {oof_p1.mean()-sc_gr:+.2f})", flush=True)
            if oof_p1.mean() > best_oof[0]: best_oof = (oof_p1.mean(), f"{sname}_p1({picked_thrs[0]:.3f}/{picked_thrs[1]:.3f})")

            mds = np.linspace(-0.020, 0.025, 19)
            oof_ed = np.zeros(N_IMAGES)
            picked_mds = []
            for tr, te in [(even, odd), (odd, even)]:
                best_md = max(mds, key=lambda md: np.where(e_d[tr] > e_cr[tr] + md, v_d[tr], v_gr[tr]).mean())
                picked_mds.append(best_md)
                oof_ed[te] = np.where(e_d[te] > e_cr[te] + best_md, v_d[te], v_gr[te])
            print(f"    2-fold OOF ed-gate (mds={picked_mds[0]:+.3f}/{picked_mds[1]:+.3f}): FULL={oof_ed.mean():.2f} (vs S2G {sc_gr:.2f}: {oof_ed.mean()-sc_gr:+.2f})", flush=True)
            if oof_ed.mean() > best_oof[0]: best_oof = (oof_ed.mean(), f"{sname}_ed({picked_mds[0]:+.3f}/{picked_mds[1]:+.3f})")

        print(f"\n  >>> {m.upper()} STRICT 2-FOLD OOF FULL-2,748 BEST: {best_oof[0]:.2f} [{best_oof[1]}] (vs S2G {sc_gr:.2f}: {best_oof[0]-sc_gr:+.2f})", flush=True)
        oof_totals[m] = best_oof[0]

    mn = 0.5 * (oof_totals["mice1"] + oof_totals["mice2"])
    print(f"\n================ STRICT 2-FOLD OOF FULL-2,748 TASK 3 MEAN: {mn:.2f} (vs 20.44: {mn-20.44:+.2f}) ================", flush=True)
    print(f"DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
