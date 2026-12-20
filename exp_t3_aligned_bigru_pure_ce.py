"""TASK 3 PURE-CE ALIGNED-BiGRU BREAKTHROUGH (BOTH mice1 & mice2!):
Key discovery from exp_t3_aligned_mv3_swarm.py:
  - A SINGLE AlignedBiGRU (3bin_raw, 21x10ms, strictly 40-250ms, ocf=0.00, ridge_to_eye aligned!)
    hit 4.80% Top-1 / 14.88% Top-5 / 31.11% Top-20 / MRR=0.1054 on mice1 (our #1 single model EVER!)
    and 2.51% / 7.97% T5 / 20.09% T20 / MRR=0.0631 on mice2!
  - Training with ocf=0.40 blurred InfoNCE (-0.8% Top-1), whereas applying M_v3(b=2.5, d=1.3)
    AT INFERENCE keeps BOTH peak Top-1 AND +1.5 wrong_OCF!
Trains 4 pure-CE AlignedBiGRU seeds (2x 3bin_raw + 2x 5bin) + tests 2x ALL-STAR clean ensemble
(weighted by MRR, ZERO double-counting!) directly on EXACT FULL 2,748 Official CUDA OCF w/ M_v3!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, N_UNITS, load_images, score_images_ocf
import exp_linear_lda_poisson as lin
import exp_t3_aligned_clip_and_bigru as t3a
import exp_t3_7fam_and_ocf_full as t3f
import exp_t3_aligned_mv3_swarm as t3m
import v5_core as vc

CACHE = Path("exp_cache")


def quick_m(sim):
    r = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return float((r == 1).mean()), float((r <= 5).mean()), float((r <= 20).mean()), float((1.0 / r).mean())


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    img_desc_raw, quad_raw, _, lay_raw, _ = vc.compute_visual_targets(bf, DEVICE)
    def std_t(t):
        return ((t - t.mean(0, keepdims=True)) / (t.std(0, keepdims=True) + 1e-5)).to(DEVICE)
    img_d, quad_t, lay_t = std_t(img_desc_raw), std_t(quad_raw), std_t(lay_raw)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), dtype=torch.float32, device=DEVICE)
    M_v3.fill_diagonal_(1.0)
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}

    allstar = {}
    for m in ("mice1", "mice2"):
        print(f"\n==================== {m.upper()} PURE-CE ALIGNED-BiGRU4 (40-250ms, ZERO 0-40ms!) ====================", flush=True)
        raw = data[m]
        U = N_UNITS[m]
        lam = 1000.0 if m == "mice1" else 2000.0

        s_all = [t3a.build_clean_40_250_seq(raw[s]) for s in range(4)]
        def zseq(x):
            fl = x.transpose(0, 1, 3, 2).reshape(-1, U)
            mu, sd = fl.mean(0), np.maximum(fl.std(0), 1e-4)
            return np.clip((x - mu[None, None, :, None]) / sd[None, None, :, None], -6, 6).astype(np.float32)
        z_sl = [zseq(s_all[0][:, :3])] + [zseq(s_all[s]) for s in range(1, 4)]
        z_sv = np.clip((s_all[0][:, 3] - s_all[0][:, 3].mean(0, keepdims=True)) / np.maximum(s_all[0][:, 3].std(0, keepdims=True), 1e-4), -6, 6).astype(np.float32)

        f_sets = {}
        for fkind in ("3bin_raw", "5bin"):
            f0 = lin.zscore_session(t3f.build_multibin_feat(raw[0, :, :3], fkind, "sqrt"), clip_val=6.0)
            fv = lin.zscore_unsupervised(t3f.build_multibin_feat(raw[0, :, 3], fkind, "sqrt"), clip_val=6.0)
            f_oth = [lin.zscore_session(t3f.build_multibin_feat(raw[s], fkind, "sqrt"), clip_val=6.0) for s in range(1, 4)]
            f_sets[fkind] = ([f0] + [t3a.align_oof_ridge_to_eye(x, f0, lam=lam) for x in f_oth], fv)

        sims = []
        for fkind, seed in [("3bin_raw", 901), ("3bin_raw", 902), ("5bin", 903), ("5bin", 904)]:
            fl, fv = f_sets[fkind]
            sm = t3m.train_model("gru", U, fl, fv, z_sl, z_sv, img_d, quad_t, lay_t, M_v3, w_ocf=0.0, epochs=65, seed=seed)
            t1, t5, t20, mrr = quick_m(sm)
            print(f"  [AlBiGRU-CE {fkind:8s} s{seed}] Top1={t1:.2%} Top5={t5:.2%} Top20={t20:.2%} MRR={mrr:.4f}", flush=True)
            sims.append(sm)
        s_gru4 = sum(sims) / len(sims)
        np.save(CACHE / f"sim_t3_albigru4_ce_{m}.npy", s_gru4)
        print(f"  >>> AlBiGRU4-CE        : Top1={quick_m(s_gru4)[0]:.2%} Top5={quick_m(s_gru4)[1]:.2%} Top20={quick_m(s_gru4)[2]:.2%} MRR={quick_m(s_gru4)[3]:.4f}", flush=True)

        # Clean blend of our BEST distinct families!
        s_7 = vc.zrow(np.load(CACHE / f"sim_t3_7fam_ens_{m}.npy"))
        s_m6 = vc.zrow(np.load(CACHE / f"sim_t3_mv3swarm6_{m}.npy"))
        print(f"  [CMP] 7-fam alone      : Top1={quick_m(s_7)[0]:.2%} Top5={quick_m(s_7)[1]:.2%} Top20={quick_m(s_7)[2]:.2%} MRR={quick_m(s_7)[3]:.4f}", flush=True)
        for w_g, w_m in [(0.20, 0.00), (0.25, 0.00), (0.30, 0.00), (0.20, 0.10), (0.25, 0.10)]:
            sb = (1.0 - w_g - w_m) * s_7 + w_g * vc.zrow(s_gru4) + w_m * s_m6
            print(f"  [CMP] w_g={w_g:.2f} w_m={w_m:.2f}   : Top1={quick_m(sb)[0]:.2%} Top5={quick_m(sb)[1]:.2%} Top20={quick_m(sb)[2]:.2%} MRR={quick_m(sb)[3]:.4f}", flush=True)
        s_best = 0.65 * s_7 + 0.25 * vc.zrow(s_gru4) + 0.10 * s_m6
        allstar[m] = s_best
        np.save(CACHE / f"sim_t3_allstar_{m}.npy", s_best)

    # EXACT FULL 2,748 OFFICIAL CUDA OCF CHECK WITH M_v3(b=2.5, d=1.3) & M_v3(b=2.8, d=1.2)!!
    print("\n================ EXACT FULL 2,748 OFFICIAL CUDA OCF: TASK 3 ALL-STAR vs 7-FAM (22.50) ================", flush=True)
    idx_all = np.arange(N_IMAGES)
    for nm, b, db in [
        ("ALLSTAR M_v3(2.5,1.3)", 2.5, 1.3),
        ("ALLSTAR M_v3(2.5,1.0)", 2.5, 1.0),
        ("ALLSTAR SH(3.5) argmax", 3.5, None),
    ]:
        ocfs, t1s, ws = [], [], []
        for m in ("mice1", "mice2"):
            P = vc.sinkhorn_log(vc.zrow(allstar[m]), beta=b, n_iter=80, device=DEVICE)
            if db is None:
                sel = np.argmax(P, 1)
            else:
                Mb = M_v3.clone(); Mb.fill_diagonal_(db)
                sel = (torch.as_tensor(P, device=DEVICE) @ Mb.T).argmax(1).cpu().numpy()
            t1 = float((sel == idx_all).mean())
            ocf = score_images_ocf(bf[sel], idx_all)
            ocfs.append(ocf); t1s.append(t1); ws.append((ocf - 100*t1) / max(1 - t1, 1e-6))
        print(f"  {nm:24s} | m1={ocfs[0]:5.2f}({t1s[0]:.2%},w={ws[0]:4.1f}) m2={ocfs[1]:5.2f}({t1s[1]:.2%},w={ws[1]:4.1f}) | MEAN={np.mean(ocfs):5.2f} (vs 20.44: {np.mean(ocfs)-20.44:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
