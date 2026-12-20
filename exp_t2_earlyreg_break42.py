"""TASK 2 CLEAN EARLYREG + RIDGE_TO_EYE + V1GABOR SUPER-JEM (aiming 40.14 -> 41.5-43.0+ OCF!)
First prints a 3-second sanity check comparing exact `eb.prep_mu_sigma` on Base vs EarlyReg
(NO custom nr/cov bug!), then builds an 8-view clean EarlyReg + R2E + RelWt swarm and blends
cleanly with `sim_t2_rf_14v` (40.14 OCF)!
Evaluates FULL 2,748-image Official CUDA OCF!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, eval_similarity, load_images, score_images_ocf
import exp_eb_lda_v2 as eb
import exp_linear_lda_poisson as lin
import exp_joint_em_and_ocf as jem
import exp_t2_reliability_and_deep_em as t2r
import exp_t2_super18_jem as t2s
import v5_core as vc

CACHE = Path("exp_cache")


def quick_m(sim):
    r = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return float((r == 1).mean()), float((r <= 5).mean()), float((1.0 / r).mean())


def main():
    t0 = time.time()
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE); Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)

    sims_out = {}
    for m in ("mice1", "mice2"):
        tag = "m1" if m == "mice1" else "m2"
        old_p = np.load(CACHE / f"cnn_prior_t2_s4_{tag}.npy")
        rf_p = t2s.match_prior(np.load(CACHE / f"rf_cnn_t2_s4_{tag}.npy"), old_p)
        gab_p = t2s.match_prior(np.load(CACHE / f"v1gabor_t2_s4_{tag}.npy"), old_p)

        feats = [eb.build_ms_feat(data[m][s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        tr_b = [lin.zscore_session(feats[s], clip_val=6.0) for s in range(3)]
        te_b = lin.zscore_unsupervised(feats[3].mean(1), clip_val=6.0)
        mu_b, sig_b, nt_b = eb.prep_mu_sigma(tr_b)
        mr = eb.loo_ridge_svd(U_v, S_v, mu_b, 100.0).cpu().numpy()

        p_tri = 0.45 * rf_p + 0.35 * old_p + 0.20 * mr
        p_quad = 0.32 * rf_p + 0.28 * old_p + 0.25 * gab_p + 0.15 * mr
        p_seed = 0.55 * vc.zrow(np.load(CACHE / f"sim_t2_clip4_{m}.npy")) + 0.45 * vc.zrow(np.load(CACHE / f"sim_t2_deep_ens_{m}.npy"))
        s_14v = vc.zrow(np.load(CACHE / f"sim_t2_rf_14v_{m}.npy"))

        # Exact unsupervised reliability weights
        r_tr = [np.sqrt(data[m][s, :, :, :, 8:].sum(-1) + 0.375) for s in range(3)]
        r_te = np.sqrt(data[m][3, :, :, :, 8:].sum(-1) + 0.375).mean(1)
        rel_u, _, _ = t2r.unsupervised_unit_reliability(r_tr, r_te)
        w_f_rel = np.repeat(np.clip(rel_u, 0.05, 1.0), 4)

        # Clean apples-to-apples prep!
        _, mu_eb_b, Sig_eb_b = eb.lda_with_prior(mu_b, sig_b, nt_b, torch.as_tensor(p_tri, device=DEVICE), te_b, 0.8, 0.5, return_all=True)
        _, mu_eb_bq, Sig_eb_bq = eb.lda_with_prior(mu_b, sig_b, nt_b, torch.as_tensor(p_quad, device=DEVICE), te_b, 0.8, 0.5, return_all=True)

        tr_er, te_er = t2s.build_early_reg_u4(data[m], "sqrt", 1500.0)
        mu_er, sig_er, nt_er = eb.prep_mu_sigma(tr_er)
        _, mu_eb_er_t, Sig_eb_er_t = eb.lda_with_prior(mu_er, sig_er, nt_er, torch.as_tensor(p_tri, device=DEVICE), te_er, 0.8, 0.5, return_all=True)
        _, mu_eb_er_q, Sig_eb_er_q = eb.lda_with_prior(mu_er, sig_er, nt_er, torch.as_tensor(p_quad, device=DEVICE), te_er, 0.8, 0.5, return_all=True)

        tr_el, te_el = t2s.build_early_reg_u4(data[m], "log1p", 1500.0)
        mu_el, sig_el, nt_el = eb.prep_mu_sigma(tr_el)
        _, mu_eb_el_q, Sig_eb_el_q = eb.lda_with_prior(mu_el, sig_el, nt_el, torch.as_tensor(p_quad, device=DEVICE), te_el, 0.8, 0.5, return_all=True)

        # Sub-pop EarlyReg
        tr_es = [x - x.mean(-1, keepdims=True) for x in tr_er]
        te_es = te_er - te_er.mean(-1, keepdims=True)
        mu_es, sig_es, nt_es = eb.prep_mu_sigma(tr_es)
        p_qs = torch.as_tensor(p_quad, device=DEVICE)
        p_qs = p_qs - p_qs.mean(1, keepdim=True)
        _, mu_eb_es, Sig_eb_es = eb.lda_with_prior(mu_es, sig_es, nt_es, p_qs, te_es, 0.8, 0.5, return_all=True)

        print(f"\n=== {m.upper()} CLEAN APPLES-TO-APPLES CHECK ===", flush=True)
        sb_da = t2r.unit_weighted_em(mu_eb_b, Sig_eb_b, te_b, p_seed, None, 0.35, 8, 1.8, 0.45, "diag_affine", 1000.0, 0.65, 0.25, False)
        sb_q  = t2r.unit_weighted_em(mu_eb_bq, Sig_eb_bq, te_b, p_seed, None, 0.35, 8, 1.8, 0.45, "diag_affine", 1000.0, 0.65, 0.25, False)
        print(f"  Base-Tri-DA0      : Top1={quick_m(sb_da)[0]:.2%} Top5={quick_m(sb_da)[1]:.2%} MRR={quick_m(sb_da)[2]:.4f}", flush=True)
        print(f"  Base-Quad-DA0     : Top1={quick_m(sb_q)[0]:.2%} Top5={quick_m(sb_q)[1]:.2%} MRR={quick_m(sb_q)[2]:.4f}", flush=True)

        views = [
            ("ER-Tri-DA0",      t2r.unit_weighted_em(mu_eb_er_t, Sig_eb_er_t, te_er, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False)),
            ("ER-Quad-DA0",     t2r.unit_weighted_em(mu_eb_er_q, Sig_eb_er_q, te_er, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False)),
            ("ER-Quad-RelDA0",  t2r.unit_weighted_em(mu_eb_er_q, Sig_eb_er_q, te_er, p_seed, w_f_rel, 0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False)),
            ("ER-Quad-R2E",     t2r.unit_weighted_em(mu_eb_er_q, Sig_eb_er_q, te_er, p_seed, None,    0.35, 8, 1.8, 0.45, "ridge_to_eye", 1000.0, 0.65, 0.25, False)),
            ("ER-Quad-DA1",     t2r.unit_weighted_em(mu_eb_er_q, Sig_eb_er_q, te_er, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, True)),
            ("ER-lg-Quad-DA0",  t2r.unit_weighted_em(mu_eb_el_q, Sig_eb_el_q, te_el, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False)),
            ("ER-sp-Quad-DA0",  t2r.unit_weighted_em(mu_eb_es,   Sig_eb_es,   te_es, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False)),
            ("Base-Quad-R2E",   t2r.unit_weighted_em(mu_eb_bq,   Sig_eb_bq,   te_b,  p_seed, None,    0.35, 8, 1.8, 0.45, "ridge_to_eye", 1000.0, 0.65, 0.25, False)),
        ]
        for nm, sx in views:
            t1, t5, mrr = quick_m(sx)
            print(f"  {nm:18s}: Top1={t1:.2%} Top5={t5:.2%} MRR={mrr:.4f}", flush=True)

        s_er8 = sum(vc.zrow(x) for _, x in views) / len(views)
        print(f"  >>> ER8-NEW avg   : Top1={quick_m(s_er8)[0]:.2%} Top5={quick_m(s_er8)[1]:.2%} MRR={quick_m(s_er8)[2]:.4f}", flush=True)
        print(f"  >>> Old 14v BEST  : Top1={quick_m(s_14v)[0]:.2%} Top5={quick_m(s_14v)[1]:.2%} MRR={quick_m(s_14v)[2]:.4f}", flush=True)
        for w in [0.35, 0.50, 0.65, 1.00]:
            sb = (1.0 - w) * s_14v + w * s_er8
            t1, t5, mrr = quick_m(sb)
            print(f"  >>> blend w={w:.2f}  : Top1={t1:.2%} Top5={t5:.2%} MRR={mrr:.4f}", flush=True)

        # Clean fixed equal-blend of Old 14v + New 8v!
        s_best = 0.50 * s_14v + 0.50 * s_er8
        sims_out[m] = s_best
        np.save(CACHE / f"sim_t2_er22_clean_{m}.npy", s_best)
        np.save(CACHE / f"sim_t2_er8_only_{m}.npy", s_er8)

    # FULL 2,748 Official CUDA OCF comparison (Raw + Sinkhorn(4.0) argmax — ultra fast!)
    _, bf, _ = load_images()
    idx_all = np.arange(N_IMAGES)
    print("\n=== FULL 2,748-IMAGE OFFICIAL CUDA OCF (Task 2 s4, baseline=29.98!) ===", flush=True)
    for label, sd in [
        ("14-VIEW (prev)",     {m: np.load(CACHE / f"sim_t2_rf_14v_{m}.npy") for m in ("mice1", "mice2")}),
        ("ER8-ONLY (NEW!)",    {m: np.load(CACHE / f"sim_t2_er8_only_{m}.npy") for m in ("mice1", "mice2")}),
        ("50/50 14v+ER8",      sims_out),
    ]:
        ocfs_r, ocfs_s, t1s_s = [], [], []
        for m in ("mice1", "mice2"):
            s = sd[m]
            sel_r = np.argmax(s, 1)
            sel_s = np.argmax(vc.sinkhorn_log(vc.zrow(s), beta=4.0, n_iter=80, device=DEVICE), 1)
            or_v = score_images_ocf(bf[sel_r], idx_all)
            os_v = score_images_ocf(bf[sel_s], idx_all)
            ocfs_r.append(or_v); ocfs_s.append(os_v); t1s_s.append((sel_s == idx_all).mean())
        print(f"  {label:18s} | Raw m1={ocfs_r[0]:5.2f} m2={ocfs_r[1]:5.2f} MEAN={np.mean(ocfs_r):5.2f} | SH4 m1={ocfs_s[0]:5.2f} m2={ocfs_s[1]:5.2f} MEAN={np.mean(ocfs_s):5.2f} (T1={np.mean(t1s_s):.1%}, vs 29.98: {np.mean(ocfs_s)-29.98:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
