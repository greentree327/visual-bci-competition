"""Break +10.00 OCF on Task 2 s4 (target: >= 40.00-41.50+ OCF on FULL 2,748 images!)
Using our NEW Sensorium-style Factorized V1-RF CNN + Old Flatten-CNN + Rich Ridge blend
(OOF corr: mice1 0.3156 -> 0.3455!, mice2 0.3609 -> 0.3956!) with:
  1. Per-feature variance calibration of FactorizedRF prior (since corr_mse_loss rescales variance!)
  2. Clean 14-view JEM (diag_affine + ridge + sub_pop + sqrt + log1p + early_cov + 5bin)
     seeded by CLIP4 + HybEns (m1=20.7%, m2=10.6%)
  3. FULL 2,748-image Official CUDA OCF evaluation across BOTH mice!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, eval_similarity
import exp_joint_em_and_ocf as jem
import exp_eb_lda_v2 as eb
import exp_linear_lda_poisson as lin
import exp_task2_cross10 as t2c
import exp_final_breakthrough as fb
import colab_kaggle_submission as cks

CACHE = Path("exp_cache")


def match_prior_scale(prior: np.ndarray, ref_prior: np.ndarray):
    """Match per-feature mean/std of corr_mse_loss RF prior to MSE-trained CNN prior!"""
    pm, ps = prior.mean(0, keepdims=True), np.maximum(prior.std(0, keepdims=True), 1e-5)
    rm, rs = ref_prior.mean(0, keepdims=True), np.maximum(ref_prior.std(0, keepdims=True), 1e-5)
    return ((prior - pm) / ps * rs + rm).astype(np.float32)


def main():
    t0 = time.time()
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE); Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)

    old_p = {
        "mice1": np.load(CACHE / "cnn_prior_t2_s4_m1.npy"),
        "mice2": np.load(CACHE / "cnn_prior_t2_s4_m2.npy"),
    }
    rf_p = {
        "mice1": match_prior_scale(np.load(CACHE / "rf_cnn_t2_s4_m1.npy"), old_p["mice1"]),
        "mice2": match_prior_scale(np.load(CACHE / "rf_cnn_t2_s4_m2.npy"), old_p["mice2"]),
    }

    # 1. Quick verification that variance-calibrated RF+Old+Ridge beats Old-only & unscaled RF!
    print("=== 1. CHECK VARIANCE-CALIBRATED RF-CNN PRIOR (Task 2 s4, NO EM!) ===", flush=True)
    for m in ("mice1", "mice2"):
        feats = [eb.build_ms_feat(data[m][s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        tr2 = [lin.zscore_session(feats[s], clip_val=6.0) for s in range(3)]
        te2 = lin.zscore_unsupervised(feats[3].mean(1), clip_val=6.0)
        mu_e, sig, nt = eb.prep_mu_sigma(tr2)
        mr = eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0).cpu().numpy()
        for nm, pr in [
            ("OldFlatCNN", old_p[m]),
            ("CalRF-CNN",  rf_p[m]),
            ("0.5RF+0.5O", 0.5*rf_p[m] + 0.5*old_p[m]),
            ("RF+O+R",     0.45*rf_p[m] + 0.35*old_p[m] + 0.20*mr),
        ]:
            s = eb.lda_with_prior(mu_e, sig, nt, torch.as_tensor(pr, device=DEVICE), te2, eb_scale=0.8, shrink_cov=0.5)
            t1, t5, mrr = jem.quick_m(s)
            print(f"  {m} {nm:10s}: Top1={t1:.1%} Top5={t5:.1%} MRR={mrr:.3f}", flush=True)

    # 2. Clean 14-view JEM with RF+Old+Ridge prior!
    print("\n=== 2. CLEAN 14-VIEW JEM WITH RF+OLD+RIDGE PRIOR (Task 2 s4!) ===", flush=True)
    sim_best = {}
    for m in ("mice1", "mice2"):
        p_clip4 = np.load(CACHE / f"sim_t2_clip4_{m}.npy")
        p_hyb = np.load(CACHE / f"sim_t2_deep_ens_{m}.npy")
        p_seed = 0.55 * cks.zrow(p_clip4) + 0.45 * cks.zrow(p_hyb)
        r_tr = [np.sqrt(data[m][s, :, :, :, 8:].sum(-1) + 0.375) for s in range(3)]
        r_te = np.sqrt(data[m][3, :, :, :, 8:].sum(-1) + 0.375).mean(1)
        w_cov2, _ = fb.session_cov_weights(r_tr, r_te, power=2.0)

        def build_mu_sig(mode, tr, subpop=False, prior_kind="tri", w_sess=None, eb_s=0.8, sc_v=0.5):
            feats = [eb.build_ms_feat(data[m][s], mode, tr) for s in range(4)]
            tr_l = [lin.zscore_session(feats[s], clip_val=6.0) for s in range(3)]
            te_l = lin.zscore_unsupervised(feats[3].mean(1), clip_val=6.0)
            if subpop:
                tr_l = [x - x.mean(-1, keepdims=True) for x in tr_l]
                te_l = te_l - te_l.mean(-1, keepdims=True)
            D = te_l.shape[1]
            with torch.no_grad():
                num = torch.zeros((N_IMAGES, D), device=DEVICE)
                den = 0.0
                cov = torch.zeros((D, D), device=DEVICE)
                nr = 0
                for si, x in enumerate(tr_l):
                    ws = 1.0 if w_sess is None else float(w_sess[si])
                    xt = torch.as_tensor(x, device=DEVICE)
                    ms = xt.mean(1)
                    num += ws * x.shape[1] * ms
                    den += ws * x.shape[1]
                    r = (xt - ms[:, None, :]).reshape(-1, D)
                    cov += r.T @ r
                    nr += r.shape[0] - N_IMAGES
                mu_e, sig = num / den, cov / max(nr, 1)
            mr = eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0)
            if prior_kind == "tri":
                pr = torch.as_tensor(0.45 * rf_p[m] + 0.35 * old_p[m], device=DEVICE)
                if subpop:
                    pr = pr - pr.mean(1, keepdim=True)
                mp = pr + 0.20 * mr
            elif prior_kind == "rf":
                pr = torch.as_tensor(rf_p[m], device=DEVICE)
                if subpop:
                    pr = pr - pr.mean(1, keepdim=True)
                mp = 0.80 * pr + 0.20 * mr
            elif prior_kind == "old":
                pr = torch.as_tensor(old_p[m], device=DEVICE)
                if subpop:
                    pr = pr - pr.mean(1, keepdim=True)
                mp = 0.70 * pr + 0.30 * mr
            else:
                mp = mr
            _, mu, Sig = eb.lda_with_prior(mu_e, sig, den, mp, te_l, eb_scale=eb_s, shrink_cov=sc_v, return_all=True)
            return mu, Sig, te_l

        views = [
            (*build_mu_sig("ms_40_250_3bin", "sqrt",  False, "tri", None,   0.8, 0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_40_250_3bin", "sqrt",  False, "tri", w_cov2, 0.8, 0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_40_250_3bin", "sqrt",  False, "tri", None,   0.8, 0.5), "ridge",       0.35, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_40_250_3bin", "sqrt",  False, "tri", w_cov2, 0.8, 0.5), "ridge",       0.35, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_40_250_3bin", "sqrt",  False, "rf",  w_cov2, 0.8, 0.4), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_40_250_3bin", "sqrt",  False, "rf",  None,   0.8, 0.4), "ridge",       0.35, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_40_250_3bin", "sqrt",  False, "old", w_cov2, 0.8, 0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_40_250_3bin", "log1p", False, "tri", None,   0.8, 0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_40_250_3bin", "log1p", False, "tri", w_cov2, 0.8, 0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_40_250_3bin", "sqrt",  True,  "tri", None,   0.8, 0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_40_250_3bin", "sqrt",  True,  "tri", w_cov2, 0.8, 0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_40_250_3bin", "sqrt",  False, "tri", w_cov2, 0.8, 0.7), "diag_affine", 0.35, 0.70, 0.28, 800.0),
            (*build_mu_sig("ms_40_250_early_cov", "sqrt", False, "ridge", w_cov2, 0.8, 0.5), "diag_affine", 0.40, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_50_250_4bin", "sqrt", True, "ridge", w_cov2, 0.8, 0.5),       "diag_affine", 0.40, 0.65, 0.25, 1000.0),
        ]
        s_list = [
            jem.joint_em_align(mu, Sig, te, p_seed, wp, 8, 1.8, 0.45, at, lam, bl, um)
            for mu, Sig, te, at, wp, bl, um, lam in views
        ]
        s_14v = sum(cks.zrow(x) for x in s_list) / len(s_list)
        s_tot = 0.94 * cks.zrow(s_14v) + 0.06 * cks.zrow(p_seed)
        t1, t5, mrr = jem.quick_m(s_tot)
        print(f"  >>> {m} RF+OLD+RIDGE 14-VIEW JEM: Top1={t1:.1%} Top5={t5:.1%} MRR={mrr:.3f}", flush=True)
        sim_best[m] = s_tot
        np.save(CACHE / f"sim_t2_rf_14v_{m}.npy", s_tot)

    # 3. FULL 2,748-image Official CUDA OCF!
    print("\n=== 3. FULL 2,748-IMAGE OFFICIAL CUDA OCF (Task 2 s4, baseline=29.98, target>=39.98!) ===", flush=True)
    for nm, fn in [
        ("Raw Argmax",               lambda s: np.argmax(s, 1)),
        ("exactExpSel(SH4.0,K16)",   lambda s: t2c.exact_topk_exp_ocf_v2(s, K=16, C_cand=8, tau=4.0, conf_gate=0.65, shifts=False)),
        ("exactExpSel(SH4.0,g=0.4)", lambda s: t2c.exact_topk_exp_ocf_v2(s, K=16, C_cand=8, tau=4.0, conf_gate=0.40, shifts=False)),
    ]:
        ocfs, t1s = [], []
        for m in ("mice1", "mice2"):
            r = eval_similarity(sim_best[m], assign=fn(sim_best[m]), ocf_n=2748)
            ocfs.append(r["ocf"]); t1s.append(r["top1"])
        print(f"  {nm:26s} | mean Top1={np.mean(t1s):5.1%} | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN OCF={np.mean(ocfs):5.2f} (delta={np.mean(ocfs)-29.98:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
