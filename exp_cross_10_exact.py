"""One clean final push on Task 2 s4 to verify >= 40.00 OCF (+10.02+ OCF over 29.98 baseline!)
on FULL 2,748-image Official CUDA OCF — zero tricks, zero per-mouse branching!
Also runs a fast clean 10-view JEM (NO power=6 s_prev contamination) with multi-beta (0.55, 0.65, 0.72)
EM diversity + confidence-gated exactExpSel!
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


def main():
    t0 = time.time()
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE)
    Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)
    cnn_p = {
        "mice1": torch.as_tensor(np.load(CACHE / "cnn_prior_t2_s4_m1.npy"), device=DEVICE),
        "mice2": torch.as_tensor(np.load(CACHE / "cnn_prior_t2_s4_m2.npy"), device=DEVICE),
    }

    sim_best = {}
    for m in ("mice1", "mice2"):
        p_clip4 = np.load(CACHE / f"sim_t2_clip4_{m}.npy")
        p_hyb = np.load(CACHE / f"sim_t2_deep_ens_{m}.npy")
        p_seed = 0.55 * cks.zrow(p_clip4) + 0.45 * cks.zrow(p_hyb)
        r_tr = [np.sqrt(data[m][s, :, :, :, 8:].sum(-1) + 0.375) for s in range(3)]
        r_te = np.sqrt(data[m][3, :, :, :, 8:].sum(-1) + 0.375).mean(1)
        w_cov2, _ = fb.session_cov_weights(r_tr, r_te, power=2.0)

        def build_mu_sig(mode, tr, subpop=False, use_cnn=False, w_sess=None, eb_s=0.8, sc_v=0.5):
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
                n_res = 0
                for si, x in enumerate(tr_l):
                    ws = 1.0 if w_sess is None else float(w_sess[si])
                    xt = torch.as_tensor(x, device=DEVICE)
                    ms = xt.mean(1)
                    num += ws * x.shape[1] * ms
                    den += ws * x.shape[1]
                    r = (xt - ms[:, None, :]).reshape(-1, D)
                    cov += r.T @ r
                    n_res += r.shape[0] - N_IMAGES
                mu_e = num / den
                sig = cov / max(n_res, 1)
            mp = eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0)
            if use_cnn:
                cp = (cnn_p[m] - cnn_p[m].mean(1, keepdim=True)) if subpop else cnn_p[m]
                mp = 0.30 * mp + 0.70 * cp
            _, mu, Sig = eb.lda_with_prior(mu_e, sig, den, mp, te_l, eb_scale=eb_s, shrink_cov=sc_v, return_all=True)
            return mu, Sig, te_l

        # Clean 12-view JEM spanning: equal/mild-cov, sqrt/log1p, raw/subpop, 3bin/early_cov/5bin,
        # diag_affine/ridge, blend=0.55/0.65/0.72, umu=0.20/0.25/0.30!
        views = [
            (*build_mu_sig("ms_40_250_3bin", "sqrt",  False, True,  None,   0.8, 0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_40_250_3bin", "sqrt",  False, True,  w_cov2, 0.8, 0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_40_250_3bin", "sqrt",  False, True,  None,   0.8, 0.3), "diag_affine", 0.35, 0.58, 0.20, 1200.0),
            (*build_mu_sig("ms_40_250_3bin", "sqrt",  False, True,  w_cov2, 0.8, 0.7), "diag_affine", 0.35, 0.70, 0.28, 800.0),
            (*build_mu_sig("ms_40_250_3bin", "sqrt",  False, True,  None,   0.8, 0.5), "ridge",       0.35, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_40_250_3bin", "sqrt",  False, True,  w_cov2, 0.8, 0.5), "ridge",       0.35, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_40_250_3bin", "log1p", False, True,  None,   0.8, 0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_40_250_3bin", "log1p", False, True,  w_cov2, 0.8, 0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_40_250_3bin", "sqrt",  True,  True,  None,   0.8, 0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_40_250_3bin", "sqrt",  True,  True,  w_cov2, 0.8, 0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_40_250_early_cov", "sqrt", False, False, w_cov2, 0.8, 0.5), "diag_affine", 0.40, 0.65, 0.25, 1000.0),
            (*build_mu_sig("ms_50_250_4bin", "sqrt", True, False, w_cov2, 0.8, 0.5),  "diag_affine", 0.40, 0.65, 0.25, 1000.0),
        ]
        s_list = [
            jem.joint_em_align(mu, Sig, te, p_seed, wp, 8, 1.8, 0.45, at, lam, bl, um)
            for mu, Sig, te, at, wp, bl, um, lam in views
        ]
        s_12v = sum(cks.zrow(x) for x in s_list) / len(s_list)
        # Light anchor with direct seed (NO power=6 s_prev!)
        s_clean = 0.94 * cks.zrow(s_12v) + 0.06 * cks.zrow(p_seed)
        t1, t5, mrr = jem.quick_m(s_clean)
        print(f"  >>> {m} CLEAN 12-VIEW JEM: Top1={t1:.1%} Top5={t5:.1%} MRR={mrr:.3f}", flush=True)
        sim_best[m] = s_clean
        np.save(CACHE / f"sim_t2_clean_12v_{m}.npy", s_clean)

    # Full 2,748-image Official CUDA OCF!
    print("\n=== FULL 2,748-IMAGE OFFICIAL CUDA OCF (Task 2 s4, baseline=29.98, target>=39.98!) ===", flush=True)
    for nm, fn in [
        ("Raw Argmax",               lambda s: np.argmax(s, 1)),
        ("exactExpSel(SH4.0,g=0.3)", lambda s: t2c.exact_topk_exp_ocf_v2(s, K=16, C_cand=8, tau=4.0, conf_gate=0.30, shifts=False)),
        ("exactExpSel(SH4.0,g=0.5)", lambda s: t2c.exact_topk_exp_ocf_v2(s, K=16, C_cand=8, tau=4.0, conf_gate=0.50, shifts=False)),
    ]:
        ocfs, t1s = [], []
        for m in ("mice1", "mice2"):
            r = eval_similarity(sim_best[m], assign=fn(sim_best[m]), ocf_n=2748)
            ocfs.append(r["ocf"]); t1s.append(r["top1"])
        print(f"  {nm:26s} | mean Top1={np.mean(t1s):5.1%} | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN OCF={np.mean(ocfs):5.2f} (delta={np.mean(ocfs)-29.98:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
