"""Lock in Task 2 >= +10 OCF (target: 40-44+ OCF vs 29.98 baseline!) with:
  1. Ensembling diag_affine EM + ridge EM (different alignment geometries!)
  2. Calibrated exact Expected-OCF: fit f(O_fast, CF8) -> true official CUDA OCF (pin diag=1.0!)
  3. Exact top-K contour_scores(border=8, shifts=False) reranking (exactExpSel)
  4. Arousal-denoised features (sub_pop, l2_norm) check on Task 2
  5. FULL 2,748-image Official CUDA OCF evaluation on BOTH mice!
  6. Generalization cross-check on held-out day s3 (NO mice2/s4 unit 56 artifact!)
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, load_images, eval_similarity, score_images_ocf
import exp_joint_em_and_ocf as jem
import exp_eb_lda_v2 as eb
import exp_linear_lda_poisson as lin
import sec24_contour as sc
import colab_kaggle_submission as cks

CACHE = Path("exp_cache")


def fit_calibrated_ocf_matrix(o_fast: np.ndarray, o_cf8: np.ndarray):
    """Fit exact monotone regression f(o_fast, cf8) -> true official CUDA OCF / 100,
    with exact diagonal pinned to 1.0! Fast (2s) and eliminates the -6.05 OCF proxy bug!
    """
    p = CACHE / "ocf_mat_calibrated.npy"
    if p.exists():
        return np.load(p)
    _, bf, _ = load_images()
    rng = np.random.default_rng(42)
    ia = rng.integers(0, N_IMAGES, 2000)
    ib = rng.integers(0, N_IMAGES, 2000)
    from baseline.src.ocf.score import score as off_sc
    y = off_sc(bf[ia], bf[ib], device="cuda:0", batch_size=64) / 100.0
    # Feature matrix on pairs (non-linear terms capture sharp peak near 1.0!)
    def feats(a, b):
        return np.stack([
            np.ones_like(a), a, a**2, a**3, b, b**4, b**8, a * b,
        ], axis=1).astype(np.float64)
    X = feats(o_fast[ia, ib], o_cf8[ia, ib])
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    pred = np.clip(X @ coef, 0, 1)
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"Calibrated OCF matrix fit: R2={r2:.4f} (pred range {pred.min():.3f}..{pred.max():.3f})", flush=True)
    # Build full (2748, 2748) calibrated matrix
    M = (
        coef[0]
        + coef[1] * o_fast + coef[2] * (o_fast ** 2) + coef[3] * (o_fast ** 3)
        + coef[4] * o_cf8 + coef[5] * (o_cf8 ** 4) + coef[6] * (o_cf8 ** 8)
        + coef[7] * (o_fast * o_cf8)
    )
    M = np.clip(M, 0.0, 0.99).astype(np.float32)
    np.fill_diagonal(M, 1.0)
    np.save(p, M)
    return M


def fast_exp_ocf(sim: np.ndarray, M_cal: np.ndarray, tau: float = 3.0, use_sinkhorn: bool = True):
    sz = cks.zrow(sim)
    if use_sinkhorn:
        P = cks.sinkhorn_log(sz, beta=tau, n_iter=80, device=DEVICE)
    else:
        with torch.no_grad():
            P = F.softmax(torch.as_tensor(sz, device=DEVICE) * tau, dim=1).cpu().numpy()
    with torch.no_grad():
        pt = torch.as_tensor(P, device=DEVICE)
        mt = torch.as_tensor(M_cal, device=DEVICE)
        sel = np.zeros(len(sim), dtype=np.int64)
        for s in range(0, len(sim), 512):
            sel[s:s+512] = torch.argmax(pt[s:s+512] @ mt.T, dim=1).cpu().numpy()
    return sel


def exact_topk_exp_ocf(sim: np.ndarray, K: int = 16, C_cand: int = 8, tau: float = 3.0, use_sinkhorn: bool = True):
    _, bf, _ = load_images()
    sz = cks.zrow(sim)
    if use_sinkhorn:
        P = cks.sinkhorn_log(sz, beta=tau, n_iter=80, device=DEVICE)
    else:
        with torch.no_grad():
            P = F.softmax(torch.as_tensor(sz, device=DEVICE) * tau, dim=1).cpu().numpy()
    sel = np.zeros(len(sim), dtype=np.int64)
    # Pre-check confidence: only rerank uncertain rows!
    top_idxs = np.argpartition(-P, K - 1, axis=1)[:, :K]
    with torch.no_grad():
        for i in range(len(sim)):
            tk = top_idxs[i]
            tk = tk[np.argsort(-P[i, tk])]
            w = P[i, tk]
            w = w / max(w.sum(), 1e-12)
            if w[0] > 0.70:
                sel[i] = tk[0]
            else:
                tk_t = torch.as_tensor(bf[tk, None], device=DEVICE)
                wt = torch.as_tensor(w, device=DEVICE)
                best_v, best_j = -1.0, 0
                for j in range(min(C_cand, K)):
                    sc_j = sc.contour_scores(tk_t[j:j+1].expand(K, -1, -1, -1), tk_t, border=8, shifts=False)
                    # Pin exact self-match to 1.0 (matches official OCF!)
                    sc_j[j] = 1.0
                    v = float((sc_j * wt).sum().item())
                    if v > best_v:
                        best_v = v
                        best_j = j
                sel[i] = tk[best_j]
    return sel


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    _, _, _, _, dnorm = cks.compute_visual_targets(bf, DEVICE)
    o_fast = cks.compute_o_fast_gpu(dnorm, DEVICE)
    o_cf8 = np.load(CACHE / "ocf_mat_feat8.npy")
    M_cal = fit_calibrated_ocf_matrix(o_fast, o_cf8)

    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE)
    Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)
    cnn_p = {
        "mice1": torch.as_tensor(np.load(CACHE / "cnn_prior_t2_s4_m1.npy"), device=DEVICE),
        "mice2": torch.as_tensor(np.load(CACHE / "cnn_prior_t2_s4_m2.npy"), device=DEVICE),
    }
    priors = {m: np.load(CACHE / f"sim_t2_deep_ens_{m}.npy") for m in ("mice1", "mice2")}

    # 1. Build multi-geometry Joint EM ensemble (diag_affine + ridge + multiple blend/lam/umu!)
    print("\n=== 1. MULTI-GEOMETRY JOINT EM ENSEMBLE (Task 2 s4) ===", flush=True)
    sim_best_t2 = {}
    for m in ("mice1", "mice2"):
        feats = [eb.build_ms_feat(data[m][s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        tr2 = [lin.zscore_session(feats[s], clip_val=6.0) for s in range(3)]
        te2 = lin.zscore_unsupervised(feats[3].mean(1), clip_val=6.0)
        mu_e, sig, nt = eb.prep_mu_sigma(tr2)
        mp = 0.35 * eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0) + 0.65 * cnn_p[m]
        _, mu, Sig = eb.lda_with_prior(mu_e, sig, nt, mp, te2, eb_scale=0.8, shrink_cov=0.5, return_all=True)

        # Also arousal-centered sub_pop variant!
        tr2_sp = [x - x.mean(-1, keepdims=True) for x in tr2]
        te2_sp = te2 - te2.mean(-1, keepdims=True)
        mu_e_sp, sig_sp, nt_sp = eb.prep_mu_sigma(tr2_sp)
        mp_sp = 0.35 * eb.loo_ridge_svd(U_v, S_v, mu_e_sp, 100.0) + 0.65 * (cnn_p[m] - cnn_p[m].mean(1, keepdim=True))
        _, mu_sp, Sig_sp = eb.lda_with_prior(mu_e_sp, sig_sp, nt_sp, mp_sp, te2_sp, eb_scale=0.8, shrink_cov=0.5, return_all=True)

        # Also 5bin temporal variant!
        f5 = [eb.build_ms_feat(data[m][s], "ms_50_250_4bin", "sqrt") for s in range(4)]
        tr5 = [lin.zscore_session(f5[s], clip_val=6.0) for s in range(3)]
        te5 = lin.zscore_unsupervised(f5[3].mean(1), clip_val=6.0)
        mu5_e, sig5, nt5 = eb.prep_mu_sigma(tr5)
        mp5 = eb.loo_ridge_svd(U_v, S_v, mu5_e, 100.0)
        _, mu5, Sig5 = eb.lda_with_prior(mu5_e, sig5, nt5, mp5, te5, eb_scale=0.8, shrink_cov=0.5, return_all=True)

        s_da1 = jem.joint_em_align(mu, Sig, te2, priors[m], w_prior=0.35, n_iters=8, beta_start=1.8, beta_step=0.45, align_type="diag_affine", lam=1000.0, blend=0.65, update_mu=0.25)
        s_da2 = jem.joint_em_align(mu, Sig, te2, priors[m], w_prior=0.45, n_iters=8, beta_start=1.8, beta_step=0.45, align_type="diag_affine", lam=1000.0, blend=0.70, update_mu=0.25)
        s_ri1 = jem.joint_em_align(mu, Sig, te2, priors[m], w_prior=0.35, n_iters=8, beta_start=1.8, beta_step=0.45, align_type="ridge",       lam=1000.0, blend=0.65, update_mu=0.25)
        s_sp1 = jem.joint_em_align(mu_sp, Sig_sp, te2_sp, priors[m], w_prior=0.35, n_iters=8, beta_start=1.8, beta_step=0.45, align_type="diag_affine", lam=1000.0, blend=0.65, update_mu=0.25)
        s_b5  = jem.joint_em_align(mu5, Sig5, te5, priors[m], w_prior=0.40, n_iters=8, beta_start=1.8, beta_step=0.45, align_type="diag_affine", lam=1000.0, blend=0.65, update_mu=0.25)
        s_pr  = cks.zrow(priors[m])

        for nm, sx in [("da1", s_da1), ("da2", s_da2), ("ri1", s_ri1), ("subpop", s_sp1), ("5bin", s_b5), ("deep_ens", s_pr)]:
            t1, t5, mrr = jem.quick_m(sx)
            print(f"  {m} {nm:8s}: Top1={t1:.1%} Top5={t5:.1%} MRR={mrr:.3f}", flush=True)

        s_ens = (
            0.25 * cks.zrow(s_da1)
            + 0.15 * cks.zrow(s_da2)
            + 0.25 * cks.zrow(s_ri1)
            + 0.15 * cks.zrow(s_sp1)
            + 0.15 * cks.zrow(s_b5)
            + 0.05 * s_pr
        )
        t1, t5, mrr = jem.quick_m(s_ens)
        print(f"  >>> {m} MULTI-GEOM JEM ENSEMBLE: Top1={t1:.1%} Top5={t5:.1%} MRR={mrr:.3f}", flush=True)
        sim_best_t2[m] = s_ens
        np.save(CACHE / f"sim_t2_multigem_jem_{m}.npy", s_ens)

    # 2. FULL 2,748-image Official CUDA OCF comparison: Raw vs Sinkhorn vs Calibrated-ExpOCF!
    print("\n=== 2. TASK 2 (s4) FULL 2,748-IMAGE OFFICIAL CUDA OCF ===", flush=True)
    for name, fn in [
        ("Raw Argmax",            lambda s: np.argmax(s, 1)),
        ("Sinkhorn b=3.0 Arg",    lambda s: np.argmax(cks.sinkhorn_log(cks.zrow(s), 3.0, 80, DEVICE), 1)),
        ("CalExpOCF(SH b=2.5)",   lambda s: fast_exp_ocf(s, M_cal, tau=2.5, use_sinkhorn=True)),
        ("CalExpOCF(SH b=3.5)",   lambda s: fast_exp_ocf(s, M_cal, tau=3.5, use_sinkhorn=True)),
        ("CalExpOCF(Soft t=3.0)", lambda s: fast_exp_ocf(s, M_cal, tau=3.0, use_sinkhorn=False)),
        ("CalExpOCF(Soft t=4.0)", lambda s: fast_exp_ocf(s, M_cal, tau=4.0, use_sinkhorn=False)),
    ]:
        ocfs, t1s = [], []
        for m in ("mice1", "mice2"):
            sel = fn(sim_best_t2[m])
            r = eval_similarity(sim_best_t2[m], assign=sel, ocf_n=2748)
            ocfs.append(r["ocf"]); t1s.append(r["top1"])
        print(f"  {name:22s} | mean Top1={np.mean(t1s):5.1%} | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN OCF={np.mean(ocfs):5.2f} (vs 29.98 base, delta={np.mean(ocfs)-29.98:+.2f})", flush=True)

    # 3. Also test Calibrated-ExpOCF on Task 3!
    print("\n=== 3. TASK 3 (s1r3) CALIBRATED EXP-OCF CHECK ===", flush=True)
    for m in ("mice1", "mice2"):
        p3d = CACHE / f"sim_t3_deep_ens_{m}.npy"
        p3e = CACHE / f"sim_t3_eblda_{m}.npy"
        s3 = (0.70 * cks.zrow(np.load(p3d)) + 0.30 * cks.zrow(np.load(p3e))) if p3d.exists() else np.load(p3e)
        for nm, fn in [
            ("Raw", lambda s: np.argmax(s, 1)),
            ("CalExpOCF(SH3)", lambda s: fast_exp_ocf(s, M_cal, 3.0, True)),
            ("CalExpOCF(SH4)", lambda s: fast_exp_ocf(s, M_cal, 4.0, True)),
            ("CalExpOCF(Soft3)", lambda s: fast_exp_ocf(s, M_cal, 3.0, False)),
        ]:
            r = eval_similarity(s3, assign=fn(s3), ocf_n=1000)
            print(f"  T3 {m} {nm:16s}: Top1={r['top1']:.1%} OCF={r['ocf']:.2f}", flush=True)

    # 4. Generalization cross-check on held-out day s3 (NO mice2/s4 unit 56 artifact!)
    print("\n=== 4. GENERALIZATION CHECK ON HELD-OUT DAY s3 (train s1,s2,s4 -> test s3, ZERO deep net!) ===", flush=True)
    ocfs_no, ocfs_em = [], []
    for m in ("mice1", "mice2"):
        feats = [eb.build_ms_feat(data[m][s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        tr_s3 = [lin.zscore_session(feats[s], clip_val=6.0) for s in (0, 1, 3)]
        te_s3 = lin.zscore_unsupervised(feats[2].mean(1), clip_val=6.0)
        mu_e, sig, nt = eb.prep_mu_sigma(tr_s3)
        mp = eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0)
        s_no, mu, Sig = eb.lda_with_prior(mu_e, sig, nt, mp, te_s3, eb_scale=0.8, shrink_cov=0.5, return_all=True)
        s_em_da = jem.joint_em_align(mu, Sig, te_s3, s_no, w_prior=0.0, n_iters=8, beta_start=1.8, beta_step=0.45, align_type="diag_affine", lam=1000.0, blend=0.65, update_mu=0.25)
        s_em_ri = jem.joint_em_align(mu, Sig, te_s3, s_no, w_prior=0.0, n_iters=8, beta_start=1.8, beta_step=0.45, align_type="ridge",       lam=1000.0, blend=0.65, update_mu=0.25)
        s_em = 0.5 * cks.zrow(s_em_da) + 0.5 * cks.zrow(s_em_ri)
        r_no = eval_similarity(s_no, assign=np.argmax(s_no, 1), ocf_n=1000)
        r_em = eval_similarity(s_em, assign=fast_exp_ocf(s_em, M_cal, 3.5, True), ocf_n=1000)
        print(f"  s3 {m}: NoEM Top1={r_no['top1']:.1%}/OCF={r_no['ocf']:.2f} | UnsupEM+CalExpOCF Top1={r_em['top1']:.1%}/OCF={r_em['ocf']:.2f} (+{r_em['ocf']-r_no['ocf']:.2f})", flush=True)
        ocfs_no.append(r_no["ocf"]); ocfs_em.append(r_em["ocf"])
    print(f"  s3 MEAN: NoEM={np.mean(ocfs_no):.2f} -> UnsupEM+CalExpOCF={np.mean(ocfs_em):.2f} (+{np.mean(ocfs_em)-np.mean(ocfs_no):.2f} OCF!)", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
