"""Critical 3-way verification:
  1. Check s3 UnsupEM with Raw Argmax (NOT buggy low-tau CalExpOCF!) + safe damping b=0.30, 0.50
  2. Check Task 2 s4 with calibrated ExpOCF at SHARP tau (5, 7, 10) & exactExpSel -> push past +10 OCF!
  3. Unsupervised sanity check comparing s5 (ACTUAL Kaggle Task 2 test day!) vs s4 vs s3!
  4. Quick check of mice1+mice2 Task 2 s4: can we push Raw Top-1 even higher using ITERATIVE 2-STAGE EM
     (or stronger blend of Dual-Mouse CNN + Ridge + deep_ens + exact s4->s123 optimal weights)?
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, eval_similarity, load_mouse_task2_test_bin
import exp_joint_em_and_ocf as jem
import exp_eb_lda_v2 as eb
import exp_linear_lda_poisson as lin
import exp_task2_plus12 as t2p
import colab_kaggle_submission as cks

CACHE = Path("exp_cache")


def main():
    t0 = time.time()
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE)
    Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)
    M_cal = np.load(CACHE / "ocf_mat_calibrated.npy")

    # 1. Check s3 UnsupEM with RAW ARGMAX (not low-tau CalExpOCF!)
    print("=== 1. HELD-OUT DAY s3 CHECK (train s1,s2,s4 -> test s3, RAW ARGMAX!) ===", flush=True)
    for m in ("mice1", "mice2"):
        feats = [eb.build_ms_feat(data[m][s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        tr_s3 = [lin.zscore_session(feats[s], clip_val=6.0) for s in (0, 1, 3)]
        te_s3 = lin.zscore_unsupervised(feats[2].mean(1), clip_val=6.0)
        mu_e, sig, nt = eb.prep_mu_sigma(tr_s3)
        mp = eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0)
        s_no, mu, Sig = eb.lda_with_prior(mu_e, sig, nt, mp, te_s3, eb_scale=0.8, shrink_cov=0.5, return_all=True)
        t1_no, t5_no, _ = jem.quick_m(s_no)
        print(f"  s3 {m} NoEM              : Top1={t1_no:.1%} Top5={t5_no:.1%}", flush=True)
        for bl, um, ni in [(0.30, 0.15, 5), (0.50, 0.25, 6), (0.65, 0.25, 8)]:
            s_da = jem.joint_em_align(mu, Sig, te_s3, s_no, w_prior=0.0, n_iters=ni, beta_start=1.8, beta_step=0.45, align_type="diag_affine", lam=1000.0, blend=bl, update_mu=um)
            s_ri = jem.joint_em_align(mu, Sig, te_s3, s_no, w_prior=0.0, n_iters=ni, beta_start=1.8, beta_step=0.45, align_type="ridge",       lam=1000.0, blend=bl, update_mu=um)
            t1d, t5d, _ = jem.quick_m(s_da)
            t1r, t5r, _ = jem.quick_m(s_ri)
            print(f"  s3 {m} EM b={bl:.2f} um={um:.2f} : DA Top1={t1d:.1%} Top5={t5d:.1%} | RI Top1={t1r:.1%} Top5={t5r:.1%}", flush=True)

    # 2. Unsupervised confidence comparison: s3 vs s4 vs s5 (ACTUAL Kaggle test set!)
    print("\n=== 2. UNSUPERVISED CONFIDENCE: s3 vs s4 vs s5 (ACTUAL KAGGLE TEST DAY!) ===", flush=True)
    for m in ("mice1", "mice2"):
        feats = [eb.build_ms_feat(data[m][s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        _, raw5 = load_mouse_task2_test_bin(m, bin_ms=5)
        f5 = eb.build_ms_feat(raw5, "ms_40_250_3bin", "sqrt")
        # Compare 3-session -> held-out day vs 4-session -> s5!
        for label, tr_idx, te_raw in [("s3 (3->1)", (0,1,3), feats[2]), ("s4 (3->1)", (0,1,2), feats[3]), ("s5 (4->1)", (0,1,2,3), f5)]:
            tr = [lin.zscore_session(feats[s], clip_val=6.0) for s in tr_idx]
            te = lin.zscore_unsupervised(te_raw.mean(1), clip_val=6.0)
            mu_e, sig, nt = eb.prep_mu_sigma(tr)
            mp = eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0)
            s_no = eb.lda_with_prior(mu_e, sig, nt, mp, te, eb_scale=0.8, shrink_cov=0.5)
            sz = cks.zrow(s_no)
            part = np.partition(sz, -2, axis=1)[:, -2:]
            top1_z = float(part[:, 1].mean())
            margin = float((part[:, 1] - part[:, 0]).mean())
            uniq = len(np.unique(np.argmax(sz, 1)))
            if label.startswith("s5"):
                print(f"  {m} {label}: UNLABELED mean_top1_z={top1_z:.2f}σ margin={margin:.2f}σ unique={uniq}/2748", flush=True)
            else:
                t1, t5, _ = jem.quick_m(sz)
                print(f"  {m} {label}: mean_top1_z={top1_z:.2f}σ margin={margin:.2f}σ unique={uniq}/2748 | TRUE Top1={t1:.1%} Top5={t5:.1%}", flush=True)

    # 3. Sharp-tau CalExpOCF + exact_topk_exp_ocf on Task 2 s4 (sim_t2_multigem_jem)!
    print("\n=== 3. TASK 2 (s4) SHARP-TAU CalExpOCF & exactExpSel (1,000 images) ===", flush=True)
    for nm, fn in [
        ("Raw Argmax",            lambda s: np.argmax(s, 1)),
        ("CalExpOCF(Soft t=5.0)", lambda s: t2p.fast_exp_ocf(s, M_cal, 5.0, False)),
        ("CalExpOCF(Soft t=6.5)", lambda s: t2p.fast_exp_ocf(s, M_cal, 6.5, False)),
        ("CalExpOCF(Soft t=8.0)", lambda s: t2p.fast_exp_ocf(s, M_cal, 8.0, False)),
        ("CalExpOCF(SH b=5.0)",   lambda s: t2p.fast_exp_ocf(s, M_cal, 5.0, True)),
        ("CalExpOCF(SH b=6.5)",   lambda s: t2p.fast_exp_ocf(s, M_cal, 6.5, True)),
        ("exactExpSel(SH4,K16)",  lambda s: t2p.exact_topk_exp_ocf(s, K=16, C_cand=8, tau=4.0, use_sinkhorn=True)),
        ("exactExpSel(SH5,K16)",  lambda s: t2p.exact_topk_exp_ocf(s, K=16, C_cand=8, tau=5.0, use_sinkhorn=True)),
        ("exactExpSel(Sft5,K16)", lambda s: t2p.exact_topk_exp_ocf(s, K=16, C_cand=8, tau=5.0, use_sinkhorn=False)),
    ]:
        ocfs, t1s = [], []
        for m in ("mice1", "mice2"):
            s = np.load(CACHE / f"sim_t2_multigem_jem_{m}.npy")
            r = eval_similarity(s, assign=fn(s), ocf_n=1000)
            ocfs.append(r["ocf"]); t1s.append(r["top1"])
        print(f"  {nm:22s} | mean Top1={np.mean(t1s):5.1%} | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN OCF={np.mean(ocfs):5.2f} (delta={np.mean(ocfs)-29.98:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
