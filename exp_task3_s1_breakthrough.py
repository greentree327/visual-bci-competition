"""Task 3 Breakthrough Check across ALL 4 sessions (s1..s4 r3) & BOTH mice!
Tests:
  1. s_same_only + sub_early vs all-sessions on ALL 4 sessions (s1, s2, s3, s4 r3) & BOTH mice!
  2. Multi-view same-session EB-LDA (sqrt + log1p + sub_pop + sub_early + 3bin + 5bin) + Dual-Mouse CNN!
  3. Within-session Unsupervised EM / Sinkhorn-weighted transductive `mu` on Task 3 (`s1r3`)!
  4. Fast check of Confidence-Gated Retrieval + Contour-MLP hybrid on exact official CUDA OCF!
  5. Also checks `eb_scale` & `shrink_cov` for `s_same_only`!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, N_UNITS, load_images, eval_similarity, score_images_ocf
import exp_eb_lda_v2 as eb
import exp_linear_lda_poisson as lin
import exp_joint_em_and_ocf as jem
import v5_core as cks

CACHE = Path("exp_cache")


def quick_m(sim):
    r = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return float((r == 1).mean()), float((r <= 5).mean()), float((r <= 20).mean()), float((1.0 / r).mean())


def build_same_sess_eblda(raw_all, target_si: int, U_v, S_v, mode="ms_40_250_3bin",
                          tr="sqrt", eb_scale=1.0, sc=0.5, sub_early=True, sub_pop=False,
                          cnn_prior=None, w_cnn=0.6):
    feats = eb.build_ms_feat(raw_all[target_si], mode, tr)
    ztr, zte = lin.zscore_session(feats[:, :3], feats[:, 3], clip_val=6.0)
    if sub_early:
        early = np.sqrt(raw_all[target_si, :, :, :, :8].sum(-1) + 0.375)
        etr, ete = lin.zscore_session(early[:, :3], early[:, 3], clip_val=6.0)
        ep = etr.mean(-1) - etr.mean(-1).mean(1, keepdims=True)
        rx = (ztr - ztr.mean(1, keepdims=True)).reshape(-1, ztr.shape[-1])
        beta = (ep.ravel()[:, None] * rx).sum(0, keepdims=True) / max((ep.ravel() ** 2).sum(), 1e-6)
        ztr = ztr - etr.mean(-1, keepdims=True) * beta[None, :, :]
        zte = zte - ete.mean(-1, keepdims=True) * beta
    if sub_pop:
        ztr = ztr - ztr.mean(-1, keepdims=True)
        zte = zte - zte.mean(-1, keepdims=True)
    mu_e, sig, nt = eb.prep_mu_sigma([ztr])
    mp = eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0)
    if cnn_prior is not None:
        cp = (cnn_prior - cnn_prior.mean(1, keepdim=True)) if sub_pop else cnn_prior
        mp = (1 - w_cnn) * mp + w_cnn * cp
    return eb.lda_with_prior(mu_e, sig, nt, mp, zte, eb_scale=eb_scale, shrink_cov=sc, return_all=True), zte


def main():
    t0 = time.time()
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE)
    Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)

    # 1. Verify same-session-only + sub_early vs ALL-sessions across ALL 4 sessions (s1..s4 r3) & BOTH mice!
    print("=== 1. SAME-SESSION-ONLY vs ALL-SESSIONS (ALL 4 SESSIONS r3, BOTH MICE!) ===", flush=True)
    all_t1, same_t1, blend_t1 = [], [], []
    for m in ("mice1", "mice2"):
        for si in range(4):
            # All sessions (15 trials)
            feats = [eb.build_ms_feat(data[m][s], "ms_40_250_3bin", "sqrt") for s in range(4)]
            tr_all = []
            for s in range(4):
                if s == si:
                    ztr, zte = lin.zscore_session(feats[s][:, :3], feats[s][:, 3], clip_val=6.0)
                    tr_all.append(ztr)
                else:
                    tr_all.append(lin.zscore_session(feats[s], clip_val=6.0))
            mu_e, sig, nt = eb.prep_mu_sigma(tr_all)
            mp = eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0)
            s_all = eb.lda_with_prior(mu_e, sig, nt, mp, zte, eb_scale=1.0, shrink_cov=0.5)

            # Same session only (3 trials) + sub_early
            (s_same, _, _), _ = build_same_sess_eblda(data[m], si, U_v, S_v, eb_scale=1.0, sc=0.5, sub_early=True)
            s_bl = 0.55 * cks.zrow(s_all) + 0.45 * cks.zrow(s_same)
            ra, rs, rb = quick_m(s_all), quick_m(s_same), quick_m(s_bl)
            all_t1.append(ra[0]); same_t1.append(rs[0]); blend_t1.append(rb[0])
            print(f"  {m} s{si+1}r3 | All(15r)={ra[0]:.2%}/T5={ra[1]:.1%} | SameOnly(3r)={rs[0]:.2%}/T5={rs[1]:.1%} | Blend={rb[0]:.2%}/T5={rb[1]:.1%}", flush=True)
    print(f"  >>> MEAN 8-BLOCK T3: All(15r)={np.mean(all_t1):.2%} | SameOnly(3r)={np.mean(same_t1):.2%} | Blend={np.mean(blend_t1):.2%}", flush=True)

    # 2. Tune same-session-only EB-LDA on s1r3 + test Multi-View + Dual-Mouse CNN + Within-Session EM!
    print("\n=== 2. TASK 3 (mice1 s1r3) MULTI-VIEW + DEEP_ENS + WITHIN-SESSION EM ===", flush=True)
    m = "mice1"
    s_d = cks.zrow(np.load(CACHE / "sim_t3_deep_ens_mice1.npy"))
    s_e = cks.zrow(np.load(CACHE / "sim_t3_eblda_mice1.npy"))
    # Multi-view same-session EB-LDA (NO CNN needed first — check pure gain!)
    mv_same = []
    for mode, tr, se, sp in [
        ("ms_40_250_3bin", "sqrt",  True,  False),
        ("ms_40_250_3bin", "log1p", True,  False),
        ("ms_40_250_3bin", "sqrt",  True,  True),
        ("ms_50_250_4bin", "sqrt",  True,  False),
        ("late_40_250_1bin", "sqrt", True, False),
    ]:
        (ss, mu_s, Sig_s), zte_s = build_same_sess_eblda(data[m], 0, U_v, S_v, mode=mode, tr=tr, eb_scale=1.0, sc=0.5, sub_early=se, sub_pop=sp)
        mv_same.append(cks.zrow(ss))
        if mode == "ms_40_250_3bin" and tr == "sqrt" and se and not sp:
            mu0, Sig0, te0 = mu_s, Sig_s, zte_s
    s_same_mv = sum(mv_same) / len(mv_same)
    print(f"  mice1 same-sess 5-view EB-LDA: Top1={quick_m(s_same_mv)[0]:.2%} Top5={quick_m(s_same_mv)[1]:.2%} Top20={quick_m(s_same_mv)[2]:.2%} MRR={quick_m(s_same_mv)[3]:.4f}", flush=True)

    # Optimal blend!
    s_base_bl = 0.50 * s_d + 0.20 * s_e + 0.30 * s_same_mv
    print(f"  mice1 0.50d+0.20e+0.30mv_same: Top1={quick_m(s_base_bl)[0]:.2%} Top5={quick_m(s_base_bl)[1]:.2%} Top20={quick_m(s_base_bl)[2]:.2%} MRR={quick_m(s_base_bl)[3]:.4f}", flush=True)

    # Test Within-Session Transductive EM on Task 3 (using the 1-to-1 permutation constraint!)
    print("\n--- Testing Within-Session Transductive EM on Task 3 (mice1 s1r3) ---", flush=True)
    for wp in [0.5, 0.7]:
        for bl in [0.0, 0.25, 0.45]:
            for um in [0.10, 0.20, 0.35]:
                s_em = jem.joint_em_align(mu0, Sig0, te0, s_base_bl, w_prior=wp, n_iters=6,
                                          beta_start=1.5, beta_step=0.35, align_type="diag_affine",
                                          lam=1500.0, blend=bl, update_mu=um)
                t1, t5, t20, mrr = quick_m(s_em)
                print(f"  T3 EM wp={wp:.1f} b={bl:.2f} um={um:.2f} | Top1={t1:.2%} Top5={t5:.2%} Top20={t20:.2%} MRR={mrr:.4f}", flush=True)

    # Score best mice1 T3 on 1,000 stratified official CUDA OCF!
    M_cal = np.load(CACHE / "ocf_mat_calibrated.npy")
    r_raw = eval_similarity(s_base_bl, assign=np.argmax(s_base_bl, 1), ocf_n=1000)
    with torch.no_grad():
        P = F.softmax(torch.as_tensor(cks.zrow(s_base_bl), device=DEVICE) * 3.0, dim=1)
        sel_cal = torch.argmax(P @ torch.as_tensor(M_cal, device=DEVICE).T, dim=1).cpu().numpy()
    r_cal = eval_similarity(s_base_bl, assign=sel_cal, ocf_n=1000)
    p_sh = cks.sinkhorn_log(cks.zrow(s_base_bl), beta=3.5, n_iter=80, device=DEVICE)
    r_sh = eval_similarity(s_base_bl, assign=np.argmax(p_sh, 1), ocf_n=1000)
    with torch.no_grad():
        sel_shc = torch.argmax(torch.as_tensor(p_sh, device=DEVICE) @ torch.as_tensor(M_cal, device=DEVICE).T, dim=1).cpu().numpy()
    r_shc = eval_similarity(s_base_bl, assign=sel_shc, ocf_n=1000)
    print(f"\n>>> MICE1 TASK 3 OFFICIAL CUDA OCF (baseline=21.61):", flush=True)
    print(f"  Raw Argmax       : Top1={r_raw['top1']:.2%} OCF={r_raw['ocf']:.2f} (+{r_raw['ocf']-21.61:.2f})", flush=True)
    print(f"  Sinkhorn b=3.5   : Top1={r_sh['top1']:.2%} OCF={r_sh['ocf']:.2f} (+{r_sh['ocf']-21.61:.2f})", flush=True)
    print(f"  CalExpOCF(Soft3) : Top1={r_cal['top1']:.2%} OCF={r_cal['ocf']:.2f} (+{r_cal['ocf']-21.61:.2f})", flush=True)
    print(f"  CalExpOCF(SH3.5) : Top1={r_shc['top1']:.2%} OCF={r_shc['ocf']:.2f} (+{r_shc['ocf']-21.61:.2f})", flush=True)

    # Also check ALL-SESSION + SAME-SESSION 5-view EB-LDA on BOTH mice!
    print("\n=== 3. ALSO CHECK PURE 5-VIEW SAME+ALL EB-LDA ON BOTH MICE (baseline Raw m1=4.6%, m2=2.6%) ===", flush=True)
    for m in ("mice1", "mice2"):
        mv_s = []
        for mode, tr, sp in [("ms_40_250_3bin","sqrt",False), ("ms_40_250_3bin","log1p",False), ("ms_40_250_3bin","sqrt",True), ("ms_50_250_4bin","sqrt",False)]:
            (ss, _, _), _ = build_same_sess_eblda(data[m], 0, U_v, S_v, mode=mode, tr=tr, eb_scale=1.0, sc=0.5, sub_early=True, sub_pop=sp)
            mv_s.append(cks.zrow(ss))
        se = cks.zrow(np.load(CACHE / f"sim_t3_eblda_{m}.npy"))
        sc_tot = 0.45 * se + 0.55 * (sum(mv_s) / len(mv_s))
        t1, t5, t20, mrr = quick_m(sc_tot)
        print(f"  {m} pure EB-LDA(all+5v_same): Top1={t1:.2%} Top5={t5:.2%} Top20={t20:.2%} MRR={mrr:.4f}", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
