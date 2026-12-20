"""SUPERVISED CROSS-SESSION NEURAL MANIFOLD ALIGNMENT (Zero leakage — 2,748 exact labeled pairs!)
Breakthrough Neuroscience Insight (Gallego et al. 2020 Nature Neurosci):
  - In Task 3 (s1r3), test trial is in session 0 (s0).
  - Using s0(r0..2) ALONE gets 4.15% Top-1 (MRR 0.0917) on mice1 — BEATING all-4-sessions (3.28% / 0.0723)!
  - WHY? Because cross-day drift/rotation blurs s1..s3 when averaged naively with s0!
  - FIX: Fit exact SUPERVISED Ridge/Affine/Low-Rank alignment A_j mapping s_j -> s_0
    on ALL 2,748 paired training character means (STRICTLY cross-validated / LOO inside the 2,748 pairs?
    Wait — carefully avoid overfitting mu_j -> mu_0 onto s0's *noise*! We use 5-fold CV OR strong shrinkage Ridge
    so A_j maps s_j onto the TRUE visual signal of s_0 without copying s0 r0..2 trial noise!!).
  - ALSO tests fitting A_j using s0(r0..2) vs testing on s0(r3) across ALL 2,748 images (ZERO test leakage!)
    AND compares:
      1. Naive all-4-session average (current baseline)
      2. s0(r0..2) alone
      3. Supervised Aligned s_j -> s0 (Ridge, diag_affine, CCA/PLS, per-unit gain)
      4. Aligned All-4-Session EB-LDA (+ RF-CNN prior!)
      5. Aligned All-4-Session Template Variance-Check on Task 2 (s1, s2 -> s3 -> test s4!)
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, N_UNITS
import exp_eb_lda_v2 as eb
import exp_linear_lda_poisson as lin
import v5_core as vc

CACHE = Path("exp_cache")


def quick_m(sim):
    r = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return float((r == 1).mean()), float((r <= 5).mean()), float((r <= 20).mean()), float((1.0 / r).mean())


def align_session_to_target(X_src_trials, X_tgt_trials, method="ridge", lam=500.0):
    """Map X_src_trials (N, R_s, D) into X_tgt_trials (N, R_t, D) frame using 2,748 paired means!
    Uses 5-fold CV (OOF A_j!) so X_src_aligned(c) NEVER peeks at X_tgt(c)'s trial noise!!
    """
    N, R_s, D = X_src_trials.shape
    mu_s = torch.as_tensor(X_src_trials.mean(1), device=DEVICE)  # (N, D)
    mu_t = torch.as_tensor(X_tgt_trials.mean(1), device=DEVICE)  # (N, D)
    X_out = np.zeros_like(X_src_trials, dtype=np.float32)

    folds = np.array_split(np.arange(N), 5)
    eye = torch.eye(D, device=DEVICE)
    for fi, va in enumerate(folds):
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        tr_t = torch.as_tensor(tr, device=DEVICE)
        va_t = torch.as_tensor(va, device=DEVICE)
        Xs = mu_s[tr_t]
        Xt = mu_t[tr_t]
        ms = Xs.mean(0, keepdim=True); mt = Xt.mean(0, keepdim=True)
        Xsc = Xs - ms; Xtc = Xt - mt
        Xva = torch.as_tensor(X_src_trials[va], device=DEVICE) - ms[None]

        if method == "diag_affine":
            # Shrink per-feature gain toward 1.0 or 0.0!
            num = (Xsc * Xtc).sum(0, keepdim=True)
            den = Xsc.square().sum(0, keepdim=True) + lam
            a = (num / den).clamp(0.0, 2.5)
            Xal = Xva * a[None] + mt[None]
        elif method == "diag_to_one":
            num = (Xsc * Xtc).sum(0, keepdim=True) + lam
            den = Xsc.square().sum(0, keepdim=True) + lam
            a = (num / den).clamp(0.0, 2.5)
            Xal = Xva * a[None] + mt[None]
        elif method == "ridge":
            A = torch.linalg.solve(Xsc.T @ Xsc + lam * eye, Xsc.T @ Xtc)
            Xal = Xva @ A + mt[None]
        elif method == "ridge_to_eye":
            A = torch.linalg.solve(Xsc.T @ Xsc + lam * eye, Xsc.T @ Xtc + lam * eye)
            Xal = Xva @ A + mt[None]
        elif method == "procrustes":
            # Orthogonal rotation preserving noise geometry! (Shrink toward eye via blend!)
            U, _, Vt = torch.linalg.svd(Xsc.T @ Xtc, full_matrices=False)
            R = U @ Vt
            alpha = 1.0 / (1.0 + lam / 1000.0)
            A = alpha * R + (1.0 - alpha) * eye
            Xal = Xva @ A + mt[None]
        else:
            raise ValueError(method)
        X_out[va] = Xal.cpu().numpy()
    return X_out


def main():
    t0 = time.time()
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE); Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)

    # First check CROSS-SESSION alignment R^2 and correlation boost on s1,s2,s3 -> s0!
    print("=== TASK 3 (s1r3): SUPERVISED CROSS-SESSION MANIFOLD ALIGNMENT (OOF 5-FOLD, ZERO LEAKAGE!) ===", flush=True)
    for m in ("mice1", "mice2"):
        print(f"\n==================== {m.upper()} ====================", flush=True)
        raw = data[m]
        feats = [eb.build_ms_feat(raw[s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        tr0 = lin.zscore_session(feats[0][:, :3], clip_val=6.0)
        te_raw = feats[0][:, 3]
        # Z-score test using s0 stats (and check self-z too!)
        fl0 = feats[0][:, :3].reshape(-1, feats[0].shape[-1])
        mu0, sd0 = fl0.mean(0, keepdims=True), np.maximum(fl0.std(0, keepdims=True), 1e-4)
        te_s0z = np.clip((te_raw - mu0) / sd0, -6, 6).astype(np.float32)
        te_selfz = lin.zscore_unsupervised(te_raw, clip_val=6.0)
        tr_others = [lin.zscore_session(feats[s], clip_val=6.0) for s in range(1, 4)]
        tr_all_naive = [tr0] + tr_others

        # Measure per-feature mean corr between s_j(aligned) and s_0(r3 TEST — pure diagnostic, never used in fit!)
        # Actually use s_0(r0..2) vs OOF aligned s_j!
        def diag_corr(tr_list):
            m_oth = np.mean([x.mean(1) for x in tr_list[1:]], axis=0)
            m0 = tr_list[0].mean(1)
            cs = [np.corrcoef(m_oth[:, d], m0[:, d])[0, 1] for d in range(m0.shape[1]) if m0[:, d].std() > 1e-5]
            return float(np.mean(cs))

        # Baseline 1: naive all-4
        mu_e, sig, nt = eb.prep_mu_sigma(tr_all_naive)
        mp = eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0)
        s_naive = eb.lda_with_prior(mu_e, sig, nt, mp, te_selfz, eb_scale=1.0, shrink_cov=0.5)
        print(f"  [BASE] Naive All-4 (corr={diag_corr(tr_all_naive):.4f})      | selfZ: {quick_m(s_naive)[0]:.2%} / Top5={quick_m(s_naive)[1]:.2%} / MRR={quick_m(s_naive)[3]:.4f}", flush=True)

        # Baseline 2: s0(r0..2) only!
        mu_e0, sig0, nt0 = eb.prep_mu_sigma([tr0])
        mp0 = eb.loo_ridge_svd(U_v, S_v, mu_e0, 100.0)
        s_s0 = eb.lda_with_prior(mu_e0, sig0, nt0, mp0, te_selfz, eb_scale=1.0, shrink_cov=0.5)
        print(f"  [BASE] s0(r0..2) ONLY                | selfZ: {quick_m(s_s0)[0]:.2%} / Top5={quick_m(s_s0)[1]:.2%} / MRR={quick_m(s_s0)[3]:.4f}", flush=True)

        # Also check s0 ONLY + RF prior (reference)
        rf_p = torch.as_tensor(np.load(CACHE / f"rf_cnn_t3_s1r3_{'m1' if m=='mice1' else 'm2'}.npy"), device=DEVICE)
        # Match rf_p scale to mp0
        def match_t(p, ref):
            pm, ps = p.mean(0, keepdim=True), p.std(0, keepdim=True).clamp_min(1e-5)
            rm, rs = ref.mean(0, keepdim=True), ref.std(0, keepdim=True).clamp_min(1e-5)
            return (p - pm) / ps * rs + rm

        best_al = (0.0,)
        for method, lams in [
            ("diag_affine",  [200.0, 1000.0]),
            ("diag_to_one",  [500.0, 2000.0]),
            ("ridge",        [1000.0, 3000.0, 8000.0, 20000.0]),
            ("ridge_to_eye", [1000.0, 3000.0, 8000.0]),
            ("procrustes",   [500.0, 2000.0]),
        ]:
            for lam in lams:
                aligned = [tr0] + [align_session_to_target(x, tr0, method=method, lam=lam) for x in tr_others]
                c_al = diag_corr(aligned)
                mu_ea, siga, nta = eb.prep_mu_sigma(aligned)
                mpa = eb.loo_ridge_svd(U_v, S_v, mu_ea, 100.0)
                sa = eb.lda_with_prior(mu_ea, siga, nta, mpa, te_selfz, eb_scale=1.0, shrink_cov=0.5)
                t1, t5, t20, mrr = quick_m(sa)
                print(f"  {method:12s} lam={int(lam):5d} (c={c_al:.4f}) | Top1={t1:.2%} Top5={t5:.2%} Top20={t20:.2%} MRR={mrr:.4f}", flush=True)
                if mrr > best_al[0]:
                    best_al = (mrr, method, lam, aligned)

        # Evaluate BEST aligned +RF prior +s0 blend! AND check exact residual variance!
        _, bm, bl, bal = best_al
        print(f"  >>> BEST ALIGN: {bm} lam={int(bl)} — Testing +RF Prior & s0 Noise-Weighted Covariance!", flush=True)
        mu_ea, siga, nta = eb.prep_mu_sigma(bal)
        mpa = eb.loo_ridge_svd(U_v, S_v, mu_ea, 100.0)
        mp_rf = 0.45 * mpa + 0.55 * match_t(rf_p, mpa)
        for eb_s in [0.5, 0.8, 1.0, 1.2]:
            for sc in [0.25, 0.50]:
                # Use EXACT s0 covariance vs aligned all-4 covariance!
                sa = eb.lda_with_prior(mu_ea, siga, nta, mp_rf, te_selfz, eb_scale=eb_s, shrink_cov=sc)
                sa0 = eb.lda_with_prior(mu_ea, sig0, nta, mp_rf, te_selfz, eb_scale=eb_s, shrink_cov=sc)
                print(f"    eb={eb_s:.1f} sc={sc:.2f} | AllCov: {quick_m(sa)[0]:.2%}/MRR={quick_m(sa)[3]:.4f} | s0Cov: {quick_m(sa0)[0]:.2%}/MRR={quick_m(sa0)[3]:.4f}", flush=True)

        # Check EXACT boost when replacing naive RF-All + 5v-SameRF inside our 5-family ensemble!
        sa_best = eb.lda_with_prior(mu_ea, sig0, nta, mp_rf, te_selfz, eb_scale=0.8, shrink_cov=0.5)
        s_5fam = vc.zrow(np.load(CACHE / f"sim_t3_5fam_ens_{m}.npy"))
        print(f"  [CHECK] Current 5-fam Ens        : Top1={quick_m(s_5fam)[0]:.2%} Top5={quick_m(s_5fam)[1]:.2%} Top20={quick_m(s_5fam)[2]:.2%} MRR={quick_m(s_5fam)[3]:.4f}", flush=True)
        for w in [0.10, 0.15, 0.25, 0.35]:
            sb = (1.0 - w) * s_5fam + w * vc.zrow(sa_best)
            print(f"  [CHECK] (1-{w:.2f})*5fam+{w:.2f}*AlignRF : Top1={quick_m(sb)[0]:.2%} Top5={quick_m(sb)[1]:.2%} Top20={quick_m(sb)[2]:.2%} MRR={quick_m(sb)[3]:.4f}", flush=True)

        # ALSO CHECK: What if we weight s0 HIGHER inside the ALIGNED template (using EXACT s0 frame!)?
        mu_s0_t = torch.as_tensor(bal[0].mean(1), device=DEVICE)
        mu_oth_t = torch.mean(torch.stack([torch.as_tensor(x.mean(1), device=DEVICE) for x in bal[1:]]), dim=0)
        for ws0 in [0.20, 0.35, 0.50, 0.65, 0.80]:
            mu_mix = ws0 * mu_s0_t + (1.0 - ws0) * mu_oth_t
            sa_m = eb.lda_with_prior(mu_mix, sig0, nta, mp_rf, te_selfz, eb_scale=0.8, shrink_cov=0.5)
            sb_m = 0.75 * s_5fam + 0.25 * vc.zrow(sa_m)
            print(f"  [CHECK] Aligned w_s0={ws0:.2f} (alone) : Top1={quick_m(sa_m)[0]:.2%} MRR={quick_m(sa_m)[3]:.4f} | +5fam(0.25): {quick_m(sb_m)[0]:.2%} MRR={quick_m(sb_m)[3]:.4f}", flush=True)

        # WAIT: ALSO CHECK if aligning s_j -> s0 works EVEN BETTER with PURE UNALIGNED `sig0` + `sub_early` + `SELF-Z`!
        np.save(CACHE / f"sim_t3_aligned_rf_{m}.npy", sa_best)

    # Also test SUPERVISED ALIGNMENT on TASK 2 (align s0, s1 -> s2 before testing on s3/s4!)
    print("\n=== TASK 2 (s4): SUPERVISED ALIGNMENT OF s0, s1 -> s2 (closest to s4!) ===", flush=True)
    for m in ("mice1", "mice2"):
        raw = data[m]
        feats = [eb.build_ms_feat(raw[s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        tr = [lin.zscore_session(feats[s], 6.0) for s in range(3)]
        te = lin.zscore_unsupervised(feats[3].mean(1), 6.0)
        # Naive
        mu_e, sig, nt = eb.prep_mu_sigma(tr)
        mp = eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0)
        s0 = eb.lda_with_prior(mu_e, sig, nt, mp, te, eb_scale=0.8, shrink_cov=0.5)
        print(f"  {m} Naive (s0,s1,s2)       : Top1={quick_m(s0)[0]:.2%} Top5={quick_m(s0)[1]:.2%} MRR={quick_m(s0)[3]:.4f}", flush=True)
        for method, lam in [("ridge", 3000.0), ("ridge_to_eye", 3000.0), ("procrustes", 1000.0)]:
            al = [align_session_to_target(tr[0], tr[2], method, lam), align_session_to_target(tr[1], tr[2], method, lam), tr[2]]
            mu_a, siga, nta = eb.prep_mu_sigma(al)
            mpa = eb.loo_ridge_svd(U_v, S_v, mu_a, 100.0)
            sa = eb.lda_with_prior(mu_a, siga, nta, mpa, te, eb_scale=0.8, shrink_cov=0.5)
            print(f"  {m} {method:12s}->{2} lam={int(lam):4d}: Top1={quick_m(sa)[0]:.2%} Top5={quick_m(sa)[1]:.2%} MRR={quick_m(sa)[3]:.4f}", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
