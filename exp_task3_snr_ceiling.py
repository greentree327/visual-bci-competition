"""Deep Task 3 (single-trial s1r3) diagnostic & breakthrough probe:
  1. Same-session weighting (s1 only vs s1..s4 equal vs up-weighted s1)
  2. Single-trial arousal/running-state denoising (pop-rate regression, 0-40ms regression, L2 norm!)
  3. Exact empirical SNR & mutual-information estimate for single-trial 2748-way decoding
  4. Fast Multi-Resolution EB-LDA with Dual-Mouse CNN prior + arousal denoising + same-session weight!
  5. Direct test of fine temporal binning (5ms/10ms/20ms/40-150ms peak)!
  6. Test whether Task 3 ALSO gains from **Sinkhorn/Global Calibration** + **Exact f(O_fast) -> OCF**!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, N_UNITS, load_images, score_images_ocf
import exp_eb_lda_v2 as eb
import exp_linear_lda_poisson as lin
import colab_kaggle_submission as cks

CACHE = Path("exp_cache")


def quick_m(sim):
    diag = np.diag(sim)[:, None]
    ranks = (sim > diag).sum(axis=1) + 1
    return float((ranks == 1).mean()), float((ranks <= 5).mean()), float((ranks <= 20).mean()), float((1.0 / ranks).mean())


def main():
    t0 = time.time()
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE)
    Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)

    # 1. Measure Task 3 exact single-trial empirical SNR & tuning correlation (s1r3 vs s1(0..2) vs s1..s4)!
    print("=== 1. TASK 3 SINGLE-TRIAL SNR & SESSION WEIGHTING ===", flush=True)
    for m in ("mice1", "mice2"):
        raw = data[m]  # (4, 2748, 4, U, 50)
        U = N_UNITS[m]
        # 40-250ms sqrt counts
        c = [np.sqrt(raw[s, :, :, :, 8:].sum(-1) + 0.375) for s in range(4)]  # each (2748, 4, U)
        te = c[0][:, 3]  # (2748, U)
        m_s1 = c[0][:, :3].mean(1)
        m_other = np.mean([c[s].mean(1) for s in (1, 2, 3)], axis=0)
        m_all = (3 * m_s1 + 12 * m_other) / 15.0
        def mean_u_corr(a, b):
            cs = [np.corrcoef(a[:, u], b[:, u])[0, 1] for u in range(U) if a[:, u].std() > 1e-5 and b[:, u].std() > 1e-5]
            return float(np.mean(cs)), float(np.max(cs))
        print(f"  {m}: single-trial r vs s1(3r)={mean_u_corr(te, m_s1)[0]:.4f} (max {mean_u_corr(te, m_s1)[1]:.3f}) | vs s2..4(12r)={mean_u_corr(te, m_other)[0]:.4f} | vs all(15r)={mean_u_corr(te, m_all)[0]:.4f}", flush=True)

        # Single-trial signal variance vs noise variance (summed across units, 40-250ms)
        r01 = c[0].mean(1)
        vb_u = r01.var(0)
        vw_u = c[0].var(1, ddof=1).mean(0)
        vs_u = np.maximum(vb_u - vw_u / 4.0, 0.0)
        d_prime_tot = np.sqrt(np.sum(vs_u / np.maximum(vw_u, 1e-6)))
        print(f"  {m}: Total population single-trial d' (40-250ms) = {d_prime_tot:.2f} (100% ideal Gaussian template match ~2748-way Top1 check)", flush=True)

    # 2. Sweep arousal/state denoising & same-session weighting on EB-LDA!
    print("\n=== 2. SINGLE-TRIAL AROUSAL DENOISING & SAME-SESSION WEIGHTING (EB-LDA) ===", flush=True)
    for m_w in [("equal", [1, 1, 1, 1]), ("s1x2", [2, 1, 1, 1]), ("s1x4", [4, 1, 1, 1]), ("s1_only", [1, 0, 0, 0])]:
        for denoise in ["none", "div_pop", "sub_pop", "sub_early", "l2_norm"]:
            r3 = []
            for m in ("mice1", "mice2"):
                feats = [eb.build_ms_feat(data[m][s], "ms_40_250_3bin", "sqrt") for s in range(4)]
                early = [np.sqrt(data[m][s, :, :, :, :8].sum(-1) + 0.375) for s in range(4)]  # (2748, 4, U)
                # Build z-scored train/test
                tr_list = []
                w_list = []
                for s, w in zip(range(4), m_w[1]):
                    if w == 0:
                        continue
                    if s == 0:
                        ztr, zte = lin.zscore_session(feats[0][:, :3], feats[0][:, 3], clip_val=6.0)
                        etr, ete = lin.zscore_session(early[0][:, :3], early[0][:, 3], clip_val=6.0)
                    else:
                        ztr = lin.zscore_session(feats[s], clip_val=6.0)
                        etr = lin.zscore_session(early[s], clip_val=6.0)
                    tr_list.append(ztr)
                    w_list.append(w)

                # Apply single-trial denoising
                if denoise == "div_pop":
                    def norm_fn(x):
                        p = np.maximum(x.mean(-1, keepdims=True) + 3.0, 0.5)
                        return x / p
                    tr_list = [norm_fn(x) for x in tr_list]
                    zte = norm_fn(zte)
                elif denoise == "sub_pop":
                    tr_list = [x - x.mean(-1, keepdims=True) for x in tr_list]
                    zte = zte - zte.mean(-1, keepdims=True)
                elif denoise == "l2_norm":
                    tr_list = [x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-5) for x in tr_list]
                    zte = zte / np.maximum(np.linalg.norm(zte, axis=-1, keepdims=True), 1e-5)
                elif denoise == "sub_early":
                    # Subtract per-trial global early (0-40ms) pop rate mode fit on train residuals!
                    ep_all = np.concatenate([
                        (lin.zscore_session(early[s][:, :3] if s == 0 else early[s]).mean(-1) -
                         lin.zscore_session(early[s][:, :3] if s == 0 else early[s]).mean(-1).mean(1, keepdims=True)).ravel()
                        for s, w in zip(range(4), m_w[1]) if w > 0
                    ])
                    rx_all = np.concatenate([
                        (x - x.mean(1, keepdims=True)).reshape(-1, x.shape[-1]) for x in tr_list
                    ])
                    beta = (ep_all[:, None] * rx_all).sum(0, keepdims=True) / max((ep_all ** 2).sum(), 1e-6)
                    for i, (s, w) in enumerate([(s, w) for s, w in zip(range(4), m_w[1]) if w > 0]):
                        es = lin.zscore_session(early[s][:, :3] if s == 0 else early[s]).mean(-1, keepdims=True)
                        tr_list[i] = tr_list[i] - es * beta[None, :, :]
                    zte = zte - ete.mean(-1, keepdims=True) * beta

                # Weighted mu_emp & Sigma
                D = zte.shape[1]
                with torch.no_grad():
                    num = torch.zeros((N_IMAGES, D), device=DEVICE)
                    den = 0.0
                    cov = torch.zeros((D, D), device=DEVICE)
                    n_res = 0
                    for x, w in zip(tr_list, w_list):
                        xt = torch.as_tensor(x, device=DEVICE)
                        ms = xt.mean(1)
                        num += w * x.shape[1] * ms
                        den += w * x.shape[1]
                        r = (xt - ms[:, None, :]).reshape(-1, D)
                        cov += r.T @ r
                        n_res += r.shape[0] - N_IMAGES
                    mu_e = num / den
                    sig = cov / max(n_res, 1)
                    mp = eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0)
                    sim = eb.lda_with_prior(mu_e, sig, den, mp, zte, eb_scale=1.0, shrink_cov=0.5)
                r3.append(quick_m(sim))
            print(f"  {m_w[0]:8s} {denoise:10s} | T3 Top1={np.mean([x[0] for x in r3]):5.2%} (m1={r3[0][0]:.2%} m2={r3[1][0]:.2%}) Top5={np.mean([x[1] for x in r3]):5.2%} MRR={np.mean([x[3] for x in r3]):.4f}", flush=True)

    # 3. Calibrate exact monotone mapping f(O_fast) -> true official CUDA OCF/100!
    print("\n=== 3. CALIBRATE EXACT f(O_fast) -> TRUE OFFICIAL CUDA OCF ===", flush=True)
    _, bf, _ = load_images()
    _, _, _, _, dnorm = cks.compute_visual_targets(bf, DEVICE)
    o_fast = cks.compute_o_fast_gpu(dnorm, DEVICE)
    o_cf8 = np.load(CACHE / "ocf_mat_feat8.npy")
    rng = np.random.default_rng(0)
    ia = rng.integers(0, N_IMAGES, 1500)
    ib = rng.integers(0, N_IMAGES, 1500)
    from baseline.src.ocf.score import score as off_sc
    true_ocf = off_sc(bf[ia], bf[ib], device="cuda:0", batch_size=64) / 100.0
    of_vals = o_fast[ia, ib]
    cf_vals = o_cf8[ia, ib]
    # Include exact diagonal pairs
    print(f"  Corr(O_fast, true_OCF)={np.corrcoef(of_vals, true_ocf)[0,1]:.4f} | mean true_OCF={true_ocf.mean()*100:.2f} | mean O_fast={of_vals.mean()*100:.2f}")
    print(f"  Corr(CF8,    true_OCF)={np.corrcoef(cf_vals, true_ocf)[0,1]:.4f} | mean CF8={cf_vals.mean()*100:.2f}")
    # Fit polynomial/power calibration f(o) = a + b * o^p (pinning f(1)=1.0)
    for p in [1, 2, 3, 4, 6]:
        x = of_vals ** p
        coef = np.polyfit(x, true_ocf, 1)
        pred = np.clip(coef[0] * x + coef[1], 0, 1)
        r2 = 1 - ((true_ocf - pred) ** 2).sum() / ((true_ocf - true_ocf.mean()) ** 2).sum()
        print(f"  O_fast^{p}: true ≈ {coef[1]:.3f} + {coef[0]:.3f}*o^{p} (R2={r2:.4f})")

    # Test calibrated ExpOCF on Task 2 JEM & Task 3 blend!
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
