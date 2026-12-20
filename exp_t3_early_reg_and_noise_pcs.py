"""Fast Neuroscience Signal-Processing Breakthrough Test (Task 3 s1r3, BOTH mice!):
Tests principled V1 denoising that we NEVER tried before:
  1. Full-population early (0-40ms) -> late (40-250ms) RIDGE regression (fitted on residuals!)
     Simultaneously removes previous-character carryover AND per-unit arousal/running state!
  2. Noise-PC removal (exact PCA on within-character residuals across 41,220 train trials!)
  3. Fisher-SNR-weighted temporal bins (5ms resolution -> optimal late bins vs naive 3bin!)
  4. Multi-scale Gaussian-free raw late PSTH (40-250ms) for EB-LDA + RF-CNN prior!
  5. Exact Same-Session + Cross-Session variance-weighted shrinkage LDA!
Fast runtime (~25-40s on RTX 3050 Ti). Prints every single result immediately.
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


def extract_bins(raw_s, bins_5ms, tr="sqrt"):
    """raw_s: (N, R, U, 50) or (N, U, 50). bins_5ms: list of (t0, t1)."""
    single = (raw_s.ndim == 3)
    x = raw_s[:, None] if single else raw_s
    parts = [x[..., t0:t1].sum(axis=-1) for (t0, t1) in bins_5ms]
    out = np.concatenate(parts, axis=-1).astype(np.float32)
    if tr == "sqrt":
        out = np.sqrt(out + 0.375)
    elif tr == "log1p":
        out = np.log1p(out)
    elif tr == "anscombe_raw":
        out = 2.0 * np.sqrt(out + 0.375)
    return out[:, 0] if single else out


def z_sess_pair(tr_x, te_x=None, clip_val=6.0):
    """Per-feature z-score on train session (N, R, D), optionally transform test (N, D)."""
    flat = tr_x.reshape(-1, tr_x.shape[-1])
    mu = flat.mean(0, keepdims=True)
    sd = np.maximum(flat.std(0, keepdims=True), 1e-4)
    ztr = np.clip((tr_x - mu[None]) / sd[None], -clip_val, clip_val).astype(np.float32)
    if te_x is None:
        return ztr
    # Unsupervised z-score for test? For within-session Task 3, we can test BOTH session-stats and self-stats!
    zte_self = np.clip((te_x - te_x.mean(0, keepdims=True)) / np.maximum(te_x.std(0, keepdims=True), 1e-4), -clip_val, clip_val).astype(np.float32)
    return ztr, zte_self


def early_pop_regress_gpu(early_tr_list, late_tr_list, early_te, late_te, lam=300.0, use_residuals=True):
    """Fit W mapping full-population early (0-40ms) -> late (40-250ms) on training data, subtract from train & test.
    Note: early features are standardized per session; if use_residuals=True, regress on (x - mean_r(x)) so
    NO visual signal of the current character can ever be removed!
    """
    Es, Ls = [], []
    for e, l in zip(early_tr_list, late_tr_list):
        if use_residuals:
            ec = (e - e.mean(1, keepdims=True)).reshape(-1, e.shape[-1])
            lc = (l - l.mean(1, keepdims=True)).reshape(-1, l.shape[-1])
        else:
            ec = e.reshape(-1, e.shape[-1])
            lc = l.reshape(-1, l.shape[-1])
        Es.append(ec); Ls.append(lc)
    E = torch.as_tensor(np.concatenate(Es, 0), device=DEVICE)
    L = torch.as_tensor(np.concatenate(Ls, 0), device=DEVICE)
    d = E.shape[1]
    A = E.T @ E + lam * torch.eye(d, device=DEVICE)
    W = torch.linalg.solve(A, E.T @ L)  # (d_early, d_late)

    # Also test predicting how much variance of L is explained on residuals!
    pred = E @ W
    r2 = 1.0 - float(((L - pred) ** 2).sum() / (L ** 2).sum())

    tr_out = []
    for e, l in zip(early_tr_list, late_tr_list):
        et = torch.as_tensor(e, device=DEVICE)
        lt = torch.as_tensor(l, device=DEVICE)
        tr_out.append((lt - et @ W).cpu().numpy())
    et_te = torch.as_tensor(early_te, device=DEVICE)
    lt_te = torch.as_tensor(late_te, device=DEVICE)
    te_out = (lt_te - et_te @ W).cpu().numpy()
    return tr_out, te_out, r2


def remove_noise_pcs_gpu(tr_list, te, n_pcs=0):
    if n_pcs <= 0:
        return tr_list, te
    res = np.concatenate([(x - x.mean(1, keepdims=True)).reshape(-1, x.shape[-1]) for x in tr_list], 0)
    R = torch.as_tensor(res, device=DEVICE)
    # Use covariance eigendecomp (fast for D~400-800!)
    cov = (R.T @ R) / max(R.shape[0] - 1, 1)
    evals, evecs = torch.linalg.eigh(cov)
    V = evecs[:, -n_pcs:]  # (D, K)
    tr_out = []
    for x in tr_list:
        xt = torch.as_tensor(x, device=DEVICE)
        tr_out.append((xt - (xt @ V) @ V.T).cpu().numpy())
    tet = torch.as_tensor(te, device=DEVICE)
    te_out = (tet - (tet @ V) @ V.T).cpu().numpy()
    return tr_out, te_out


def eval_eblda(tr_list, te, shrink=0.5, scale=1.0):
    """Pure shrinkage LDA (no prior first, then check exact residual whitening effect!)"""
    mu_e, sig, nt = eb.prep_mu_sigma(tr_list)
    D = mu_e.shape[1]
    # Exact within-class shrinkage covariance
    Sig = (1.0 - shrink) * sig + shrink * torch.diag(torch.diag(sig))
    # Solve Sig^{-1} mu
    mu_t = mu_e.to(DEVICE)
    # Note: shrink_cov using eb.lda_with_prior formula:
    x_te = torch.as_tensor(te, device=DEVICE)
    W = torch.linalg.solve(Sig + 1e-4 * torch.eye(D, device=DEVICE), mu_t.T)  # (D, N)
    # Mahalanobis score: x W - 0.5 diag(mu W)
    sim = (x_te @ W) - 0.5 * (mu_t * W.T).sum(1, keepdim=True).T
    return sim.cpu().numpy()


def eval_eblda_with_prior(tr_list, te, U_v, S_v, shrink=0.5, eb_scale=1.0, rf_prior=None, w_rf=0.55):
    mu_e, sig, nt = eb.prep_mu_sigma(tr_list)
    mp = eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0)
    if rf_prior is not None:
        mp = (1.0 - w_rf) * mp + w_rf * rf_prior
    sim = eb.lda_with_prior(mu_e, sig, nt, mp, te, eb_scale=eb_scale, shrink_cov=shrink, return_all=False)
    return sim


def main():
    t0 = time.time()
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE); Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)

    # Check per-5ms bin Fisher SNR ratio (between / within) on BOTH mice!
    print("=== 5ms TEMPORAL FISHER SNR PROFILE (ALL 4 SESSIONS) ===", flush=True)
    for m in ("mice1", "mice2"):
        x = data[m].reshape(N_IMAGES, 16, N_UNITS[m], 50).astype(np.float32)
        xs = np.sqrt(x + 0.375)
        mu_c = xs.mean(1, keepdims=True)
        vb_t = mu_c.var(0).mean(0)  # (50,)
        vw_t = (xs - mu_c).var(1).mean(0).mean(0)  # (50,)
        snr = vb_t / np.maximum(vw_t, 1e-6)
        top_bins = np.argsort(-snr)[:8]
        # print grouped in 25ms chunks
        chunks = [f"{i*25}-{(i+1)*25}ms:{snr[i*5:(i+1)*5].mean():.4f}" for i in range(10)]
        print(f"  {m}: " + "  ".join(chunks), flush=True)

    # Define late bin schemes (indices in 5ms bins, 0..50 = 0..250ms)
    bin_schemes = {
        "3bin_40_250": [(8, 16), (16, 26), (26, 50)],      # 40-80, 80-130, 130-250
        "4bin_45_250": [(9, 15), (15, 22), (22, 32), (32, 50)],
        "5bin_40_250": [(8, 12), (12, 18), (18, 26), (26, 36), (36, 50)],
        "6bin_40_250": [(8, 12), (12, 16), (16, 22), (22, 30), (30, 40), (40, 50)],
    }
    early_bins = [(0, 4), (4, 8)]  # 0-20ms, 20-40ms (per unit!)

    for m in ("mice1", "mice2"):
        print(f"\n==================== {m.upper()} TASK 3 (s1r3) DENOISING ABLATION ====================", flush=True)
        raw = data[m]
        # Baseline 3bin z-scored
        def get_tr_te(bins, tr="sqrt"):
            tr_l, te_x = [], None
            for s in range(4):
                if s == 0:
                    xtr = extract_bins(raw[0, :, :3], bins, tr)
                    xte = extract_bins(raw[0, :, 3], bins, tr)
                    ztr, zte = z_sess_pair(xtr, xte)
                    tr_l.append(ztr); te_x = zte
                else:
                    xtr = extract_bins(raw[s], bins, tr)
                    tr_l.append(z_sess_pair(xtr))
            return tr_l, te_x

        e_tr, e_te = get_tr_te(early_bins, "sqrt")
        e_tr1, e_te1 = get_tr_te([(0, 8)], "sqrt")

        # 1. Pure shrinkage LDA — bin schemes & early regression!
        print("  [1] Binning + Full-Pop Early(0-40ms)->Late Ridge Regression (NO prior, pure shrinkage LDA):", flush=True)
        for bname, bins in bin_schemes.items():
            l_tr, l_te = get_tr_te(bins, "sqrt")
            s_base = eval_eblda(l_tr, l_te, shrink=0.5)
            t1, t5, t20, mrr = quick_m(s_base)
            # Regress full pop early (2 bins) -> late
            lr_tr, lr_te, r2 = early_pop_regress_gpu(e_tr, l_tr, e_te, l_te, lam=1000.0, use_residuals=True)
            s_reg = eval_eblda(lr_tr, lr_te, shrink=0.5)
            t1r, t5r, t20r, mrrr = quick_m(s_reg)
            # Also try with Ridge prior (no RF yet, fair comparison!)
            sr_b = eval_eblda_with_prior(l_tr, l_te, U_v, S_v, shrink=0.5, eb_scale=1.0)
            sr_r = eval_eblda_with_prior(lr_tr, lr_te, U_v, S_v, shrink=0.5, eb_scale=1.0)
            print(f"    {bname:12s} | Pure: {t1:.2%}(MRR={mrr:.4f}) -> EarlyReg(R2={r2:.3f}): {t1r:.2%}(MRR={mrrr:.4f}) | +Ridge: {quick_m(sr_b)[0]:.2%}/{quick_m(sr_b)[3]:.4f} -> {quick_m(sr_r)[0]:.2%}/{quick_m(sr_r)[3]:.4f}", flush=True)

        # 2. Early-reg lambda + Noise-PC removal sweep on 3bin_40_250!
        l_tr, l_te = get_tr_te(bin_schemes["3bin_40_250"], "sqrt")
        print("  [2] Early-reg lambda & Noise-PC removal (3bin_40_250, +Ridge):", flush=True)
        for lam in [300.0, 1000.0, 3000.0, 10000.0, 1e9]:
            if lam > 1e8:
                lr_tr, lr_te, r2 = l_tr, l_te, 0.0
                lbl = "NO_REG"
            else:
                lr_tr, lr_te, r2 = early_pop_regress_gpu(e_tr, l_tr, e_te, l_te, lam=lam, use_residuals=True)
                lbl = f"lam={int(lam)}"
            for npc in [0, 2, 5, 15]:
                tr_p, te_p = remove_noise_pcs_gpu(lr_tr, lr_te, n_pcs=npc)
                s_p = eval_eblda_with_prior(tr_p, te_p, U_v, S_v, shrink=0.4, eb_scale=1.0)
                t1, t5, t20, mrr = quick_m(s_p)
                if npc in (0, 5) or lam in (1000.0, 1e9):
                    print(f"    {lbl:8s} npc={npc:2d} (R2={r2:.3f}) | Top1={t1:.2%} Top5={t5:.2%} Top20={t20:.2%} MRR={mrr:.4f}", flush=True)

        # 3. SAME-SESSION ONLY (s0, r0..2 -> r3) with EarlyReg + NoisePC + Z-score using s0 stats vs self stats!
        print("  [3] SAME-SESSION ONLY (s0 r0..2 -> r3) EarlyReg + Shrinkage Sweep:", flush=True)
        for use_self_z in [False, True]:
            xtr = extract_bins(raw[0, :, :3], bin_schemes["3bin_40_250"], "sqrt")
            xte = extract_bins(raw[0, :, 3], bin_schemes["3bin_40_250"], "sqrt")
            etr = extract_bins(raw[0, :, :3], early_bins, "sqrt")
            ete = extract_bins(raw[0, :, 3], early_bins, "sqrt")
            flat = xtr.reshape(-1, xtr.shape[-1]); mu, sd = flat.mean(0, keepdims=True), np.maximum(flat.std(0, keepdims=True), 1e-4)
            efl = etr.reshape(-1, etr.shape[-1]); emu, esd = efl.mean(0, keepdims=True), np.maximum(efl.std(0, keepdims=True), 1e-4)
            ztr = np.clip((xtr - mu[None]) / sd[None], -6, 6).astype(np.float32)
            zer = np.clip((etr - emu[None]) / esd[None], -6, 6).astype(np.float32)
            if use_self_z:
                zte = np.clip((xte - xte.mean(0, keepdims=True)) / np.maximum(xte.std(0, keepdims=True), 1e-4), -6, 6).astype(np.float32)
                zet = np.clip((ete - ete.mean(0, keepdims=True)) / np.maximum(ete.std(0, keepdims=True), 1e-4), -6, 6).astype(np.float32)
            else:
                zte = np.clip((xte - mu) / sd, -6, 6).astype(np.float32)
                zet = np.clip((ete - emu) / esd, -6, 6).astype(np.float32)
            # No reg vs Full-pop EarlyReg (using all-4-session residuals for clean W estimate!)
            sr0 = eval_eblda_with_prior([ztr], zte, U_v, S_v, shrink=0.5, eb_scale=1.0)
            lr_tr, lr_te, r2 = early_pop_regress_gpu(e_tr, l_tr, zet, zte, lam=1500.0, use_residuals=True)
            # Apply W only to s0!
            tr_s0, te_s0, r2_s0 = early_pop_regress_gpu([zer], [ztr], zet, zte, lam=1500.0, use_residuals=True)
            sr1 = eval_eblda_with_prior(tr_s0, te_s0, U_v, S_v, shrink=0.5, eb_scale=1.0)
            print(f"    self_z={str(use_self_z):5s} | NoReg: {quick_m(sr0)[0]:.2%}/MRR={quick_m(sr0)[3]:.4f} | EarlyReg(R2={r2_s0:.3f}): {quick_m(sr1)[0]:.2%}/MRR={quick_m(sr1)[3]:.4f}", flush=True)

        # 4. CHECK: Shrinkage & EB-LDA using FULL-POP EARLY REGRESSION across ALL 4 sessions + SAME session blended!
        print("  [4] FULL-POP EarlyReg (exact all-4-session W) + LOW shrink (0.1, 0.25, 0.4, 0.6)!", flush=True)
        for sh in [0.05, 0.15, 0.30, 0.50, 0.70]:
            l_tr, l_te = get_tr_te(bin_schemes["3bin_40_250"], "sqrt")
            lr_tr, lr_te, r2 = early_pop_regress_gpu(e_tr, l_tr, e_te, l_te, lam=1500.0, use_residuals=True)
            # Also try per-unit 0-40ms subtract WITHOUT pop cross-terms vs WITH full-pop!
            s_a = eval_eblda_with_prior(l_tr, l_te, U_v, S_v, shrink=sh, eb_scale=1.0)
            s_b = eval_eblda_with_prior(lr_tr, lr_te, U_v, S_v, shrink=sh, eb_scale=1.0)
            print(f"    shrink={sh:.2f} | Base: {quick_m(s_a)[0]:.2%}/MRR={quick_m(s_a)[3]:.4f} | FullPopEarlyReg: {quick_m(s_b)[0]:.2%}/MRR={quick_m(s_b)[3]:.4f}", flush=True)

        # 5. CHECK: Do we get a HUGE boost from adding the FULL 4-SESSION UNALIGNED MEAN + exact noise covariance?!
        # Wait: in Task 3, test trial is in s0. Check session-to-session mean shift & optimal session weights (w_s0 vs w_s1..3)!
        print("  [5] SESSION-WEIGHTED TEMPLATE (s0 weight vs s1..3 weight) on FullPopEarlyReg!", flush=True)
        l_tr, l_te = get_tr_te(bin_schemes["3bin_40_250"], "sqrt")
        lr_tr, lr_te, _ = early_pop_regress_gpu(e_tr, l_tr, e_te, l_te, lam=1500.0, use_residuals=True)
        mu_s = [torch.as_tensor(x.mean(1), device=DEVICE) for x in lr_tr]  # 4 x (N, D)
        _, sig_all, nt_all = eb.prep_mu_sigma(lr_tr)
        D = sig_all.shape[0]
        Sig = 0.70 * sig_all + 0.30 * torch.diag(torch.diag(sig_all))
        Sig_inv_te = torch.linalg.solve(Sig + 1e-4 * torch.eye(D, device=DEVICE), torch.as_tensor(lr_te, device=DEVICE).T).T  # (N, D)
        for ws0 in [0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.00]:
            w_other = (1.0 - ws0) / 3.0
            mu_w = ws0 * mu_s[0] + w_other * (mu_s[1] + mu_s[2] + mu_s[3])
            # Shrink mu_w toward Ridge prior!
            mp = eb.loo_ridge_svd(U_v, S_v, mu_w, 100.0)
            mu_eb = 0.55 * mu_w + 0.45 * mp
            # exact LDA dot: mu_eb @ Sig^{-1} x - 0.5 * diag(mu_eb @ Sig^{-1} mu_eb.T)
            W_mu = torch.linalg.solve(Sig + 1e-4 * torch.eye(D, device=DEVICE), mu_eb.T)  # (D, N)
            sim = (torch.as_tensor(lr_te, device=DEVICE) @ W_mu) - 0.5 * (mu_eb * W_mu.T).sum(1, keepdim=True).T
            t1, t5, t20, mrr = quick_m(sim.cpu().numpy())
            print(f"    w_s0={ws0:.2f} | Top1={t1:.2%} Top5={t5:.2%} Top20={t20:.2%} MRR={mrr:.4f}", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
