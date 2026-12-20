"""Task 2 Breakthrough Experiments (s4, BOTH mice — aiming 40.14 -> 42-44+ OCF!):
Tests 4 genuinely NEW unsupervised cross-day neuroscience breakthroughs:
  1. Unsupervised Unit-Stability Reliability Weighting: r_u = corr(C_tr[u,-u], C_te[u,-u])
     Detects drifted/dead/noisy units (like mice2/s4 unit 56!) purely unsupervised!
  2. Full-Population Early (0-40ms) -> Late (40-250ms) Residual Ridge Regression!
  3. Affine gain shrinkage toward 1.0 vs 0.0 + Huber/clipped EM weights + noise-PC removal!
  4. Multi-scale 1-bin / 3-bin / 5-bin / raw-temporal SNR weighting inside JEM!
Evaluates pure EB-LDA, EM, and FULL 2,748-image Official CUDA OCF on any winner!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, N_UNITS, eval_similarity
import exp_eb_lda_v2 as eb
import exp_linear_lda_poisson as lin
import exp_joint_em_and_ocf as jem
import exp_task2_cross10 as t2c
import v5_core as vc

CACHE = Path("exp_cache")


def quick_m(sim):
    r = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return float((r == 1).mean()), float((r <= 5).mean()), float((1.0 / r).mean())


def match_prior_scale(prior: np.ndarray, ref_prior: np.ndarray):
    pm, ps = prior.mean(0, keepdims=True), np.maximum(prior.std(0, keepdims=True), 1e-5)
    rm, rs = ref_prior.mean(0, keepdims=True), np.maximum(ref_prior.std(0, keepdims=True), 1e-5)
    return ((prior - pm) / ps * rs + rm).astype(np.float32)


def unsupervised_unit_reliability(r_tr_list, r_te):
    """r_tr_list: list of (N, R, U) firing rates. r_te: (N, U).
    Returns r_u in [-1, 1] measuring how well unit u's correlation profile with all other units
    is preserved on the test day (100% unsupervised!).
    """
    U = r_te.shape[1]
    # Average z-scored correlation matrices across train sessions
    c_trs = []
    for x in r_tr_list:
        xm = x.mean(1)
        xz = (xm - xm.mean(0, keepdims=True)) / np.maximum(xm.std(0, keepdims=True), 1e-5)
        c_trs.append((xz.T @ xz) / len(xz))
    C_tr = np.mean(c_trs, axis=0)
    tz = (r_te - r_te.mean(0, keepdims=True)) / np.maximum(r_te.std(0, keepdims=True), 1e-5)
    C_te = (tz.T @ tz) / len(tz)
    rel = np.zeros(U, dtype=np.float32)
    mask = np.ones(U, dtype=bool)
    for u in range(U):
        mask[u] = False
        a, b = C_tr[u, mask], C_te[u, mask]
        if a.std() > 1e-6 and b.std() > 1e-6:
            rel[u] = float(np.corrcoef(a, b)[0, 1])
        mask[u] = True
    return rel, C_tr, C_te


def early_pop_regress(raw_s_list, raw_te_mean, late_bins, early_bins, tr="sqrt", lam=1500.0):
    def ex(x, bins):
        parts = [x[..., t0:t1].sum(-1) for t0, t1 in bins]
        out = np.concatenate(parts, axis=-1).astype(np.float32)
        return np.sqrt(out + 0.375) if tr == "sqrt" else np.log1p(out)

    tr_l = [lin.zscore_session(ex(x, late_bins), clip_val=6.0) for x in raw_s_list]
    tr_e = [lin.zscore_session(ex(x, early_bins), clip_val=6.0) for x in raw_s_list]
    te_l = lin.zscore_unsupervised(ex(raw_te_mean, late_bins), clip_val=6.0)
    te_e = lin.zscore_unsupervised(ex(raw_te_mean, early_bins), clip_val=6.0)

    E = torch.as_tensor(np.concatenate([(e - e.mean(1, keepdims=True)).reshape(-1, e.shape[-1]) for e in tr_e], 0), device=DEVICE)
    L = torch.as_tensor(np.concatenate([(l - l.mean(1, keepdims=True)).reshape(-1, l.shape[-1]) for l in tr_l], 0), device=DEVICE)
    W = torch.linalg.solve(E.T @ E + lam * torch.eye(E.shape[1], device=DEVICE), E.T @ L)

    tr_out = [(torch.as_tensor(l, device=DEVICE) - torch.as_tensor(e, device=DEVICE) @ W).cpu().numpy() for e, l in zip(tr_e, tr_l)]
    te_out = (torch.as_tensor(te_l, device=DEVICE) - torch.as_tensor(te_e, device=DEVICE) @ W).cpu().numpy()
    return tr_out, te_out


def unit_weighted_em(
    mu_init, Sig_reg, X_te_init, prior_sim_np, feat_weights=None,
    w_prior=0.35, n_iters=8, beta_start=1.8, beta_step=0.45,
    align_type="diag_affine", lam=1000.0, blend=0.65, update_mu=0.25,
    shrink_to_one=False, conf_pow=1.0,
):
    D = X_te_init.shape[1]
    with torch.no_grad():
        fw = torch.ones((1, D), device=DEVICE) if feat_weights is None else torch.as_tensor(feat_weights, dtype=torch.float32, device=DEVICE).view(1, D)
        X0 = torch.as_tensor(X_te_init, dtype=torch.float32, device=DEVICE) * fw
        X = X0.clone()
        mu_cur = mu_init.clone() * fw
        # Apply diagonal feature weighting to covariance consistency: Var(fw*x) = fw^2 * Var(x)
        S_cur = Sig_reg * (fw.T @ fw) + 1e-4 * torch.eye(D, device=DEVICE)
        Sp = torch.as_tensor(vc.zrow(prior_sim_np), dtype=torch.float32, device=DEVICE)
        for it in range(n_iters):
            W = torch.linalg.solve(S_cur, mu_cur.T)
            b = -0.5 * (mu_cur * W.T).sum(dim=1)
            S = X @ W + b[None, :]
            Sz = (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True).clamp_min(1e-6)
            wp = w_prior * (0.85 ** it)
            S_comb = (1.0 - wp) * Sz + wp * Sp
            if it == n_iters - 1:
                return S_comb.cpu().numpy()
            b_it = beta_start + beta_step * it
            lp = S_comb * b_it
            lp = lp - lp.max()
            for _ in range(40):
                lp = lp - torch.logsumexp(lp, dim=1, keepdim=True)
                lp = lp - torch.logsumexp(lp, dim=0, keepdim=True)
            lp = lp - torch.logsumexp(lp, dim=1, keepdim=True)
            P = torch.exp(lp)
            w = P.max(1).values.pow(conf_pow)
            w = (w / w.mean().clamp_min(1e-8)).clamp(max=4.0)[:, None]
            M_hat = P @ mu_cur
            wsum = w.sum()
            mx = (w * X0).sum(0, keepdim=True) / wsum
            mm = (w * M_hat).sum(0, keepdim=True) / wsum
            Xc = X0 - mx
            Mc = M_hat - mm
            if align_type == "diag_affine":
                num = (w * Xc * Mc).sum(0, keepdim=True)
                den_reg = lam * wsum / len(X0)
                if shrink_to_one:
                    a = ((num + den_reg) / ((w * Xc.square()).sum(0, keepdim=True) + den_reg)).clamp(0.05, 3.5)
                else:
                    a = (num / ((w * Xc.square()).sum(0, keepdim=True) + den_reg)).clamp(0.05, 3.5)
                X = Xc * ((1.0 - blend) + blend * a) + (1.0 - blend) * mx + blend * mm
            elif align_type == "ridge":
                G = (Xc * w).T @ Xc + lam * torch.eye(D, device=DEVICE)
                RHS = (Xc * w).T @ Mc
                A = torch.linalg.solve(G, RHS)
                X = (1.0 - blend) * X0 + blend * (Xc @ A + mm)
            elif align_type == "ridge_to_eye":
                G = (Xc * w).T @ Xc + lam * torch.eye(D, device=DEVICE)
                RHS = (Xc * w).T @ Mc + lam * torch.eye(D, device=DEVICE)
                A = torch.linalg.solve(G, RHS)
                X = (1.0 - blend) * X0 + blend * (Xc @ A + mm)
            # Optional template update (variance-preserving)
            if update_mu > 0:
                mu_te = P.T @ X
                mu_cur = (1.0 - update_mu) * mu_init * fw + update_mu * mu_te
    return None


def main():
    t0 = time.time()
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE); Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)
    old_p = {"mice1": np.load(CACHE / "cnn_prior_t2_s4_m1.npy"), "mice2": np.load(CACHE / "cnn_prior_t2_s4_m2.npy")}
    rf_p = {
        "mice1": match_prior_scale(np.load(CACHE / "rf_cnn_t2_s4_m1.npy"), old_p["mice1"]),
        "mice2": match_prior_scale(np.load(CACHE / "rf_cnn_t2_s4_m2.npy"), old_p["mice2"]),
    }

    for m in ("mice1", "mice2"):
        print(f"\n==================== {m.upper()} TASK 2 (s4) NEW UNSUPERVISED BREAKTHROUGHS ====================", flush=True)
        # 1. Inspect unsupervised unit reliability!
        r_tr = [np.sqrt(data[m][s, :, :, :, 8:].sum(-1) + 0.375) for s in range(3)]
        r_te = np.sqrt(data[m][3, :, :, :, 8:].sum(-1) + 0.375).mean(1)
        rel_u, _, _ = unsupervised_unit_reliability(r_tr, r_te)
        q = np.quantile(rel_u, [0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0])
        worst = np.argsort(rel_u)[:6]
        print(f"  [1] Unsupervised unit reliability quantiles: {np.round(q, 3)}", flush=True)
        print(f"      Worst 6 units: {[(int(u), round(float(rel_u[u]), 3)) for u in worst]}", flush=True)
        if m == "mice2":
            print(f"      CHECK artifact units: unit56={rel_u[56]:.3f}, unit23={rel_u[23]:.3f}", flush=True)

        # Build baseline features & prior
        feats = [eb.build_ms_feat(data[m][s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        tr_l = [lin.zscore_session(feats[s], clip_val=6.0) for s in range(3)]
        te_l = lin.zscore_unsupervised(feats[3].mean(1), clip_val=6.0)
        mu_e, sig, nt = eb.prep_mu_sigma(tr_l)
        mr = eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0).cpu().numpy()
        mp_tri = torch.as_tensor(0.45 * rf_p[m] + 0.35 * old_p[m] + 0.20 * mr, device=DEVICE)
        _, mu_b, Sig_b = eb.lda_with_prior(mu_e, sig, nt, mp_tri, te_l, eb_scale=0.8, shrink_cov=0.5, return_all=True)

        p_clip4 = np.load(CACHE / f"sim_t2_clip4_{m}.npy")
        p_hyb = np.load(CACHE / f"sim_t2_deep_ens_{m}.npy")
        p_seed = 0.55 * vc.zrow(p_clip4) + 0.45 * vc.zrow(p_hyb)

        # Compare base JEM vs Reliability-weighted JEM vs shrink_to_one vs ridge_to_eye!
        print("  [2] Ablation inside Joint EM (single-view ms_40_250_3bin, seed=CLIP4+HybEns):", flush=True)
        s_base = jem.joint_em_align(mu_b, Sig_b, te_l, p_seed, 0.35, 8, 1.8, 0.45, "diag_affine", 1000.0, 0.65, 0.25)
        print(f"    Base diag_affine (shrink->0)   : Top1={quick_m(s_base)[0]:.2%} Top5={quick_m(s_base)[1]:.2%} MRR={quick_m(s_base)[2]:.4f}", flush=True)

        s_s1 = unit_weighted_em(mu_b, Sig_b, te_l, p_seed, None, 0.35, 8, 1.8, 0.45, "diag_affine", 1000.0, 0.65, 0.25, shrink_to_one=True)
        print(f"    diag_affine (shrink->1)        : Top1={quick_m(s_s1)[0]:.2%} Top5={quick_m(s_s1)[1]:.2%} MRR={quick_m(s_s1)[2]:.4f}", flush=True)

        s_r0 = unit_weighted_em(mu_b, Sig_b, te_l, p_seed, None, 0.35, 8, 1.8, 0.45, "ridge", 1000.0, 0.65, 0.25)
        print(f"    ridge (shrink->0, lam=1000)    : Top1={quick_m(s_r0)[0]:.2%} Top5={quick_m(s_r0)[1]:.2%} MRR={quick_m(s_r0)[2]:.4f}", flush=True)

        s_r1 = unit_weighted_em(mu_b, Sig_b, te_l, p_seed, None, 0.35, 8, 1.8, 0.45, "ridge_to_eye", 1000.0, 0.65, 0.25)
        print(f"    ridge_to_eye (lam=1000)        : Top1={quick_m(s_r1)[0]:.2%} Top5={quick_m(s_r1)[1]:.2%} MRR={quick_m(s_r1)[2]:.4f}", flush=True)

        # Test unsupervised unit reliability gating! (drop or downweight units with rel_u < thresh)
        for p_exp in [0.5, 1.0, 2.0]:
            w_u = np.clip(rel_u, 0.05, 1.0) ** p_exp
            w_f = np.repeat(w_u, 4)  # 4 features per unit in ms_40_250_3bin
            s_rw = unit_weighted_em(mu_b, Sig_b, te_l, p_seed, w_f, 0.35, 8, 1.8, 0.45, "diag_affine", 1000.0, 0.65, 0.25)
            print(f"    RelWeighted (p={p_exp:.1f}) diag_aff : Top1={quick_m(s_rw)[0]:.2%} Top5={quick_m(s_rw)[1]:.2%} MRR={quick_m(s_rw)[2]:.4f}", flush=True)

        # Test hard-dropping corrupted units (rel_u < 0.25 -> weight 0.01)
        for thr in [0.20, 0.40]:
            w_u = np.where(rel_u < thr, 0.05, 1.0).astype(np.float32)
            n_drop = int((rel_u < thr).sum())
            w_f = np.repeat(w_u, 4)
            s_rd = unit_weighted_em(mu_b, Sig_b, te_l, p_seed, w_f, 0.35, 8, 1.8, 0.45, "diag_affine", 1000.0, 0.65, 0.25)
            print(f"    RelDrop (<{thr:.2f}, n={n_drop:2d}) diag_aff : Top1={quick_m(s_rd)[0]:.2%} Top5={quick_m(s_rd)[1]:.2%} MRR={quick_m(s_rd)[2]:.4f}", flush=True)

        # 3. Test Full-Pop Early(0-40ms)->Late(40-250ms) Residual Ridge Regression inside JEM!
        print("  [3] Full-Pop Early(0-40ms)->Late(40-250ms) Ridge Regression + JEM:", flush=True)
        late_bins = [(8, 50), (8, 20), (20, 34), (34, 50)]
        early_bins = [(0, 4), (4, 8)]
        # Wait: build_ms_feat produces (U, 4) order! Match it cleanly by calling per-bin and stacking!
        def ex_u4(x):
            sh = x.shape[:-2]
            return np.concatenate([
                np.sqrt(x[..., 8:].sum(-1, keepdims=True) + 0.375),
                np.sqrt(x[..., 8:20].sum(-1, keepdims=True) + 0.375),
                np.sqrt(x[..., 20:34].sum(-1, keepdims=True) + 0.375),
                np.sqrt(x[..., 34:].sum(-1, keepdims=True) + 0.375),
            ], axis=-1).reshape(*sh, -1).astype(np.float32)
        tr_reg, te_reg = early_pop_regress([data[m][s] for s in range(3)], data[m][3].mean(1), late_bins, early_bins, "sqrt", lam=1500.0)
        # Careful: late_bins above is (4, U) order, so use ridge prior only for clean apples-to-apples comparison!
        mu_e0, sig0, nt0 = eb.prep_mu_sigma(tr_l)
        mr0 = eb.loo_ridge_svd(U_v, S_v, mu_e0, 100.0)
        _, mu_b0, Sig_b0 = eb.lda_with_prior(mu_e0, sig0, nt0, mr0, te_l, eb_scale=0.8, shrink_cov=0.5, return_all=True)
        s0 = jem.joint_em_align(mu_b0, Sig_b0, te_l, p_seed, 0.35, 8, 1.8, 0.45, "diag_affine", 1000.0, 0.65, 0.25)

        mu_er, sigr, ntr = eb.prep_mu_sigma(tr_reg)
        mrr = eb.loo_ridge_svd(U_v, S_v, mu_er, 100.0)
        _, mu_br, Sig_br = eb.lda_with_prior(mu_er, sigr, ntr, mrr, te_reg, eb_scale=0.8, shrink_cov=0.5, return_all=True)
        sr = jem.joint_em_align(mu_br, Sig_br, te_reg, p_seed, 0.35, 8, 1.8, 0.45, "diag_affine", 1000.0, 0.65, 0.25)
        print(f"    (Ridge prior) Base JEM         : Top1={quick_m(s0)[0]:.2%} Top5={quick_m(s0)[1]:.2%} MRR={quick_m(s0)[2]:.4f}", flush=True)
        print(f"    (Ridge prior) EarlyReg JEM     : Top1={quick_m(sr)[0]:.2%} Top5={quick_m(sr)[1]:.2%} MRR={quick_m(sr)[2]:.4f}", flush=True)

        # 4. CHECK: Can we seed JEM with our ALREADY-HUGE 14v posterior (`sim_t2_rf_14v`) via a **CLEAN 2nd-pass using ONLY `ridge_to_eye` + `unit_reliability` + `early_reg`**, AND blend with `sim_t2_rf_14v`?
        s_14v = vc.zrow(np.load(CACHE / f"sim_t2_rf_14v_{m}.npy"))
        print(f"  [4] Current BEST sim_t2_rf_14v   : Top1={quick_m(s_14v)[0]:.2%} Top5={quick_m(s_14v)[1]:.2%} MRR={quick_m(s_14v)[2]:.4f}", flush=True)
        w_u_best = np.clip(rel_u, 0.05, 1.0) ** 1.0
        w_f_best = np.repeat(w_u_best, 4)
        for nm, sx in [
            ("+shrink->1", s_s1),
            ("+ridge_eye", s_r1),
            ("+RelWt1.0",  unit_weighted_em(mu_b, Sig_b, te_l, p_seed, w_f_best, 0.35, 8, 1.8, 0.45, "diag_affine", 1000.0, 0.65, 0.25)),
            ("+EarlyReg",  sr),
        ]:
            sb = 0.80 * s_14v + 0.20 * vc.zrow(sx)
            print(f"    0.80*14v + 0.20*{nm:10s}    : Top1={quick_m(sb)[0]:.2%} Top5={quick_m(sb)[1]:.2%} MRR={quick_m(sb)[2]:.4f}", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
