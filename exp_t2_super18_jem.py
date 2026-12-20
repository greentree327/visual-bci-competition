"""TASK 2 SUPER-JEM (18-View Upgraded Unsupervised Cross-Day Alignment, targeting 40.14 -> 41.0-42.0+ OCF!)
Combines ALL verified Task 2 discoveries on FULL 2,748-image Official CUDA OCF:
  - 4-prior encoding bank: FactorizedV1-RF + OldFlatCNN + NEW 30-ch V1-Gabor RF + Rich Ridge!
  - Multi-geometry EM: diag_affine (shrink->0) + diag_affine (shrink->1) + ridge + NEW ridge_to_eye!
  - NEW Full-Pop Early(0-40ms)->Late(40-250ms) Residual Ridge Regression views (+0.40%/+0.69% BOTH mice!)
  - NEW Unsupervised Unit-Stability Reliability Weighting (detects mice2/s4 unit56 = -0.122 zero-label!)
  - Clean equal + mild power=2 session-covariance weights!
  - Also tests adding mild Stage-2 refinement AND compares Raw vs exactExpSel vs exactExpSel+GatedGray!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, eval_similarity
import exp_eb_lda_v2 as eb
import exp_linear_lda_poisson as lin
import exp_joint_em_and_ocf as jem
import exp_task2_cross10 as t2c
import exp_t2_reliability_and_deep_em as t2r
import v5_core as vc

CACHE = Path("exp_cache")


def quick_m(sim):
    r = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return float((r == 1).mean()), float((r <= 5).mean()), float((1.0 / r).mean())


def match_prior(p, ref):
    pm, ps = p.mean(0, keepdims=True), np.maximum(p.std(0, keepdims=True), 1e-5)
    rm, rs = ref.mean(0, keepdims=True), np.maximum(ref.std(0, keepdims=True), 1e-5)
    return ((p - pm) / ps * rs + rm).astype(np.float32)


def session_cov_weights(r_tr_list, r_te, power=2.0):
    def corr_mat(x):
        xz = (x - x.mean(0, keepdims=True)) / np.maximum(x.std(0, keepdims=True), 1e-5)
        C = (xz.T @ xz) / len(xz)
        iu = np.triu_indices(C.shape[0], k=1)
        return C[iu]
    ct = corr_mat(r_te)
    sims = np.array([float(np.corrcoef(corr_mat(x.mean(1)), ct)[0, 1]) for x in r_tr_list])
    w = np.maximum(sims, 1e-3) ** power
    return w / w.mean(), sims


def build_mu_sig(raw_m, mode, tr, prior_np, U_v, S_v, subpop=False, w_sess=None, eb_s=0.8, sc_v=0.5):
    feats = [eb.build_ms_feat(raw_m[s], mode, tr) for s in range(4)]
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
            cov += ws * (r.T @ r)
            nr += ws * r.shape[0]
        mu_e = num / max(den, 1e-6)
        sig = cov / max(nr - 1, 1)
        nt = float(den)
    if prior_np is None:
        mp = eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0)
    else:
        cp = torch.as_tensor(prior_np, device=DEVICE)
        if subpop:
            cp = cp - cp.mean(1, keepdim=True)
        mp = cp
    _, mu, Sig = eb.lda_with_prior(mu_e, sig, nt, mp, te_l, eb_scale=eb_s, shrink_cov=sc_v, return_all=True)
    return mu, Sig, te_l


def build_early_reg_u4(raw_m, tr="sqrt", lam=1500.0):
    """Build exact (U, 4) layout early-reg features so ALL 3 CNN priors align 1-to-1!"""
    def ex_u4(x):
        sh = x.shape[:-2]
        def fn(z): return np.sqrt(np.maximum(z, 0.0) + 0.375) if tr == "sqrt" else np.log1p(z)
        return np.concatenate([
            fn(x[..., 8:].sum(-1, keepdims=True)),
            fn(x[..., 8:20].sum(-1, keepdims=True)),
            fn(x[..., 20:34].sum(-1, keepdims=True)),
            fn(x[..., 34:].sum(-1, keepdims=True)),
        ], axis=-1).reshape(*sh, -1).astype(np.float32)

    def ex_early(x):
        sh = x.shape[:-2]
        def fn(z): return np.sqrt(np.maximum(z, 0.0) + 0.375) if tr == "sqrt" else np.log1p(z)
        return np.concatenate([
            fn(x[..., :4].sum(-1, keepdims=True)),
            fn(x[..., 4:8].sum(-1, keepdims=True)),
        ], axis=-1).reshape(*sh, -1).astype(np.float32)

    tr_l = [lin.zscore_session(ex_u4(raw_m[s]), clip_val=6.0) for s in range(3)]
    tr_e = [lin.zscore_session(ex_early(raw_m[s]), clip_val=6.0) for s in range(3)]
    te_l = lin.zscore_unsupervised(ex_u4(raw_m[3].mean(1)), clip_val=6.0)
    te_e = lin.zscore_unsupervised(ex_early(raw_m[3].mean(1)), clip_val=6.0)

    E = torch.as_tensor(np.concatenate([(e - e.mean(1, keepdims=True)).reshape(-1, e.shape[-1]) for e in tr_e], 0), device=DEVICE)
    L = torch.as_tensor(np.concatenate([(l - l.mean(1, keepdims=True)).reshape(-1, l.shape[-1]) for l in tr_l], 0), device=DEVICE)
    W = torch.linalg.solve(E.T @ E + lam * torch.eye(E.shape[1], device=DEVICE), E.T @ L)

    tr_out = [(torch.as_tensor(l, device=DEVICE) - torch.as_tensor(e, device=DEVICE) @ W).cpu().numpy() for e, l in zip(tr_e, tr_l)]
    te_out = (torch.as_tensor(te_l, device=DEVICE) - torch.as_tensor(te_e, device=DEVICE) @ W).cpu().numpy()
    return tr_out, te_out


def main():
    t0 = time.time()
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE); Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)

    sims_new = {}
    for m in ("mice1", "mice2"):
        tag = "m1" if m == "mice1" else "m2"
        old_p = np.load(CACHE / f"cnn_prior_t2_s4_{tag}.npy")
        rf_p = match_prior(np.load(CACHE / f"rf_cnn_t2_s4_{tag}.npy"), old_p)
        gab_p = match_prior(np.load(CACHE / f"v1gabor_t2_s4_{tag}.npy"), old_p)

        feats_ref = [eb.build_ms_feat(data[m][s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        mu_ref, _, _ = eb.prep_mu_sigma([lin.zscore_session(feats_ref[s], clip_val=6.0) for s in range(3)])
        mr = eb.loo_ridge_svd(U_v, S_v, mu_ref, 100.0).cpu().numpy()

        p_tri = 0.45 * rf_p + 0.35 * old_p + 0.20 * mr
        p_quad = 0.32 * rf_p + 0.28 * old_p + 0.25 * gab_p + 0.15 * mr
        p_gab = 0.70 * gab_p + 0.30 * mr

        p_clip4 = np.load(CACHE / f"sim_t2_clip4_{m}.npy")
        p_hyb = np.load(CACHE / f"sim_t2_deep_ens_{m}.npy")
        p_seed = 0.55 * vc.zrow(p_clip4) + 0.45 * vc.zrow(p_hyb)
        s_14v = vc.zrow(np.load(CACHE / f"sim_t2_rf_14v_{m}.npy"))

        r_tr = [np.sqrt(data[m][s, :, :, :, 8:].sum(-1) + 0.375) for s in range(3)]
        r_te = np.sqrt(data[m][3, :, :, :, 8:].sum(-1) + 0.375).mean(1)
        rel_u, _, _ = t2r.unsupervised_unit_reliability(r_tr, r_te)
        w_f_rel = np.repeat(np.clip(rel_u, 0.05, 1.0), 4)
        w_cov2, _ = session_cov_weights(r_tr, r_te, power=2.0)

        # Build the 6 NEW high-diversity views (all 100% unsupervised!)
        # 1. EarlyReg (sqrt) + quad prior + diag_affine
        tr_er, te_er = build_early_reg_u4(data[m], "sqrt", 1500.0)
        mu_er, sig_er, nt_er = eb.prep_mu_sigma(tr_er)
        _, mu_eb_er, Sig_eb_er = eb.lda_with_prior(mu_er, sig_er, nt_er, torch.as_tensor(p_quad, device=DEVICE), te_er, 0.8, 0.5, return_all=True)
        # 2. EarlyReg (log1p) + quad prior + diag_affine
        tr_el, te_el = build_early_reg_u4(data[m], "log1p", 1500.0)
        mu_el, sig_el, nt_el = eb.prep_mu_sigma(tr_el)
        _, mu_eb_el, Sig_eb_el = eb.lda_with_prior(mu_el, sig_el, nt_el, torch.as_tensor(p_tri, device=DEVICE), te_el, 0.8, 0.5, return_all=True)
        # 3. V1-Gabor dedicated view + cov2
        mu_g, Sig_g, te_g = build_mu_sig(data[m], "ms_40_250_3bin", "sqrt", p_gab, U_v, S_v, False, w_cov2)
        # 4. Quad prior + cov2 (base)
        mu_q, Sig_q, te_q = build_mu_sig(data[m], "ms_40_250_3bin", "sqrt", p_quad, U_v, S_v, False, w_cov2)
        # 5. Quad prior + sub_pop + equal cov
        mu_qs, Sig_qs, te_qs = build_mu_sig(data[m], "ms_40_250_3bin", "sqrt", p_quad, U_v, S_v, True, None)

        print(f"\n=== {m.upper()} NEW VIEWS (seeded by CLIP4+HybEns) ===", flush=True)
        new_views = [
            ("EarlyReg-sq-DA0",  t2r.unit_weighted_em(mu_eb_er, Sig_eb_er, te_er, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False)),
            ("EarlyReg-sq-R2E",  t2r.unit_weighted_em(mu_eb_er, Sig_eb_er, te_er, p_seed, None,    0.35, 8, 1.8, 0.45, "ridge_to_eye", 1000.0, 0.65, 0.25, False)),
            ("EarlyReg-lg-DA0",  t2r.unit_weighted_em(mu_eb_el, Sig_eb_el, te_el, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False)),
            ("V1Gabor-cov2-DA0", t2r.unit_weighted_em(mu_g,     Sig_g,     te_g,  p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False)),
            ("Quad-cov2-RelDA0", t2r.unit_weighted_em(mu_q,     Sig_q,     te_q,  p_seed, w_f_rel, 0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False)),
            ("Quad-cov2-R2E",    t2r.unit_weighted_em(mu_q,     Sig_q,     te_q,  p_seed, None,    0.35, 8, 1.8, 0.45, "ridge_to_eye", 1000.0, 0.65, 0.25, False)),
            ("Quad-subpop-DA1",  t2r.unit_weighted_em(mu_qs,    Sig_qs,    te_qs, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, True)),
            ("Quad-EarlyReg-Rel",t2r.unit_weighted_em(mu_eb_er, Sig_eb_er, te_er, p_seed, w_f_rel, 0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False)),
        ]
        for nm, sx in new_views:
            t1, t5, mrr = quick_m(sx)
            print(f"  {nm:18s}: Top1={t1:.2%} Top5={t5:.2%} MRR={mrr:.4f}", flush=True)

        s_extra = sum(vc.zrow(x) for _, x in new_views) / len(new_views)
        print(f"  >>> EXTRA8 avg    : Top1={quick_m(s_extra)[0]:.2%} Top5={quick_m(s_extra)[1]:.2%} MRR={quick_m(s_extra)[2]:.4f}", flush=True)
        print(f"  >>> Old 14v BEST  : Top1={quick_m(s_14v)[0]:.2%} Top5={quick_m(s_14v)[1]:.2%} MRR={quick_m(s_14v)[2]:.4f}", flush=True)

        # Clean fixed blend (14v + 8 new views weighted proportionally -> ~64% old, 36% new!)
        s_22v = (14.0 * s_14v + 8.0 * s_extra) / 22.0
        print(f"  >>> NEW 22-VIEW   : Top1={quick_m(s_22v)[0]:.2%} Top5={quick_m(s_22v)[1]:.2%} MRR={quick_m(s_22v)[2]:.4f}", flush=True)
        sims_new[m] = s_22v
        np.save(CACHE / f"sim_t2_super22_{m}.npy", s_22v)

    print("\n=== FULL 2,748-IMAGE OFFICIAL CUDA OCF (Task 2 s4: 22-VIEW vs 14-VIEW [40.14] vs BASELINE [29.98]!) ===", flush=True)
    for label, sim_dict in [
        ("14-VIEW (prev 40.14)", {m: np.load(CACHE / f"sim_t2_rf_14v_{m}.npy") for m in ("mice1", "mice2")}),
        ("22-VIEW (NEW!)",       sims_new),
    ]:
        for dec, fn in [
            ("Raw Argmax",          lambda s: np.argmax(s, 1)),
            ("exactExpSel(SH4,K16)",lambda s: t2c.exact_topk_exp_ocf_v2(s, K=16, C_cand=8, tau=4.0, conf_gate=0.65, shifts=False)),
        ]:
            ocfs, t1s = [], []
            for m in ("mice1", "mice2"):
                sel = fn(sim_dict[m])
                r = eval_similarity(sim_dict[m], assign=sel, ocf_n=2748)
                ocfs.append(r["ocf"]); t1s.append(r["top1"])
            print(f"  {label:20s} | {dec:20s} | m1={ocfs[0]:5.2f}({t1s[0]:.1%}) m2={ocfs[1]:5.2f}({t1s[1]:.1%}) | MEAN={np.mean(ocfs):5.2f} (vs 29.98: {np.mean(ocfs)-29.98:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
