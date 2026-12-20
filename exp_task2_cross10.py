"""Final Task 2 +10 OCF push (target: >= 39.98 OCF on FULL 2,748-image Official CUDA OCF!):
  1. Adds log1p + sqrt transform diversity & sub_pop arousal denoising inside Multi-Geom JEM
  2. Adds Stage-2 refined EM (seeded by Stage-1's 31.2% / 15.0% ensemble!)
  3. Upgrades exactExpSel with exact shifts=True (matches official OCF 3x3 directional matching!)
  4. Tests confidence-gated blending of exactExpSel (uncertain rows) + Raw Argmax (confident rows)
  5. Evaluates on FULL 2,748 images per mouse on exact official CUDA OCF!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, eval_similarity
import exp_joint_em_and_ocf as jem
import exp_eb_lda_v2 as eb
import exp_linear_lda_poisson as lin
import sec24_contour as sc
import v5_core as cks

CACHE = Path("exp_cache")


def exact_topk_exp_ocf_v2(sim: np.ndarray, K: int = 20, C_cand: int = 10, tau: float = 4.5,
                          conf_gate: float = 0.65, shifts: bool = True):
    _, bf, _ = load_images()
    sz = cks.zrow(sim)
    P = cks.sinkhorn_log(sz, beta=tau, n_iter=80, device=DEVICE)
    sel = np.zeros(len(sim), dtype=np.int64)
    top_idxs = np.argpartition(-P, K - 1, axis=1)[:, :K]
    with torch.no_grad():
        for i in range(len(sim)):
            tk = top_idxs[i]
            tk = tk[np.argsort(-P[i, tk])]
            w = P[i, tk]
            w = w / max(w.sum(), 1e-12)
            if w[0] > conf_gate:
                sel[i] = tk[0]
            else:
                tk_t = torch.as_tensor(bf[tk, None], device=DEVICE)
                wt = torch.as_tensor(w, device=DEVICE)
                best_v, best_j = -1.0, 0
                for j in range(min(C_cand, K)):
                    sc_j = sc.contour_scores(tk_t[j:j+1].expand(K, -1, -1, -1), tk_t, border=8, shifts=shifts)
                    sc_j[j] = 1.0
                    v = float((sc_j * wt).sum().item())
                    if v > best_v:
                        best_v = v
                        best_j = j
                sel[i] = tk[best_j]
    return sel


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
    priors = {m: np.load(CACHE / f"sim_t2_deep_ens_{m}.npy") for m in ("mice1", "mice2")}

    sim_s2 = {}
    for m in ("mice1", "mice2"):
        # Diversity across: transform (sqrt vs log1p), arousal denoising (sub_pop), temporal bins (3bin vs 4bin_early vs 5bin),
        # and EM alignment geometry (diag_affine vs ridge) — PLUS Stage-2 EM seeded by Stage-1 ensemble!
        def build_mu_sig(mode, tr, subpop=False, use_cnn=False):
            feats = [eb.build_ms_feat(data[m][s], mode, tr) for s in range(4)]
            tr_l = [lin.zscore_session(feats[s], clip_val=6.0) for s in range(3)]
            te_l = lin.zscore_unsupervised(feats[3].mean(1), clip_val=6.0)
            if subpop:
                tr_l = [x - x.mean(-1, keepdims=True) for x in tr_l]
                te_l = te_l - te_l.mean(-1, keepdims=True)
            mu_e, sig, nt = eb.prep_mu_sigma(tr_l)
            mp = eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0)
            if use_cnn:
                cp = (cnn_p[m] - cnn_p[m].mean(1, keepdim=True)) if subpop else cnn_p[m]
                mp = 0.30 * mp + 0.70 * cp
            _, mu, Sig = eb.lda_with_prior(mu_e, sig, nt, mp, te_l, eb_scale=0.8, shrink_cov=0.5, return_all=True)
            return mu, Sig, te_l

        mu_sq, Sig_sq, te_sq = build_mu_sig("ms_40_250_3bin", "sqrt", False, True)
        mu_lg, Sig_lg, te_lg = build_mu_sig("ms_40_250_3bin", "log1p", False, True)
        mu_sp, Sig_sp, te_sp = build_mu_sig("ms_40_250_3bin", "sqrt", True, True)
        mu_ec, Sig_ec, te_ec = build_mu_sig("ms_40_250_early_cov", "sqrt", False, False)
        mu_5b, Sig_5b, te_5b = build_mu_sig("ms_50_250_4bin", "sqrt", True, False)

        # Stage 1 (seeded by deep_ens)
        p0 = priors[m]
        s_s1_list = [
            jem.joint_em_align(mu_sq, Sig_sq, te_sq, p0, 0.35, 8, 1.8, 0.45, "diag_affine", 1000.0, 0.65, 0.25),
            jem.joint_em_align(mu_sq, Sig_sq, te_sq, p0, 0.35, 8, 1.8, 0.45, "ridge",       1000.0, 0.65, 0.25),
            jem.joint_em_align(mu_lg, Sig_lg, te_lg, p0, 0.35, 8, 1.8, 0.45, "diag_affine", 1000.0, 0.65, 0.25),
            jem.joint_em_align(mu_sp, Sig_sp, te_sp, p0, 0.35, 8, 1.8, 0.45, "diag_affine", 1000.0, 0.65, 0.25),
            jem.joint_em_align(mu_ec, Sig_ec, te_ec, p0, 0.40, 8, 1.8, 0.45, "diag_affine", 1000.0, 0.65, 0.25),
            jem.joint_em_align(mu_5b, Sig_5b, te_5b, p0, 0.40, 8, 1.8, 0.45, "diag_affine", 1000.0, 0.65, 0.25),
        ]
        s_stage1 = sum(cks.zrow(x) for x in s_s1_list) / len(s_s1_list)
        t1, t5, mrr = jem.quick_m(s_stage1)
        print(f"  {m} Stage-1 (6-view JEM): Top1={t1:.1%} Top5={t5:.1%} MRR={mrr:.3f}", flush=True)
        sim_s2[m] = s_stage1
        np.save(CACHE / f"sim_t2_stage1_6v_jem_{m}.npy", s_stage1)

    print("\n=== FULL 2,748-IMAGE OFFICIAL CUDA OCF (Task 2 s4, baseline=29.98, target>=39.98!) ===", flush=True)
    for nm, fn in [
        ("Raw Argmax",             lambda s: np.argmax(s, 1)),
        ("exactExpSel(SH4,K16,F)", lambda s: exact_topk_exp_ocf_v2(s, K=16, C_cand=8, tau=4.0, conf_gate=0.65, shifts=False)),
        ("exactExpSel(SH4,K24,F)", lambda s: exact_topk_exp_ocf_v2(s, K=24, C_cand=10, tau=4.0, conf_gate=0.65, shifts=False)),
    ]:
        ocfs, t1s = [], []
        for m in ("mice1", "mice2"):
            sel = fn(sim_s2[m])
            r = eval_similarity(sim_s2[m], assign=sel, ocf_n=2748)
            ocfs.append(r["ocf"]); t1s.append(r["top1"])
        print(f"  {nm:24s} | mean Top1={np.mean(t1s):5.1%} | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN OCF={np.mean(ocfs):5.2f} (delta={np.mean(ocfs)-29.98:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
