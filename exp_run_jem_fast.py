import time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
import exp_joint_em_and_ocf as jem
import exp_eb_lda_v2 as eb
import exp_linear_lda_poisson as lin
import colab_kaggle_submission as cks
from bench import DEVICE, eval_similarity

C = Path("exp_cache")


def main():
    t0 = time.time()
    data = {m: np.load(C / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE)
    Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)
    cnn_p = {
        "mice1": torch.as_tensor(np.load(C / "cnn_prior_t2_s4_m1.npy"), device=DEVICE),
        "mice2": torch.as_tensor(np.load(C / "cnn_prior_t2_s4_m2.npy"), device=DEVICE),
    }
    priors = {m: np.load(C / f"sim_t2_deep_ens_{m}.npy") for m in ("mice1", "mice2")}

    mu_sig = {}
    for m in ("mice1", "mice2"):
        feats = [eb.build_ms_feat(data[m][s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        tr2 = [lin.zscore_session(feats[s], clip_val=6.0) for s in range(3)]
        te2 = lin.zscore_unsupervised(feats[3].mean(1), clip_val=6.0)
        mu_e, sig, nt = eb.prep_mu_sigma(tr2)
        mp = 0.35 * eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0) + 0.65 * cnn_p[m]
        _, mu, Sig = eb.lda_with_prior(mu_e, sig, nt, mp, te2, eb_scale=0.8, shrink_cov=0.5, return_all=True)
        mu_sig[m] = (mu, Sig, te2)

    best = (0,)
    cfgs = [
        (0.00, "diag_affine", 0.50, 0.25, 6),
        (0.25, "diag_affine", 0.50, 0.25, 6),
        (0.35, "diag_affine", 0.50, 0.25, 6),
        (0.45, "diag_affine", 0.50, 0.25, 6),
        (0.35, "diag_affine", 0.65, 0.25, 8),
        (0.35, "diag_affine", 0.80, 0.25, 8),
        (0.35, "diag_affine", 0.95, 0.25, 8),
        (0.35, "diag_affine", 0.65, 0.35, 8),
        (0.35, "diag_affine", 0.65, 0.25, 12),
        (0.35, "ridge",       0.65, 0.25, 8),
        (0.35, "ridge",       0.80, 0.25, 8),
        (0.45, "diag_affine", 0.70, 0.25, 8),
        (0.55, "diag_affine", 0.70, 0.25, 8),
    ]
    for wp, at, bl, um, ni in cfgs:
        r2, sims = [], {}
        for m in ("mice1", "mice2"):
            mu, Sig, te2 = mu_sig[m]
            s = jem.joint_em_align(
                mu, Sig, te2, priors[m], w_prior=wp, n_iters=ni,
                beta_start=1.8, beta_step=0.45, align_type=at,
                lam=1000.0, blend=bl, update_mu=um, conf_pow=1.0,
            )
            r2.append(jem.quick_m(s))
            sims[m] = s
        sc = float(np.mean([x[0] for x in r2]))
        t5 = float(np.mean([x[1] for x in r2]))
        print(
            f"wp={wp:.2f} {at:11s} b={bl:.2f} umu={um:.2f} it={ni:2d} | "
            f"T2 Top1={sc:.1%} (m1={r2[0][0]:.1%} m2={r2[1][0]:.1%}) Top5={t5:.1%}",
            flush=True,
        )
        if sc > best[0]:
            best = (sc, t5, wp, at, bl, um, ni)
            for m in ("mice1", "mice2"):
                np.save(C / f"sim_t2_joint_em_{m}.npy", sims[m])

    print("BEST:", best, f"({time.time()-t0:.1f}s)", flush=True)
    ocfs_raw, ocfs_sh, ocfs_hu = [], [], []
    for m in ("mice1", "mice2"):
        s = np.load(C / f"sim_t2_joint_em_{m}.npy")
        rr = eval_similarity(s, assign=None, ocf_n=1000)
        p = cks.sinkhorn_log(cks.zrow(s), beta=3.0, n_iter=80, device=DEVICE)
        rs = eval_similarity(s, assign=np.argmax(p, 1), ocf_n=1000)
        _, hu = linear_sum_assignment(-p)
        rh = eval_similarity(s, assign=hu, ocf_n=1000)
        print(
            f"OCF {m}: Raw={rr['top1']:.1%}/{rr['ocf']:.2f} | "
            f"SinkArg={rs['top1']:.1%}/{rs['ocf']:.2f} | "
            f"SinkHung={rh['top1']:.1%}/{rh['ocf']:.2f}",
            flush=True,
        )
        ocfs_raw.append(rr["ocf"])
        ocfs_sh.append(rs["ocf"])
        ocfs_hu.append(rh["ocf"])
    print(
        f"MEAN T2 OCF (baseline=29.98, target>=39.98!): "
        f"Raw={np.mean(ocfs_raw):.2f} | SinkArg={np.mean(ocfs_sh):.2f} | SinkHung={np.mean(ocfs_hu):.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
