"""Joint Multi-Model EM Cross-Day Alignment + Robust 4-Repeat Fusion + Multi-Model Ensemble
for Task 2 (s4 & s3) and Task 3 (s1r3), evaluated on EXACT Official CUDA OCF!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from bench import DEVICE, N_IMAGES, N_UNITS, load_images, eval_similarity, score_images_ocf
import exp_eb_lda_v2 as eb
import exp_linear_lda_poisson as lin
import v5_core as cks

CACHE = Path(__file__).resolve().parent / "exp_cache"


def quick_m(sim):
    diag = np.diag(sim)[:, None]
    ranks = (sim > diag).sum(axis=1) + 1
    return float((ranks == 1).mean()), float((ranks <= 5).mean()), float((1.0 / ranks).mean())


def joint_em_align(
    mu_init: torch.Tensor,
    Sig_reg: torch.Tensor,
    X_te_init: np.ndarray,
    prior_sim_np: np.ndarray,
    w_prior: float = 0.25,
    n_iters: int = 8,
    beta_start: float = 1.8,
    beta_step: float = 0.45,
    align_type: str = "diag_affine",
    lam: float = 1000.0,
    blend: float = 0.65,
    update_mu: float = 0.25,
    conf_pow: float = 1.0,
    return_X: bool = False,
):
    """Joint Multi-Model Unsupervised EM!
    Seeds & regularizes the Sinkhorn doubly-stochastic posterior P^(k) with `prior_sim_np`
    (from our diverse deep model swarm!), while fitting cross-day neural alignment
    (`diag_affine` or `ridge`) AND transductive template update `mu_cur`!
    """
    D = X_te_init.shape[1]
    with torch.no_grad():
        X0 = torch.as_tensor(X_te_init, dtype=torch.float32, device=DEVICE)
        X = X0.clone()
        mu_cur = mu_init.clone()
        Sp = torch.as_tensor(cks.zrow(prior_sim_np), dtype=torch.float32, device=DEVICE)

        for it in range(n_iters):
            W = torch.linalg.solve(Sig_reg, mu_cur.T)
            b = -0.5 * (mu_cur * W.T).sum(dim=1)
            S = X @ W + b[None, :]
            Sz = (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True).clamp_min(1e-6)
            # Anneal prior weight slightly downward as aligned EB-LDA surpasses initial deep sim!
            wp = w_prior * (0.85 ** it)
            S_comb = (1.0 - wp) * Sz + wp * Sp
            if it == n_iters - 1:
                out = S_comb.cpu().numpy()
                return (out, X.cpu().numpy()) if return_X else out

            b_it = beta_start + beta_step * it
            lp = S_comb * b_it
            lp = lp - lp.max()
            for _ in range(40):
                lp = lp - torch.logsumexp(lp, dim=1, keepdim=True)
                lp = lp - torch.logsumexp(lp, dim=0, keepdim=True)
            lp = lp - torch.logsumexp(lp, dim=1, keepdim=True)
            P = torch.exp(lp)

            # Confidence weights (higher power focuses alignment on cleanest matched characters!)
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
                den = (w * Xc.square()).sum(0, keepdim=True) + lam * wsum / len(X0)
                a = (num / den).clamp(0.05, 3.5)
                X = Xc * ((1.0 - blend) + blend * a) + (1.0 - blend) * mx + blend * mm
            elif align_type == "ridge":
                G = (Xc * w).T @ Xc + lam * torch.eye(D, device=DEVICE)
                RHS = (Xc * w).T @ Mc
                A = torch.linalg.solve(G, RHS)
                X = Xc @ ((1.0 - blend) * torch.eye(D, device=DEVICE) + blend * A) + (1.0 - blend) * mx + blend * mm
            else:
                raise ValueError(align_type)

            if update_mu > 0.0:
                mu_s5 = P.T @ X
                mu_cur = (1.0 - update_mu) * mu_init + update_mu * mu_s5


def robust_4rep_avg(x_4rep: np.ndarray, mode: str = "mean"):
    """x_4rep: (2748, 4, D) -> (2748, D) robust fusion across the 4 repeats!"""
    if mode == "mean":
        return x_4rep.mean(axis=1)
    if mode == "median":
        return np.median(x_4rep, axis=1)
    if mode == "trimmed":
        # Drop the single repeat farthest from the per-character median (removes running bursts!)
        med = np.median(x_4rep, axis=1, keepdims=True)
        dist = np.linalg.norm(x_4rep - med, axis=-1)  # (2748, 4)
        keep = np.argsort(dist, axis=1)[:, :3]  # keep 3 closest repeats!
        out = np.take_along_axis(x_4rep, keep[:, :, None], axis=1).mean(axis=1)
        return out
    if mode == "inv_norm":
        # Downweight high-arousal / high-L2-norm burst trials!
        nrm = np.linalg.norm(x_4rep, axis=-1, keepdims=True) + 1e-5
        w = 1.0 / np.sqrt(nrm)
        w = w / w.sum(axis=1, keepdims=True)
        return (x_4rep * w).sum(axis=1)
    raise ValueError(mode)


def quick_dual_mouse_cnn(y1_tr, y2_tr, epochs=55, seed=0):
    """Fast bfloat16 Dual-Mouse 2D CNN 5-fold OOF encoder (~120s instead of 1800s!)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    _, bf, _ = load_images()
    imgs_t = torch.as_tensor(bf[:, None], dtype=torch.float32, device=DEVICE)
    Y1 = torch.as_tensor(y1_tr, dtype=torch.float32, device=DEVICE)
    Y2 = torch.as_tensor(y2_tr, dtype=torch.float32, device=DEVICE)
    oof1 = np.zeros_like(y1_tr, dtype=np.float32)
    oof2 = np.zeros_like(y2_tr, dtype=np.float32)
    perm = np.random.default_rng(seed).permutation(N_IMAGES)
    folds = np.array_split(perm, 5)
    use_bf16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
    import exp_deep_models as dm
    for fi, val_idx in enumerate(folds):
        tr_idx = np.concatenate([folds[j] for j in range(5) if j != fi])
        tr_t = torch.as_tensor(tr_idx, device=DEVICE)
        va_t = torch.as_tensor(val_idx, device=DEVICE)
        m = dm.DualMouseCNNEncoder(y1_tr.shape[1], y2_tr.shape[1]).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.05)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for ep in range(epochs):
            m.train()
            p_tr = tr_t[torch.randperm(len(tr_t), device=DEVICE)]
            for s in range(0, len(p_tr), 128):
                ids = p_tr[s:s + 128]
                x = imgs_t[ids]
                if np.random.rand() < 0.7:
                    x = torch.roll(x, shifts=(np.random.randint(-2, 3), np.random.randint(-2, 3)), dims=(-2, -1))
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    p1, p2 = m(x)
                loss = F.mse_loss(p1.float(), Y1[ids]) + F.mse_loss(p2.float(), Y2[ids])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                p1, p2 = m(imgs_t[va_t])
            oof1[val_idx] = p1.float().cpu().numpy()
            oof2[val_idx] = p2.float().cpu().numpy()
    return oof1, oof2


def main():
    t0 = time.time()
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb_rich = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb_rich, dtype=torch.float32, device=DEVICE)
    Xv = Xv - Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)

    # Check if deep ensemble sims exist for both mice
    has_deep = all((CACHE / f"sim_t2_deep_ens_{m}.npy").exists() for m in ("mice1", "mice2"))
    print(f"Loaded in {time.time()-t0:.1f}s | has_deep_both_mice={has_deep}", flush=True)

    # Build fast Dual-Mouse CNN priors for s4 (save so we reuse across sweeps!)
    p_c1, p_c2 = CACHE / "cnn_prior_t2_s4_m1.npy", CACHE / "cnn_prior_t2_s4_m2.npy"
    mode = "ms_40_250_3bin"
    st2 = {}
    for m in ("mice1", "mice2"):
        feats = [eb.build_ms_feat(data[m][s], mode, "sqrt") for s in range(4)]
        tr2 = [lin.zscore_session(feats[s], clip_val=6.0) for s in range(3)]
        te2_raw = feats[3]
        mu_e2, sig2, nt2 = eb.prep_mu_sigma(tr2)
        st2[m] = (mu_e2, sig2, nt2, te2_raw, tr2)

    if p_c1.exists() and p_c2.exists():
        oof1, oof2 = np.load(p_c1), np.load(p_c2)
    else:
        print("Training fast bf16 Dual-Mouse CNN prior (s4)...", flush=True)
        oof1, oof2 = quick_dual_mouse_cnn(st2["mice1"][0].cpu().numpy(), st2["mice2"][0].cpu().numpy(), epochs=60, seed=7)
        np.save(p_c1, oof1); np.save(p_c2, oof2)
        print(f"  CNN prior done ({time.time()-t0:.1f}s)", flush=True)
    cnn_p = {"mice1": torch.as_tensor(oof1, device=DEVICE), "mice2": torch.as_tensor(oof2, device=DEVICE)}

    # 1. Test Robust 4-Repeat Fusion (mean vs median vs trimmed vs inv_norm!)
    print("\n=== 1. ROBUST 4-REPEAT FUSION ON TASK 2 (s4, EB-LDA CNN+Ridge) ===", flush=True)
    mu_sig = {}
    for rmode in ["mean", "median", "trimmed", "inv_norm"]:
        r2 = []
        for m in ("mice1", "mice2"):
            mu_e2, sig2, nt2, te2_raw, _ = st2[m]
            te2 = lin.zscore_unsupervised(robust_4rep_avg(te2_raw, rmode), clip_val=6.0)
            mp = 0.35 * eb.loo_ridge_svd(U_v, S_v, mu_e2, 100.0) + 0.65 * cnn_p[m]
            s, mu, Sig = eb.lda_with_prior(mu_e2, sig2, nt2, mp, te2, eb_scale=0.8, shrink_cov=0.5, return_all=True)
            r2.append(quick_m(s))
            if rmode == "mean":
                mu_sig[m] = (mu, Sig, te2)
        print(f"  4-rep fusion={rmode:8s} | T2 Top1={np.mean([x[0] for x in r2]):.1%} (m1={r2[0][0]:.1%} m2={r2[1][0]:.1%}) Top5={np.mean([x[1] for x in r2]):.1%}", flush=True)

    # 2. Push JOINT EM (deep_ens + EB-LDA[CNN+Ridge])!
    print("\n=== 2. JOINT MULTI-MODEL UNSUPERVISED EM (Task 2 s4!) ===", flush=True)
    priors = {}
    for m in ("mice1", "mice2"):
        dp = CACHE / f"sim_t2_deep_ens_{m}.npy"
        if dp.exists():
            priors[m] = np.load(dp)
        else:
            # Fallback to raw EB-LDA
            mu, Sig, te2 = mu_sig[m]
            priors[m] = eb.lda_with_prior(st2[m][0], st2[m][1], st2[m][2],
                                          0.35 * eb.loo_ridge_svd(U_v, S_v, st2[m][0], 100.0) + 0.65 * cnn_p[m],
                                          te2, eb_scale=0.8, shrink_cov=0.5)

    best_j = (0,)
    for wp in ([0.0, 0.25, 0.40, 0.55] if has_deep else [0.0]):
        for atype in ["diag_affine", "ridge"]:
            for blend in [0.55, 0.75, 0.90, 1.0]:
                for umu in [0.15, 0.25, 0.35]:
                    for n_it in [8, 12]:
                        r2, sims = [], {}
                        for m in ("mice1", "mice2"):
                            mu, Sig, te2 = mu_sig[m]
                            s_out = joint_em_align(
                                mu, Sig, te2, priors[m],
                                w_prior=wp, n_iters=n_it, beta_start=1.8, beta_step=0.45,
                                align_type=atype, lam=1000.0, blend=blend, update_mu=umu, conf_pow=1.0,
                            )
                            r2.append(quick_m(s_out))
                            sims[m] = s_out
                        sc_m = np.mean([x[0] for x in r2])
                        if sc_m > best_j[0]:
                            best_j = (sc_m, np.mean([x[1] for x in r2]), wp, atype, blend, umu, n_it, r2[0][0], r2[1][0])
                            for m in ("mice1", "mice2"):
                                np.save(CACHE / f"sim_t2_joint_em_{m}.npy", sims[m])
                        if sc_m >= 0.22:
                            print(f"  JEM wp={wp:.2f} {atype:11s} b={blend:.2f} umu={umu:.2f} it={n_it:2d} | T2 Top1={sc_m:.1%} (m1={r2[0][0]:.1%} m2={r2[1][0]:.1%}) Top5={np.mean([x[1] for x in r2]):.1%}", flush=True)
    print(f"\n>>> BEST JOINT EM: {best_j}", flush=True)

    # 3. Exact Official CUDA OCF on BEST Joint EM (all 2,748 or 1,000 stratified images)!
    print("\n=== 3. EXACT OFFICIAL CUDA OCF (Task 2 s4, 1,000 stratified images) ===", flush=True)
    ocfs_raw, ocfs_sh, ocfs_hu = [], [], []
    for m in ("mice1", "mice2"):
        s = np.load(CACHE / f"sim_t2_joint_em_{m}.npy")
        r_raw = eval_similarity(s, assign=None, ocf_n=1000)
        p = cks.sinkhorn_log(cks.zrow(s), beta=3.0, n_iter=80, device=DEVICE)
        r_sh = eval_similarity(s, assign=np.argmax(p, 1), ocf_n=1000)
        _, hu = linear_sum_assignment(-p)
        r_hu = eval_similarity(s, assign=hu, ocf_n=1000)
        print(f"  {m}: Raw={r_raw['top1']:.1%}/OCF={r_raw['ocf']:.2f} | SinkArg={r_sh['top1']:.1%}/OCF={r_sh['ocf']:.2f} | SinkHung={r_hu['top1']:.1%}/OCF={r_hu['ocf']:.2f}", flush=True)
        ocfs_raw.append(r_raw["ocf"]); ocfs_sh.append(r_sh["ocf"]); ocfs_hu.append(r_hu["ocf"])
    print(f">>> MEAN T2 OCF (baseline=29.98, target>=39.98!): Raw={np.mean(ocfs_raw):.2f} | SinkArg={np.mean(ocfs_sh):.2f} | SinkHung={np.mean(ocfs_hu):.2f}", flush=True)

    # 4. Also check Task 3 ensemble if deep_ens exists!
    if all((CACHE / f"sim_t3_deep_ens_{m}.npy").exists() for m in ("mice1", "mice2")):
        print("\n=== 4. TASK 3 ENSEMBLE (Deep Swarm + EB-LDA[CNN+Ridge]) ===", flush=True)
        for wd in [0.3, 0.5, 0.65, 0.8]:
            r3 = []
            for m in ("mice1", "mice2"):
                s_d = cks.zrow(np.load(CACHE / f"sim_t3_deep_ens_{m}.npy"))
                s_e = cks.zrow(np.load(CACHE / f"sim_t3_eblda_{m}.npy"))
                s = wd * s_d + (1 - wd) * s_e
                r3.append(quick_m(s))
            print(f"  T3 blend wd={wd:.2f} | Top1={np.mean([x[0] for x in r3]):.1%} (m1={r3[0][0]:.1%} m2={r3[1][0]:.1%}) Top5={np.mean([x[1] for x in r3]):.1%}", flush=True)


if __name__ == "__main__":
    main()
