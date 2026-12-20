"""Swarm of genuinely diverse deep decoder families for Task 2 (s4) & Task 3 (s1r3):
  1. AnchoredHybrid-Conv (Full 2748-way anchored softmax + CLIP + Aux + Day-Pair loss)
  2. AnchoredHybrid-Transformer (Bidirectional temporal Transformer + 2748-way anchored softmax)
  3. CLIP-v2 (40-250ms, Anscombe sqrt, rich contour+desc visual targets, Day-Pair loss, EMA)
  4. Multi-scale Direct Neural Classifier (Cross-Entropy + OCF soft-target smoothing!)
  5. Saves all (2748, 2748) similarity matrices to exp_cache/ for ensembling & EM & OCF decoding!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from bench import DEVICE, N_IMAGES, N_UNITS, load_images
import exp_deep_models as dm
import sec24_contour as sc
import v5_core as cks

CACHE = Path(__file__).resolve().parent / "exp_cache"


def build_psth_v2(c5: np.ndarray, t_start_bin: int = 8, transform: str = "sqrt"):
    """Build denoised 40-250ms multi-scale PSTH features:
    c5: (..., U, 50) -> flat (..., U*15), seq (..., U, T_seq)
    Uses Anscombe sqrt (variance-stabilized) & drops noisy 0-40ms carryover (t_start_bin=8)!
    """
    def tr(x):
        if transform == "sqrt":
            return np.sqrt(np.maximum(x, 0.0) + 0.375)
        return np.log1p(np.maximum(x, 0.0))

    sh = c5.shape[:-2]
    U = c5.shape[-2]
    cl = c5[..., t_start_bin:]  # (..., U, 42) for t_start=8 (40..250ms)
    # Multi-scale sums: total + 3 phases (40-100, 100-170, 170-250) + 6x35ms + 0-40ms baseline
    bt = tr(cl.sum(-1, keepdims=True))
    b_early_base = tr(c5[..., :t_start_bin].sum(-1, keepdims=True))  # lets network regress arousal!
    b3 = np.concatenate([
        tr(c5[..., 8:20].sum(-1, keepdims=True)),
        tr(c5[..., 20:34].sum(-1, keepdims=True)),
        tr(c5[..., 34:50].sum(-1, keepdims=True)),
    ], axis=-1)
    b6 = tr(cl.reshape(*sh, U, 6, 7).sum(-1)) if cl.shape[-1] == 42 else tr(cl[..., :40].reshape(*sh, U, 5, 8).sum(-1))
    # Also 10ms smoothed PSTH for conv/transformer seq (21 bins for 40..250ms!)
    c10 = cl.reshape(*sh, U, 21, 2).sum(-1)
    psth_seq = tr(gaussian_filter1d(c10, sigma=1.0, axis=-1))
    # Extra pooled 30ms bins
    psth_coarse = tr(gaussian_filter1d(c10, sigma=2.5, axis=-1))[..., 1::3]  # 7 bins
    flat = np.concatenate([b_early_base, bt, b3, b6, psth_coarse], axis=-1).reshape(*sh, -1).astype(np.float32)
    return flat, psth_seq.astype(np.float32)


def zscore_pair(X_tr, X_te=None, clip=6.0, is_seq: bool = False):
    if X_tr.ndim == 2 or (X_tr.ndim == 3 and is_seq):
        mu = X_tr.mean(0, keepdims=True)
        sd = np.maximum(X_tr.std(0, keepdims=True), 1e-5)
    elif X_tr.ndim == 3:
        # (N, R, D) flat -> reduce over (N, R)
        mu = X_tr.reshape(-1, X_tr.shape[-1]).mean(0, keepdims=True)
        sd = np.maximum(X_tr.reshape(-1, X_tr.shape[-1]).std(0, keepdims=True), 1e-5)
    elif X_tr.ndim == 4:
        # (N, R, U, T) -> reduce over (N, R)
        mu = X_tr.reshape(-1, X_tr.shape[-2], X_tr.shape[-1]).mean(0, keepdims=True)
        sd = np.maximum(X_tr.reshape(-1, X_tr.shape[-2], X_tr.shape[-1]).std(0, keepdims=True), 1e-5)
    else:
        raise ValueError(X_tr.shape)
    Zt = np.clip((X_tr - mu) / sd, -clip, clip).astype(np.float32)
    if X_te is None:
        return Zt
    Ze = np.clip((X_te - mu) / sd, -clip, clip).astype(np.float32)
    return Zt, Ze


def zscore_unsup(X, clip=6.0):
    mu = X.mean(0, keepdims=True)
    sd = np.maximum(X.std(0, keepdims=True), 1e-5)
    return np.clip((X - mu) / sd, -clip, clip).astype(np.float32)


def get_rich_targets():
    _, bf, _ = load_images()
    img_desc, quad, p4, lay, _ = cks.compute_visual_targets(bf, DEVICE)
    with torch.no_grad():
        cf8 = sc.contour_features(torch.as_tensor(bf[:, None], device=DEVICE), grid=8).cpu()
        cf4 = sc.contour_features(torch.as_tensor(bf[:, None], device=DEVICE), grid=4).cpu()
    # Combine standardized descriptor + contour features!
    d1 = (img_desc - img_desc.mean(0)) / (img_desc.std(0) + 1e-5)
    d2 = (cf8 - cf8.mean(0)) / (cf8.std(0) + 1e-5)
    d3 = (cf4 - cf4.mean(0)) / (cf4.std(0) + 1e-5)
    # PCA compress to 1536 clean dims for fast img_enc!
    X_cat = torch.cat([d1 / np.sqrt(d1.shape[1]), d2 / np.sqrt(d2.shape[1]), d3 / np.sqrt(d3.shape[1])], dim=1).to(DEVICE)
    with torch.no_grad():
        U, S, _ = torch.linalg.svd(X_cat, full_matrices=False)
        img_rich = (U[:, :1024] * S[:1024])
        img_rich = (img_rich - img_rich.mean(0)) / (img_rich.std(0) + 1e-5)
    qm, qsd = quad.mean(0, keepdims=True), quad.std(0, keepdims=True) + 1e-5
    quad_t = ((quad - qm) / qsd).to(DEVICE)
    lm, lsd = lay.mean(0, keepdims=True), lay.std(0, keepdims=True) + 1e-5
    lay_t = ((lay - lm) / lsd).to(DEVICE)
    return img_rich.contiguous(), quad_t, lay_t, ((img_desc - img_desc.mean(0)) / (img_desc.std(0) + 1e-5)).to(DEVICE)


def build_ocf_soft_targets(tau: float = 18.0, eps_smooth: float = 0.08):
    """Build (2748, 2748) OCF-aware soft target matrix: q(j|i) mixes true class i with
    high-OCF visual neighbors so errors STILL score high OCF!
    """
    p = CACHE / "ocf_mat_feat8.npy"
    if not p.exists():
        _, bf, _ = load_images()
        with torch.no_grad():
            f = sc.contour_features(torch.as_tensor(bf[:, None], device=DEVICE), grid=8)
            mat = (f @ f.T).cpu().numpy().astype(np.float32)
        np.save(p, mat)
    else:
        mat = np.load(p)
    # Soft distribution over neighbors (zero out diagonal in neighbor part)
    M = torch.as_tensor(mat, dtype=torch.float32, device=DEVICE)
    M_off = M.clone()
    M_off.fill_diagonal_(-1e9)
    Q = F.softmax(M_off * tau, dim=1)
    return Q


def train_clip_v2(tr_fl_avg, tr_sq_avg, tr_fl_s, tr_sq_s, img_t, quad_t, lay_t,
                  n_units, arch="resmlp_conv", use_sa=True, cd_aug=False,
                  day_pair_w=0.4, ocf_smooth=0.0, ocf_Q=None,
                  epochs=75, seed=42, val_tuple=None, label_smooth=0.05,
                  ce_w=1.0, clip_w=0.5, delta_wd=0.05, single_prob=0.5):
    """Unified trainer supporting:
      - Full 2748-way anchored CE + CLIP + Day-Pair invariance + OCF-neighbor soft targets!
      - Task 3 focus: controllable `single_prob` so single-trial encoder gets MORE real 1-trial data!
    """
    dm.set_seed(seed)
    n_sess = len(tr_fl_avg)
    flat_dim = tr_fl_avg[0].shape[-1]
    n_tbins = tr_sq_avg[0].shape[-1]
    m = dm.AnchoredHybridNet(
        flat_dim=flat_dim, n_units=n_units, n_tbins=n_tbins, img_dim=img_t.shape[1],
        n_sessions=n_sess, emb_dim=384, hidden=768,
        use_session_adapter=use_sa, arch=arch, dropout=0.45,
    ).to(DEVICE)

    ema_state = None
    ema_decay = 0.95
    other_params = [p for n, p in m.named_parameters() if n != "cls_delta"]
    opt = torch.optim.AdamW([
        {"params": other_params, "weight_decay": 0.08},
        {"params": [m.cls_delta], "weight_decay": delta_wd},
    ], lr=1.5e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    use_bf16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
    rng = np.random.default_rng(seed)

    for ep in range(1, epochs + 1):
        m.train()
        for sid_int in rng.permutation(n_sess):
            sid_int = int(sid_int)
            perm = torch.randperm(N_IMAGES, device=DEVICE)
            use_single = (rng.random() < single_prob)
            R_s = tr_fl_s[sid_int].shape[1]
            r_choice = torch.randint(0, R_s, (N_IMAGES,), device=DEVICE)
            other_sids = [j for j in range(n_sess) if j != sid_int]

            for s in range(0, N_IMAGES, 256):
                c_ids = perm[s:s + 256]
                B = len(c_ids)
                if B < 2:
                    continue
                if use_single:
                    r_ids = r_choice[c_ids]
                    xf = tr_fl_s[sid_int][c_ids, r_ids] + 0.25 * torch.randn(B, flat_dim, device=DEVICE)
                    xs = tr_sq_s[sid_int][c_ids, r_ids] + 0.25 * torch.randn(B, n_units, n_tbins, device=DEVICE)
                else:
                    xf = tr_fl_avg[sid_int][c_ids] + 0.20 * torch.randn(B, flat_dim, device=DEVICE)
                    xs = tr_sq_avg[sid_int][c_ids] + 0.20 * torch.randn(B, n_units, n_tbins, device=DEVICE)

                if cd_aug:
                    keep = (torch.rand(B, n_units, device=DEVICE) >= 0.04).float() / 0.96
                    gain = torch.empty(B, n_units, device=DEVICE).uniform_(0.90, 1.10)
                    bias = torch.randn(B, n_units, device=DEVICE) * 0.10
                    xs = (xs * gain[:, :, None] + bias[:, :, None]) * keep[:, :, None]
                    k_f = flat_dim // n_units
                    xf = (xf * gain.repeat_interleave(k_f, 1) + bias.repeat_interleave(k_f, 1)) * keep.repeat_interleave(k_f, 1)

                sid_t = torch.full((B,), sid_int, dtype=torch.long, device=DEVICE) if use_sa else None
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    u, tr = m.encode_brain(xf, xs, sid_t)
                    v_all, w_all = m.get_prototypes(img_t)
                    q_p = m.quad_head(tr)
                    l_p = m.lay_head(tr)

                loss = torch.tensor(0.0, device=DEVICE)
                if ce_w > 0:
                    scale = m.log_scale.exp().clamp(max=45.0)
                    logits_2748 = scale * (u.float() @ w_all.float().T)
                    if ocf_smooth > 0.0 and ocf_Q is not None:
                        log_p = F.log_softmax(logits_2748, dim=1)
                        nll_true = -log_p[torch.arange(B, device=DEVICE), c_ids].mean()
                        nll_ocf = -(ocf_Q[c_ids] * log_p).sum(dim=1).mean()
                        loss = loss + ce_w * ((1.0 - ocf_smooth) * nll_true + ocf_smooth * nll_ocf)
                    else:
                        loss = loss + ce_w * F.cross_entropy(logits_2748, c_ids, label_smoothing=label_smooth)

                if clip_w > 0:
                    ct = m.log_clip_t.exp().clamp(max=50.0)
                    lg_c = ct * (u.float() @ v_all[c_ids].float().T)
                    lbl = torch.arange(B, device=DEVICE)
                    loss = loss + clip_w * 0.5 * (F.cross_entropy(lg_c, lbl) + F.cross_entropy(lg_c.T, lbl))

                if day_pair_w > 0 and len(other_sids) > 0:
                    sid2 = other_sids[int(rng.integers(len(other_sids)))]
                    xf2 = tr_fl_avg[sid2][c_ids] + 0.20 * torch.randn(B, flat_dim, device=DEVICE)
                    xs2 = tr_sq_avg[sid2][c_ids] + 0.20 * torch.randn(B, n_units, n_tbins, device=DEVICE)
                    sid2_t = torch.full((B,), sid2, dtype=torch.long, device=DEVICE) if use_sa else None
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        u2, _ = m.encode_brain(xf2, xs2, sid2_t)
                    ct = m.log_clip_t.exp().clamp(max=50.0)
                    lg_d = ct * (u.float() @ u2.float().T)
                    lbl = torch.arange(B, device=DEVICE)
                    loss = loss + day_pair_w * 0.5 * (F.cross_entropy(lg_d, lbl) + F.cross_entropy(lg_d.T, lbl))

                loss = loss + 0.15 * F.mse_loss(q_p.float(), quad_t[c_ids]) + 0.15 * F.mse_loss(l_p.float(), lay_t[c_ids])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()
        sch.step()
        if ep >= epochs // 2:
            if ema_state is None:
                ema_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            else:
                for k, v in m.state_dict().items():
                    if v.is_floating_point():
                        ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)

    if ema_state is not None:
        m.load_state_dict(ema_state)
    m.eval()
    xf_v, xs_v, sid_v = val_tuple
    with torch.no_grad():
        u_v, _ = m.encode_brain(xf_v, xs_v, sid_v)
        v_all, w_all = m.get_prototypes(img_t)
        sim_w = (u_v @ w_all.T).cpu().numpy().astype(np.float32)
        sim_v = (u_v @ v_all.T).cpu().numpy().astype(np.float32)
    return sim_w, sim_v, m


def quick_m(sim):
    diag = np.diag(sim)[:, None]
    ranks = (sim > diag).sum(axis=1) + 1
    return float((ranks == 1).mean()), float((ranks <= 5).mean()), float((1.0 / ranks).mean())


def main():
    t0 = time.time()
    img_rich, quad_t, lay_t, img_desc = get_rich_targets()
    ocf_Q = build_ocf_soft_targets(tau=22.0)
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    print(f"Loaded in {time.time()-t0:.1f}s | img_rich={tuple(img_rich.shape)}", flush=True)

    # Model swarm specs (genuinely diverse architectures + objectives + seeds!)
    t2_specs = [
        ("t2_hyb_conv_s1",  dict(arch="resmlp_conv", ce_w=1.0, clip_w=0.5, day_pair_w=0.4, ocf_smooth=0.0,  delta_wd=0.05, single_prob=0.35, epochs=60, seed=11)),
        ("t2_hyb_tf_s2",    dict(arch="resmlp_tf",   ce_w=1.0, clip_w=0.5, day_pair_w=0.4, ocf_smooth=0.0,  delta_wd=0.05, single_prob=0.35, epochs=60, seed=22)),
        ("t2_clip_dp_s3",   dict(arch="resmlp_conv", ce_w=0.0, clip_w=1.0, day_pair_w=0.6, ocf_smooth=0.0,  delta_wd=0.10, single_prob=0.35, epochs=60, seed=33)),
        ("t2_hyb_ocf_s4",   dict(arch="resmlp_conv", ce_w=1.0, clip_w=0.4, day_pair_w=0.3, ocf_smooth=0.25, delta_wd=0.05, single_prob=0.35, epochs=60, seed=44)),
    ]
    t3_specs = [
        ("t3_hyb_conv_s1",  dict(arch="resmlp_conv", ce_w=1.0, clip_w=0.5, day_pair_w=0.2, ocf_smooth=0.0,  delta_wd=0.05, single_prob=0.75, epochs=60, seed=111)),
        ("t3_hyb_tf_s2",    dict(arch="resmlp_tf",   ce_w=1.0, clip_w=0.5, day_pair_w=0.2, ocf_smooth=0.0,  delta_wd=0.05, single_prob=0.75, epochs=60, seed=222)),
        ("t3_clip_dp_s3",   dict(arch="resmlp_conv", ce_w=0.0, clip_w=1.0, day_pair_w=0.3, ocf_smooth=0.0,  delta_wd=0.10, single_prob=0.75, epochs=60, seed=333)),
        ("t3_hyb_ocf_s4",   dict(arch="resmlp_conv", ce_w=1.0, clip_w=0.4, day_pair_w=0.2, ocf_smooth=0.30, delta_wd=0.05, single_prob=0.75, epochs=60, seed=444)),
    ]

    for m in ("mice1", "mice2"):
        U = N_UNITS[m]
        print(f"\n==================== DEEP SWARM: {m.upper()} (U={U}) ====================", flush=True)
        fls, sqs = zip(*[build_psth_v2(data[m][s], t_start_bin=8, transform="sqrt") for s in range(4)])

        # ---- Task 2 CV: s1..s3 -> s4 ----
        tr_fa, tr_sa, tr_fs, tr_ss = [], [], [], []
        for s in range(3):
            tr_fa.append(torch.as_tensor(zscore_pair(fls[s].mean(1)), device=DEVICE))
            tr_sa.append(torch.as_tensor(zscore_pair(sqs[s].mean(1), is_seq=True), device=DEVICE))
            tr_fs.append(torch.as_tensor(zscore_pair(fls[s]), device=DEVICE))
            tr_ss.append(torch.as_tensor(zscore_pair(sqs[s]), device=DEVICE))
        te_fa = torch.as_tensor(zscore_unsup(fls[3].mean(1)), device=DEVICE)
        te_sa = torch.as_tensor(zscore_unsup(sqs[3].mean(1)), device=DEVICE)

        ens_t2 = np.zeros((N_IMAGES, N_IMAGES), dtype=np.float32)
        for name, kw in t2_specs:
            sw, sv, _ = train_clip_v2(
                tr_fa, tr_sa, tr_fs, tr_ss, img_rich, quad_t, lay_t,
                n_units=U, use_sa=False, cd_aug=True, ocf_Q=ocf_Q,
                val_tuple=(te_fa, te_sa, None), **kw,
            )
            sim = sw if kw["ce_w"] > 0 else sv
            np.save(CACHE / f"sim_{name}_{m}.npy", sim)
            ens_t2 += cks.zrow(sim)
            t1, t5, mrr = quick_m(sim)
            print(f"  [{name:16s}] Top1={t1:5.1%} Top5={t5:5.1%} MRR={mrr:.3f} ({time.time()-t0:.0f}s)", flush=True)
        ens_t2 /= len(t2_specs)
        t1, t5, mrr = quick_m(ens_t2)
        print(f"  >>> {m} T2 DEEP ENSEMBLE: Top1={t1:5.1%} Top5={t5:5.1%} MRR={mrr:.3f}", flush=True)
        np.save(CACHE / f"sim_t2_deep_ens_{m}.npy", ens_t2)

        # ---- Task 3 CV: s1(r0..2)+s2..s4 -> s1(r3) ----
        tr_fa, tr_sa, tr_fs, tr_ss = [], [], [], []
        for s in range(4):
            if s == 0:
                zf_a = zscore_pair(fls[0][:, :3].mean(1))
                zq_a = zscore_pair(sqs[0][:, :3].mean(1), is_seq=True)
                zf_s, te_f = zscore_pair(fls[0][:, :3], fls[0][:, 3])
                zq_s, te_q = zscore_pair(sqs[0][:, :3], sqs[0][:, 3])
            else:
                zf_a = zscore_pair(fls[s].mean(1))
                zq_a = zscore_pair(sqs[s].mean(1), is_seq=True)
                zf_s = zscore_pair(fls[s])
                zq_s = zscore_pair(sqs[s])
            tr_fa.append(torch.as_tensor(zf_a, device=DEVICE))
            tr_sa.append(torch.as_tensor(zq_a, device=DEVICE))
            tr_fs.append(torch.as_tensor(zf_s, device=DEVICE))
            tr_ss.append(torch.as_tensor(zq_s, device=DEVICE))
        te_f_t = torch.as_tensor(te_f, device=DEVICE)
        te_q_t = torch.as_tensor(te_q, device=DEVICE)
        sid_0 = torch.zeros(N_IMAGES, dtype=torch.long, device=DEVICE)

        ens_t3 = np.zeros((N_IMAGES, N_IMAGES), dtype=np.float32)
        for name, kw in t3_specs:
            sw, sv, _ = train_clip_v2(
                tr_fa, tr_sa, tr_fs, tr_ss, img_rich, quad_t, lay_t,
                n_units=U, use_sa=True, cd_aug=False, ocf_Q=ocf_Q,
                val_tuple=(te_f_t, te_q_t, sid_0), **kw,
            )
            sim = sw if kw["ce_w"] > 0 else sv
            np.save(CACHE / f"sim_{name}_{m}.npy", sim)
            ens_t3 += cks.zrow(sim)
            t1, t5, mrr = quick_m(sim)
            print(f"  [{name:16s}] Top1={t1:5.1%} Top5={t5:5.1%} MRR={mrr:.3f} ({time.time()-t0:.0f}s)", flush=True)
        ens_t3 /= len(t3_specs)
        t1, t5, mrr = quick_m(ens_t3)
        print(f"  >>> {m} T3 DEEP ENSEMBLE: Top1={t1:5.1%} Top5={t5:5.1%} MRR={mrr:.3f}", flush=True)
        np.save(CACHE / f"sim_t3_deep_ens_{m}.npy", ens_t3)


if __name__ == "__main__":
    main()
