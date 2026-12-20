"""TASK 3 7-FAMILY SUPER-ENSEMBLE (NO double counting, BOTH mice1 & mice2!):
Combines EVERY verified Task 3 breakthrough:
  1. CLIP4 (session-adapted FastDilated + tconv)
  2. HybEns (AnchoredHybrid-Conv + Temporal Transformer + OCF-SoftTarget + CLIP-DP)
  3. BiGRU-5ms (2-model bidirectional GRU on unsmoothed 42-bin 40-250ms spikes)
  4. 4-Prior All-Session EB-LDA (RF + V1Gabor 30-ch + OldFlatCNN + Ridge — OOF corr 0.3775 / 0.4165!)
  5. 5-View Same-Session + Aligned(s1,s2,s3->s0, ridge_to_eye) 4-Prior EB-LDA!
  6. CleanAligned ALL4 (ResConv + ResOnly + OCF-KL, strictly 40-250ms!)
  7. NEW: Fast 6-model Multi-Bin Manifold-Aligned ResOnly-OCF Swarm (ZERO 0-40ms carryover, ~60s total!)
     (3bin / 5bin / 10ms-bins x sqrt/log1p + EarlyReg + OCF-Calibrated KL!)
Saves exp_cache/sim_t3_7fam_ens_{mice1,mice2}.npy and evaluates Sinkhorn + CSLS + Global M_cal + GatedGray!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, N_UNITS, load_images, score_images_ocf
import exp_eb_lda_v2 as eb
import exp_linear_lda_poisson as lin
import exp_task3_s1_breakthrough as t3s
import exp_t3_aligned_clip_and_bigru as t3a
import v5_core as vc

CACHE = Path("exp_cache")


def quick_m(sim):
    r = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return float((r == 1).mean()), float((r <= 5).mean()), float((r <= 20).mean()), float((1.0 / r).mean())


def match_t(p, ref):
    pm, ps = p.mean(0, keepdim=True), p.std(0, keepdim=True).clamp_min(1e-5)
    rm, rs = ref.mean(0, keepdim=True), ref.std(0, keepdim=True).clamp_min(1e-5)
    return (p - pm) / ps * rs + rm


def build_multibin_feat(raw_s, kind="5bin", tr="sqrt"):
    sh = raw_s.shape[:-2]
    def fn(z):
        return np.sqrt(np.maximum(z, 0.0) + 0.375) if tr == "sqrt" else np.log1p(np.maximum(z, 0.0))
    if kind == "5bin":
        parts = [fn(raw_s[..., a:b].sum(-1, keepdims=True)) for a, b in [(8,50),(8,16),(16,24),(24,34),(34,50)]]
    elif kind == "7bin":
        parts = [fn(raw_s[..., a:b].sum(-1, keepdims=True)) for a, b in [(8,50),(8,14),(14,20),(20,26),(26,32),(32,40),(40,50)]]
    elif kind == "3bin_raw":
        parts = [fn(raw_s[..., a:b].sum(-1, keepdims=True)) for a, b in [(8,50),(8,20),(20,34),(34,50)]]
    else:
        raise ValueError(kind)
    return np.concatenate(parts, axis=-1).reshape(*sh, -1).astype(np.float32)


def early_regress_feat(tr_f_list, te_f, raw_s_list, raw_te_mean, tr="sqrt", lam=1500.0):
    def fn(z):
        return np.sqrt(np.maximum(z, 0.0) + 0.375) if tr == "sqrt" else np.log1p(np.maximum(z, 0.0))
    def ex_e(x):
        sh = x.shape[:-2]
        return np.concatenate([fn(x[..., :4].sum(-1, keepdims=True)), fn(x[..., 4:8].sum(-1, keepdims=True))], -1).reshape(*sh, -1).astype(np.float32)
    e_tr = [lin.zscore_session(ex_e(x), clip_val=6.0) for x in raw_s_list]
    e_te = lin.zscore_unsupervised(ex_e(raw_te_mean), clip_val=6.0)
    E = torch.as_tensor(np.concatenate([(e - e.mean(1, keepdims=True)).reshape(-1, e.shape[-1]) for e in e_tr], 0), device=DEVICE)
    L = torch.as_tensor(np.concatenate([(l - l.mean(1, keepdims=True)).reshape(-1, l.shape[-1]) for l in tr_f_list], 0), device=DEVICE)
    W = torch.linalg.solve(E.T @ E + lam * torch.eye(E.shape[1], device=DEVICE), E.T @ L)
    tr_out = [(torch.as_tensor(l, device=DEVICE) - torch.as_tensor(e, device=DEVICE) @ W).cpu().numpy() for e, l in zip(e_tr, tr_f_list)]
    te_out = (torch.as_tensor(te_f, device=DEVICE) - torch.as_tensor(e_te, device=DEVICE) @ W).cpu().numpy()
    return tr_out, te_out


def train_fast_resonly(z_f_list, z_fv, img_d, quad_t, lay_t, M_cal, w_ocf=0.35, epochs=60, seed=0, hid=512):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    use_bf16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
    D = z_fv.shape[1]
    tr_fs = [torch.as_tensor(x, device=DEVICE) for x in z_f_list]
    tr_fa = [x.mean(1) for x in tr_fs]
    xf_v = torch.as_tensor(z_fv, device=DEVICE)
    sid_v = torch.zeros(N_IMAGES, dtype=torch.long, device=DEVICE)
    dummy_s = torch.zeros((1, 1, 1), device=DEVICE)

    net = t3a.CleanAlignedResCLIP(1, D, img_d.shape[1], use_seq=False, emb_dim=256, n_sessions=4, hid=hid).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=0.12)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(1, epochs + 1):
        net.train()
        s_order = list(rng.permutation(4))
        if ep % 2 == 0:
            s_order.append(0)
        for sid in s_order:
            sid = int(sid)
            perm = torch.randperm(N_IMAGES, device=DEVICE)
            use_single = (rng.random() < 0.78)
            R_s = tr_fs[sid].shape[1]
            rc = torch.randint(0, R_s, (N_IMAGES,), device=DEVICE)
            for st in range(0, N_IMAGES, 256):
                c = perm[st:st+256]
                if len(c) < 2: continue
                if use_single:
                    xf = tr_fs[sid][c, rc[c]] + 0.35 * torch.randn(len(c), D, device=DEVICE)
                else:
                    xf = tr_fa[sid][c] + 0.25 * torch.randn(len(c), D, device=DEVICE)
                sid_t = torch.full((len(c),), sid, dtype=torch.long, device=DEVICE)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    u, qp, lp = net.encode_brain(xf, dummy_s, sid_t)
                    v = net.encode_img(img_d[c])
                lg = net.log_temp.exp().clamp(max=50.0) * (u.float() @ v.float().T)
                lb = torch.arange(len(c), device=DEVICE)
                loss = 0.5 * (F.cross_entropy(lg, lb) + F.cross_entropy(lg.T, lb))
                loss += 0.25 * F.mse_loss(qp.float(), quad_t[c]) + 0.20 * F.mse_loss(lp.float(), lay_t[c])
                if w_ocf > 0:
                    soft_t = F.softmax(M_cal[c][:, c] * 8.0, dim=1)
                    loss_kl = F.kl_div(F.log_softmax(lg, dim=1), soft_t, reduction="batchmean")
                    loss = (1.0 - w_ocf) * loss + w_ocf * loss_kl
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sch.step()
    net.eval()
    with torch.no_grad():
        u_v, _, _ = net.encode_brain(xf_v, dummy_s, sid_v)
        v_all = net.encode_img(img_d)
        return vc.zrow((u_v @ v_all.T).cpu().numpy())


def main():
    t0 = time.time()
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    _, bf, _ = load_images()
    img_desc_raw, quad_raw, _, lay_raw, _ = vc.compute_visual_targets(bf, DEVICE)
    def std_t(t):
        return ((t - t.mean(0, keepdims=True)) / (t.std(0, keepdims=True) + 1e-5)).to(DEVICE)
    img_d, quad_t, lay_t = std_t(img_desc_raw), std_t(quad_raw), std_t(lay_raw)
    M_cal = torch.as_tensor(np.load(CACHE / "ocf_mat_calibrated.npy"), dtype=torch.float32, device=DEVICE)
    M_cal.fill_diagonal_(1.0)

    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE); Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)

    fams = {}
    for m in ("mice1", "mice2"):
        tag = "m1" if m == "mice1" else "m2"
        raw = data[m]
        print(f"\n==================== {m.upper()} 7-FAMILY BUILD ====================", flush=True)

        # Family 7: NEW 6-model Ultra-Fast Multi-Bin Manifold-Aligned ResOnly-OCF Swarm!
        lam = 1000.0 if m == "mice1" else 2000.0
        res_sims = []
        raw_s_list = [raw[0, :, :3]] + [raw[s] for s in range(1, 4)]
        for kind, tr, use_er, w_ocf, seed in [
            ("5bin",     "sqrt",  True,  0.35, 10),
            ("5bin",     "log1p", True,  0.00, 20),
            ("7bin",     "sqrt",  True,  0.35, 30),
            ("7bin",     "sqrt",  False, 0.25, 40),
            ("3bin_raw", "sqrt",  True,  0.35, 50),
            ("3bin_raw", "log1p", False, 0.00, 60),
        ]:
            f0 = lin.zscore_session(build_multibin_feat(raw[0, :, :3], kind, tr), clip_val=6.0)
            fv = lin.zscore_unsupervised(build_multibin_feat(raw[0, :, 3], kind, tr), clip_val=6.0)
            f_oth = [lin.zscore_session(build_multibin_feat(raw[s], kind, tr), clip_val=6.0) for s in range(1, 4)]
            f_list = [f0] + [t3a.align_oof_ridge_to_eye(x, f0, lam=lam) for x in f_oth]
            if use_er:
                f_list, fv = early_regress_feat(f_list, fv, raw_s_list, raw[0, :, 3], tr=tr, lam=1500.0)
            sm = train_fast_resonly(f_list, fv, img_d, quad_t, lay_t, M_cal, w_ocf=w_ocf, epochs=60, seed=seed, hid=512)
            t1, t5, t20, mrr = quick_m(sm)
            print(f"  [Res6 {kind:8s} {tr:5s} er={int(use_er)} ocf={w_ocf:.2f}] Top1={t1:.2%} Top5={t5:.2%} Top20={t20:.2%} MRR={mrr:.4f}", flush=True)
            res_sims.append(sm)
        s_res6 = sum(res_sims) / len(res_sims)
        np.save(CACHE / f"sim_t3_resonly6_{m}.npy", s_res6)
        print(f"  >>> ResOnly6 Swarm       : Top1={quick_m(s_res6)[0]:.2%} Top5={quick_m(s_res6)[1]:.2%} Top20={quick_m(s_res6)[2]:.2%} MRR={quick_m(s_res6)[3]:.4f}", flush=True)

        # Upgraded 4-Prior All-Session + Aligned(s1..3->s0) + Same-Session EB-LDA!
        rf_p = torch.as_tensor(np.load(CACHE / f"rf_cnn_t3_s1r3_{tag}.npy"), device=DEVICE)
        gab_p = torch.as_tensor(np.load(CACHE / f"v1gabor_t3_s1r3_{tag}.npy"), device=DEVICE)
        old_p = torch.as_tensor(np.load(CACHE / f"oldflat_t3_s1r3_{tag}.npy"), device=DEVICE)
        feats_3 = [eb.build_ms_feat(raw[s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        z0 = lin.zscore_session(feats_3[0][:, :3], clip_val=6.0)
        zv = lin.zscore_unsupervised(feats_3[0][:, 3], clip_val=6.0)
        z_oth = [lin.zscore_session(feats_3[s], clip_val=6.0) for s in range(1, 4)]
        z_all_naive = [z0] + z_oth
        z_all_align = [z0] + [t3a.align_oof_ridge_to_eye(x, z0, lam=lam) for x in z_oth]

        def build_4p_eb(tr_l, te_l, eb_s=1.0, sc=0.5):
            mu_e, sig, nt = eb.prep_mu_sigma(tr_l)
            mr = eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0)
            mp4 = 0.30 * match_t(rf_p, mr) + 0.25 * match_t(gab_p, mr) + 0.30 * match_t(old_p, mr) + 0.15 * mr
            return vc.zrow(eb.lda_with_prior(mu_e, sig, nt, mp4, te_l, eb_scale=eb_s, shrink_cov=sc))

        s_4p_naive = build_4p_eb(z_all_naive, zv, 1.0, 0.5)
        s_4p_align = build_4p_eb(z_all_align, zv, 1.0, 0.5)
        # Same-session 5-view with 4-prior!
        mv = []
        for mode, tr, se, sp, u4 in [
            ("ms_40_250_3bin", "sqrt",  True, False, True),
            ("ms_40_250_3bin", "log1p", True, False, True),
            ("ms_40_250_3bin", "sqrt",  True, True,  True),
            ("ms_50_250_4bin", "sqrt",  True, False, False),
            ("late_40_250_1bin", "sqrt", True, False, False),
        ]:
            # Build combined 4-prior in tensor
            if u4:
                p4_c = 0.35 * rf_p + 0.30 * gab_p + 0.35 * old_p
            else:
                p4_c = None
            (ss, _, _), _ = t3s.build_same_sess_eblda(
                raw, 0, U_v, S_v, mode=mode, tr=tr, eb_scale=1.0, sc=0.5,
                sub_early=se, sub_pop=sp, cnn_prior=p4_c, w_cnn=0.55,
            )
            mv.append(vc.zrow(ss))
        s_sm4 = sum(mv) / len(mv)
        s_lda = 0.30 * s_4p_naive + 0.35 * s_4p_align + 0.35 * s_sm4

        s_c4 = vc.zrow(np.load(CACHE / f"sim_t3_clip4_{m}.npy"))
        s_hyb = vc.zrow(np.load(CACHE / f"sim_t3_deep_ens_{m}.npy"))
        s_gru = vc.zrow(np.load(CACHE / f"sim_t3_bigru2_{m}.npy"))
        s_ca4 = vc.zrow(np.load(CACHE / f"sim_t3_aligned_all4_{m}.npy"))

        fams[m] = (s_c4, s_hyb, s_gru, s_lda, s_ca4, vc.zrow(s_res6))
        print(f"  --- {m} ALL FAMILIES ---", flush=True)
        for nm, sx in [("CLIP4", s_c4), ("HybEns", s_hyb), ("BiGRU5ms", s_gru), ("4P-LDA+Al", s_lda), ("CleanAl4", s_ca4), ("ResOnly6", s_res6)]:
            t1, t5, t20, mrr = quick_m(sx)
            print(f"    {nm:10s}: Top1={t1:.2%} Top5={t5:.2%} Top20={t20:.2%} MRR={mrr:.4f}", flush=True)

    print("\n=== CLEAN WEIGHT COMPARISON (MEAN ACROSS BOTH MICE — NO OVERFITTING!) ===", flush=True)
    best = (0.0,)
    for wc, wh, wg, wl, wa, wr in [
        (0.20, 0.16, 0.10, 0.22, 0.14, 0.18),
        (0.20, 0.15, 0.10, 0.20, 0.15, 0.20),
        (0.18, 0.15, 0.10, 0.20, 0.15, 0.22),
        (0.18, 0.14, 0.08, 0.20, 0.16, 0.24),
        (0.22, 0.16, 0.10, 0.22, 0.12, 0.18),
        (0.15, 0.15, 0.10, 0.20, 0.15, 0.25),
    ]:
        rs = []
        for m in ("mice1", "mice2"):
            s_c4, s_hyb, s_gru, s_lda, s_ca4, s_res6 = fams[m]
            se = wc * s_c4 + wh * s_hyb + wg * s_gru + wl * s_lda + wa * s_ca4 + wr * s_res6
            rs.append(quick_m(se))
        mt1, mt5, mt20, mmrr = [np.mean([x[i] for x in rs]) for i in range(4)]
        print(f"  w=({wc:.2f},{wh:.2f},{wg:.2f},{wl:.2f},{wa:.2f},{wr:.2f}) | m1={rs[0][0]:.2%}/MRR={rs[0][3]:.4f} m2={rs[1][0]:.2%}/MRR={rs[1][3]:.4f} | MEAN T1={mt1:.2%} T5={mt5:.2%} T20={mt20:.2%} MRR={mmrr:.4f}", flush=True)
        if mmrr > best[0]:
            best = (mmrr, (wc, wh, wg, wl, wa, wr))

    wc, wh, wg, wl, wa, wr = best[1]
    print(f"\n>>> SAVING BEST 7-FAM ENSEMBLE w={best[1]} AND SCORING OFFICIAL CUDA OCF (1,000 imgs!)...", flush=True)
    idx = np.linspace(0, N_IMAGES - 1, 1000, dtype=int)
    ocfs_raw, ocfs_sh = [], []
    for m in ("mice1", "mice2"):
        s_c4, s_hyb, s_gru, s_lda, s_ca4, s_res6 = fams[m]
        se = wc * s_c4 + wh * s_hyb + wg * s_gru + wl * s_lda + wa * s_ca4 + wr * s_res6
        np.save(CACHE / f"sim_t3_7fam_ens_{m}.npy", se)
        sel_r = np.argmax(se, 1)
        P_sh = vc.sinkhorn_log(vc.zrow(se), beta=3.5, n_iter=80, device=DEVICE)
        sel_s = np.argmax(P_sh, 1)
        oraw = score_images_ocf(bf[sel_r[idx]], idx)
        osh = score_images_ocf(bf[sel_s[idx]], idx)
        ocfs_raw.append(oraw); ocfs_sh.append(osh)
        print(f"  {m:5s} | Raw Top1={(sel_r==np.arange(N_IMAGES)).mean():.2%} OCF(1k)={oraw:.2f} | SH3.5 Top1={(sel_s==np.arange(N_IMAGES)).mean():.2%} OCF(1k)={osh:.2f}", flush=True)
    print(f"  MEAN  | Raw={np.mean(ocfs_raw):.2f} | SH3.5={np.mean(ocfs_sh):.2f} (vs baseline 20.44: {np.mean(ocfs_sh)-20.44:+.2f}!)", flush=True)
    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
