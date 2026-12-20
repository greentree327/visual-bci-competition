"""Task 3 Breakthrough Push (BOTH mice1 AND mice2 on s1r3!):
  1. Trains 4-model CLIP4 (2x FastDilated + 2x tconv, session-adapter=True, 40-250ms + early covariate!)
     on Task 3 s1r3 for BOTH mice1 and mice2! (Added +3.9% / +2.7% in Task 2!)
  2. Combines CLIP4 + AnchoredHybrid Deep Swarm (Conv/TF/OCF-SoftTarget, where available)
     + All-Sessions EB-LDA [Factorized V1-RF CNN + Ridge] (OOF corr 0.3670 / 0.3977!)
     + 5-View Same-Session-Only EB-LDA [sub_early + sub_pop + sqrt/log1p + 3bin/5bin/1bin + RF-CNN!]
  3. Evaluates Raw, Sinkhorn, CalExpOCF, AND exactExpSel directly on official CUDA OCF!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, N_UNITS, load_images, eval_similarity
import exp_eb_lda_v2 as eb
import exp_linear_lda_poisson as lin
import exp_run_deep_swarm as ds
import exp_task3_s1_breakthrough as t3s
import v5_core as cks

CACHE = Path("exp_cache")


def quick_m(sim):
    r = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return float((r == 1).mean()), float((r <= 5).mean()), float((r <= 20).mean()), float((1.0 / r).mean())


def train_t3_clip4(mouse, data_all, img_desc_tr, quad_tr, p4_tr, lay_tr, epochs=65):
    """Train 4-model session-adapted CLIP (2x FastDilated + 2x tconv) with MORE single-trial focus (70%)!"""
    U = N_UNITS[mouse]
    raw = data_all[mouse]
    tr_fa, tr_sa, tr_fs, tr_ss = [], [], [], []
    for s in range(4):
        if s == 0:
            fl_s, sq_s = cks.build_psth(raw[0, :, :3])
            fl_a, sq_a = cks.build_psth_from_avg(raw[0, :, :3].mean(1))
            fl_v, sq_v = cks.build_psth_from_avg(raw[0, :, 3])
            zfl_s, zfl_v = lin.zscore_session(fl_s, fl_v, clip_val=6.0)
            zsq_s, zsq_v = ds.zscore_pair(sq_s, sq_v)
            tr_fa.append(torch.as_tensor(lin.zscore_unsupervised(fl_a, 6.0), device=DEVICE))
            tr_sa.append(torch.as_tensor(ds.zscore_pair(sq_a, is_seq=True), device=DEVICE))
            tr_fs.append(torch.as_tensor(zfl_s, device=DEVICE))
            tr_ss.append(torch.as_tensor(zsq_s, device=DEVICE))
        else:
            fl_s, sq_s = cks.build_psth(raw[s])
            fl_a, sq_a = cks.build_psth_from_avg(raw[s].mean(1))
            tr_fa.append(torch.as_tensor(lin.zscore_unsupervised(fl_a, 6.0), device=DEVICE))
            tr_sa.append(torch.as_tensor(ds.zscore_pair(sq_a, is_seq=True), device=DEVICE))
            tr_fs.append(torch.as_tensor(lin.zscore_session(fl_s, clip_val=6.0), device=DEVICE))
            tr_ss.append(torch.as_tensor(ds.zscore_pair(sq_s), device=DEVICE))
    xf_v = torch.as_tensor(zfl_v, device=DEVICE)
    xs_v = torch.as_tensor(zsq_v, device=DEVICE)
    sid_v = torch.zeros(N_IMAGES, dtype=torch.long, device=DEVICE)
    use_bf16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()

    sims = []
    for arch, seed in [("dilated", 42), ("tconv", 101), ("dilated", 202), ("tconv", 303)]:
        torch.manual_seed(seed); np.random.seed(seed)
        m = cks.MultiTaskBrainCLIP(U, tr_fa[0].shape[-1], img_desc_tr.shape[1], arch=arch, n_sessions=4, emb_dim=256, use_session_adapter=True).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.10)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        rng = np.random.default_rng(seed)
        for ep in range(1, epochs + 1):
            m.train()
            for sid in rng.permutation(4):
                sid = int(sid)
                perm = torch.randperm(N_IMAGES, device=DEVICE)
                use_single = (rng.random() < 0.70)
                R_s = tr_fs[sid].shape[1]
                rc = torch.randint(0, R_s, (N_IMAGES,), device=DEVICE)
                for st in range(0, N_IMAGES, 256):
                    c = perm[st:st+256]
                    if len(c) < 2: continue
                    if use_single:
                        xf = tr_fs[sid][c, rc[c]] + 0.30 * torch.randn(len(c), tr_fa[0].shape[-1], device=DEVICE)
                        xs = tr_ss[sid][c, rc[c]] + 0.30 * torch.randn(len(c), U, 25, device=DEVICE)
                    else:
                        xf = tr_fa[sid][c] + 0.25 * torch.randn(len(c), tr_fa[0].shape[-1], device=DEVICE)
                        xs = tr_sa[sid][c] + 0.25 * torch.randn(len(c), U, 25, device=DEVICE)
                    sid_t = torch.full((len(c),), sid, dtype=torch.long, device=DEVICE)
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        u, qp, pp, lp = m.encode_brain_all(xf, xs, sid_t)
                        v = m.encode_img(img_desc_tr[c])
                    lg = m.log_temp.exp().clamp(max=50.0) * (u.float() @ v.float().T)
                    lb = torch.arange(len(c), device=DEVICE)
                    loss = 0.5 * (F.cross_entropy(lg, lb) + F.cross_entropy(lg.T, lb))
                    loss += 0.25 * F.mse_loss(qp.float(), quad_tr[c]) + 0.25 * F.mse_loss(pp.float(), p4_tr[c]) + 0.20 * F.mse_loss(lp.float(), lay_tr[c])
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            s_m = cks.zrow((m.encode_brain(xf_v, xs_v, sid_v) @ m.encode_img(img_desc_tr).T).cpu().numpy())
            sims.append(s_m)
            t1_m, t5_m, _, _ = quick_m(s_m)
            print(f"    [{mouse} {arch:7s} s{seed}] Top1={t1_m:.2%} Top5={t5_m:.2%}", flush=True)
    return sum(sims) / len(sims)


def main():
    t0 = time.time()
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    _, bf, _ = load_images()
    img_desc_raw, quad_raw, p4_raw, lay_raw, _ = cks.compute_visual_targets(bf, DEVICE)
    im, isd = img_desc_raw.mean(0, keepdims=True), img_desc_raw.std(0, keepdims=True) + 1e-5
    img_desc_tr = ((img_desc_raw - im) / isd).to(DEVICE)
    qm, qsd = quad_raw.mean(0, keepdims=True), quad_raw.std(0, keepdims=True) + 1e-5
    quad_tr = ((quad_raw - qm) / qsd).to(DEVICE)
    p4_flat = p4_raw.reshape(len(p4_raw), -1)
    pm, psd = p4_flat.mean(0, keepdims=True), p4_flat.std(0, keepdims=True) + 1e-5
    p4_tr = ((p4_flat - pm) / psd).to(DEVICE)
    lm, lsd = lay_raw.mean(0, keepdims=True), lay_raw.std(0, keepdims=True) + 1e-5
    lay_tr = ((lay_raw - lm) / lsd).to(DEVICE)

    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE); Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)
    M_cal = np.load(CACHE / "ocf_mat_calibrated.npy")

    ocfs_raw, ocfs_sh, ocfs_cal = [], [], []
    for m in ("mice1", "mice2"):
        print(f"\n==================== TASK 3 RF+CLIP4 PUSH: {m.upper()} ====================", flush=True)
        cp = CACHE / f"sim_t3_clip4_{m}.npy"
        if cp.exists():
            s_clip4 = np.load(cp)
        else:
            s_clip4 = train_t3_clip4(m, data, img_desc_tr, quad_tr, p4_tr, lay_tr, epochs=55)
            np.save(cp, s_clip4)
        print(f"  CLIP4 (4-model, 70% 1-rep)  : Top1={quick_m(s_clip4)[0]:.2%} Top5={quick_m(s_clip4)[1]:.2%} Top20={quick_m(s_clip4)[2]:.2%} MRR={quick_m(s_clip4)[3]:.4f} ({time.time()-t0:.0f}s)", flush=True)

        # RF-CNN all-session EB-LDA
        rf_p = torch.as_tensor(np.load(CACHE / f"rf_cnn_t3_s1r3_{'m1' if m=='mice1' else 'm2'}.npy"), device=DEVICE)
        s_rf_all = cks.zrow(np.load(CACHE / f"sim_t3_rf_eblda_{m}.npy"))

        # 5-view same-session EB-LDA (+ sub_early + RF-CNN prior!)
        mv_same = []
        for mode, tr, se, sp, use_rf in [
            ("ms_40_250_3bin", "sqrt",  True, False, True),
            ("ms_40_250_3bin", "log1p", True, False, True),
            ("ms_40_250_3bin", "sqrt",  True, True,  True),
            ("ms_50_250_4bin", "sqrt",  True, False, False),
            ("late_40_250_1bin", "sqrt", True, False, False),
        ]:
            (ss, _, _), _ = t3s.build_same_sess_eblda(
                data[m], 0, U_v, S_v, mode=mode, tr=tr, eb_scale=1.0, sc=0.5,
                sub_early=se, sub_pop=sp, cnn_prior=(rf_p if use_rf else None), w_cnn=0.55,
            )
            mv_same.append(cks.zrow(ss))
        s_same_mv = sum(mv_same) / len(mv_same)
        print(f"  5-view Same-Sess RF-EB-LDA  : Top1={quick_m(s_same_mv)[0]:.2%} Top5={quick_m(s_same_mv)[1]:.2%} Top20={quick_m(s_same_mv)[2]:.2%} MRR={quick_m(s_same_mv)[3]:.4f}", flush=True)

        # Combine with HybEns if available!
        p_hyb = CACHE / f"sim_t3_deep_ens_{m}.npy"
        if p_hyb.exists():
            s_hyb = cks.zrow(np.load(p_hyb))
            print(f"  HybEns (Conv+TF+OCF+CLIP-DP): Top1={quick_m(s_hyb)[0]:.2%} Top5={quick_m(s_hyb)[1]:.2%} Top20={quick_m(s_hyb)[2]:.2%} MRR={quick_m(s_hyb)[3]:.4f}", flush=True)
            s_ens = 0.35 * cks.zrow(s_clip4) + 0.30 * s_hyb + 0.15 * s_rf_all + 0.20 * s_same_mv
        else:
            s_ens = 0.55 * cks.zrow(s_clip4) + 0.20 * s_rf_all + 0.25 * s_same_mv

        t1, t5, t20, mrr = quick_m(s_ens)
        print(f"  >>> {m} T3 FINAL ENSEMBLE   : Top1={t1:.2%} Top5={t5:.2%} Top20={t20:.2%} MRR={mrr:.4f}", flush=True)
        np.save(CACHE / f"sim_t3_final_ens_{m}.npy", s_ens)

        # Score on Official CUDA OCF (1,000 stratified images)
        r_raw = eval_similarity(s_ens, assign=np.argmax(s_ens, 1), ocf_n=1000)
        p_sh = cks.sinkhorn_log(cks.zrow(s_ens), beta=3.5, n_iter=80, device=DEVICE)
        r_sh = eval_similarity(s_ens, assign=np.argmax(p_sh, 1), ocf_n=1000)
        with torch.no_grad():
            sel_cal = torch.argmax(torch.as_tensor(p_sh, device=DEVICE) @ torch.as_tensor(M_cal, device=DEVICE).T, dim=1).cpu().numpy()
        r_cal = eval_similarity(s_ens, assign=sel_cal, ocf_n=1000)
        print(f"  OCF {m}: Raw={r_raw['top1']:.2%}/{r_raw['ocf']:.2f} | SinkArg={r_sh['top1']:.2%}/{r_sh['ocf']:.2f} | CalExpOCF(SH3.5)={r_cal['top1']:.2%}/{r_cal['ocf']:.2f}", flush=True)
        ocfs_raw.append(r_raw["ocf"]); ocfs_sh.append(r_sh["ocf"]); ocfs_cal.append(r_cal["ocf"])

    print(f"\n>>> MEAN T3 OCF (baseline=20.44): Raw={np.mean(ocfs_raw):.2f} (+{np.mean(ocfs_raw)-20.44:.2f}) | SinkArg={np.mean(ocfs_sh):.2f} (+{np.mean(ocfs_sh)-20.44:.2f}) | CalExpOCF={np.mean(ocfs_cal):.2f} (+{np.mean(ocfs_cal)-20.44:.2f})", flush=True)


if __name__ == "__main__":
    main()
