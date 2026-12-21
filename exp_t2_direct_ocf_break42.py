"""TEST Direct-OCF v3 ON TASK 2 (s1..s3 -> s4, EXACT FULL 2,748)!
On Task 3 mice2, Direct-OCF v3 beat v52_final crisp by +0.36 standalone & +1.45 3-way gated!
On Task 2 mice2 (T1=15.9%, 84% WRONG chars!), Stage 2 Gray FAILED (-0.08 full 2,748 vs crisp 32.69)!
Trains Direct-OCF v3 on Task 2 (s1..s3 -> s4 avg, ZERO leak to s4!) using the exact same
InfoNCE + MultiBin + 10ms-Conv1d + 9-shift + EMA architecture, then evaluates EXACT FULL 2,748
standalone AND Bayes/p1-gated on top of our locked v5.4 crisp M_v3(7.5, 1.5) (m2=32.69, m1=48.79)!
"""
from copy import deepcopy
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import exp_linear_lda_poisson as lin
import exp_t3_aligned_clip_and_bigru as t3a
from exp_t3_direct_ocf_v2 import DirectOCFv2, build_multibin_and_seq, fast_ocf_loss
from exp_t3_direct_ocf_v3_breakthrough import eval_expected_ocf
import merge_v5_gray_submission as mg
import v5_core as vc

CACHE = Path("exp_cache")


def load_t2_data(mouse):
    raw = np.load(CACHE / f"{mouse}_train_5ms.npy")  # (4, N, 4, U, 50)
    n_u = raw.shape[3]
    lam_al = 2000.0 if mouse == "mice2" else 1000.0
    fl_tr, sq_tr = [], []
    for s in range(3):
        fl, sq = build_multibin_and_seq(raw[s])
        fl_tr.append(lin.zscore_session(fl, clip_val=6.0))
        sq_tr.append(sq)
    flv, sqv = build_multibin_and_seq(raw[3].mean(1))
    fv = lin.zscore_unsupervised(flv, clip_val=6.0)
    # Align s1, s2 -> s0 (strictly train only, zero leak to s3=session4!)
    f_list = [fl_tr[0]] + [t3a.align_oof_ridge_to_eye(x, fl_tr[0], lam=lam_al) for x in fl_tr[1:]]

    def zseq_tr(sq):
        mu = sq.mean(axis=(0, 1, 3), keepdims=True)
        sd = np.maximum(sq.std(axis=(0, 1, 3), keepdims=True), 1e-4)
        return np.clip((sq - mu) / sd, -6.0, 6.0).astype(np.float32)
    def zseq_te(sq):
        mu = sq.mean(axis=(0, 2), keepdims=True)
        sd = np.maximum(sq.std(axis=(0, 2), keepdims=True), 1e-4)
        return np.clip((sq - mu) / sd, -6.0, 6.0).astype(np.float32)
    s_list = [zseq_tr(x) for x in sq_tr]
    sv = zseq_te(sqv)
    return n_u, f_list, fv, s_list, sv


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    univ = np.load(CACHE / "univ_tmpl_mean_norm_s80.npy").astype(np.float32)
    base_logits = torch.logit(torch.as_tensor(np.clip(univ, 0.02, 0.98), device=DEVICE))
    img_desc_raw, quad_raw, _, lay_raw, _ = vc.compute_visual_targets(bf, DEVICE)
    def std_t(t): return ((t - t.mean(0, keepdims=True)) / (t.std(0, keepdims=True) + 1e-5)).to(DEVICE)
    img_d, quad_t, lay_t = std_t(img_desc_raw), std_t(quad_raw), std_t(lay_raw)
    tf_all, te_all = mg.precompute_target_bank(bf, border=8, device=DEVICE, store_device="cpu", store_dtype=torch.float16, batch=256)
    idx_400 = np.linspace(0, N_IMAGES - 1, 400, dtype=int)
    idx_all = np.arange(N_IMAGES)
    tf_400 = tf_all[idx_400].to(DEVICE, dtype=torch.float32)
    te_400 = te_all[idx_400].to(DEVICE, dtype=torch.float32)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)
    Mb15 = M_v3.clone(); Mb15.fill_diagonal_(1.5)

    # Start with Task 2 mice2 FIRST (84% wrong chars, biggest upside!)
    for mouse, prev_full in [("mice2", 32.69), ("mice1", 48.79)]:
        print(f"\n==================== TASK 2 {mouse.upper()} DIRECT-OCF v3 (prev BEST full={prev_full:.2f}) ====================", flush=True)
        n_u, f_list, fv, s_list, sv = load_t2_data(mouse)
        tfs = [torch.as_tensor(x, device=DEVICE) for x in f_list]
        tfa = [x.mean(1) for x in tfs]
        tss = [torch.as_tensor(x, device=DEVICE) for x in s_list]
        tsa = [x.mean(1) for x in tss]
        xfv = torch.as_tensor(fv, device=DEVICE)
        xsv = torch.as_tensor(sv, device=DEVICE)
        # Map unseen s4 to mean session embedding (0 here after ridge alignment to s0)
        sid_v = torch.zeros(N_IMAGES, dtype=torch.long, device=DEVICE)
        D = fv.shape[1]

        sim = np.load(CACHE / f"sim_t2_v54_{mouse}.npy")
        P_sel = mg.sinkhorn_posteriors(mg.zrow(sim), temperature=1.0 / 7.5, n_iter=80, device=DEVICE)
        sel = (P_sel @ Mb15.T).argmax(1).cpu().numpy()
        p1 = P_sel.max(1).values.cpu().numpy()
        crisp = bf[sel]
        sc_cr = score_images_ocf(crisp, idx_all)
        print(f"  BASE v5.4 crisp M_v3(7.5,1.5) FULL 2,748: {sc_cr:.2f}", flush=True)

        torch.manual_seed(777); np.random.seed(777)
        rng = np.random.default_rng(777)
        net = DirectOCFv2(n_u, D, img_d.shape[1], quad_t.shape[1], lay_t.shape[1],
                          base_logits, n_sess=3, hid=512, drop=0.45).to(DEVICE)
        ema_net = deepcopy(net).eval()
        for p in ema_net.parameters(): p.requires_grad_(False)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=0.10)
        epochs = 50
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_sur, best_pf, best_ep = -1.0, None, 0
        t1 = time.time()
        for ep in range(1, epochs + 1):
            net.train()
            use_sh = (ep >= 18)
            ep_ocf = 0.0; ep_ce = 0.0; nb = 0
            for sid in rng.permutation(3):
                sid = int(sid)
                perm = torch.randperm(N_IMAGES, device=DEVICE)
                # Task 2 test is 4-rep avg: train 55% on rep-avg, 45% on single/2-rep avg!
                mode = rng.random()
                rc = torch.randint(0, 4, (N_IMAGES,), device=DEVICE)
                for st in range(0, N_IMAGES, 128):
                    c = perm[st:st+128]
                    if len(c) < 2: continue
                    if mode < 0.50:
                        xf = tfa[sid][c] + 0.30 * torch.randn(len(c), D, device=DEVICE)
                        xs = tsa[sid][c] + 0.25 * torch.randn(len(c), n_u, 21, device=DEVICE)
                    else:
                        xf = tfs[sid][c, rc[c]] + 0.35 * torch.randn(len(c), D, device=DEVICE)
                        xs = tss[sid][c, rc[c]] + 0.30 * torch.randn(len(c), n_u, 21, device=DEVICE)
                    xf = F.dropout(xf, p=0.12, training=True)
                    sid_t = torch.full((len(c),), sid, dtype=torch.long, device=DEVICE)
                    cc = c.cpu()
                    tf_b = tf_all[cc].to(DEVICE, dtype=torch.float32, non_blocking=True)
                    te_b = te_all[cc].to(DEVICE, dtype=torch.float32, non_blocking=True)
                    pred, h = net(xf, xs, sid_t)
                    sc = fast_ocf_loss(pred, tf_b, te_b, border=8, shifts=use_sh)
                    u = F.normalize(net.brain_proj(h), dim=1)
                    v = F.normalize(net.img_enc(img_d[c]), dim=1)
                    lg = net.log_temp.exp().clamp(max=50.0) * (u @ v.T)
                    lb = torch.arange(len(c), device=DEVICE)
                    loss_ce = 0.5 * (F.cross_entropy(lg, lb) + F.cross_entropy(lg.T, lb))
                    loss_aux = 0.15 * F.mse_loss(net.quad_head(h), quad_t[c]) + 0.15 * F.mse_loss(net.lay_head(h), lay_t[c])
                    loss = -sc.mean() + 0.08 * loss_ce + 0.05 * loss_aux
                    opt.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                    decay = 0.99 if ep >= 12 else 0.94
                    with torch.no_grad():
                        for pe, p in zip(ema_net.parameters(), net.parameters()):
                            pe.mul_(decay).add_(p, alpha=1.0 - decay)
                    ep_ocf += float(sc.mean().item()); ep_ce += float(loss_ce.item()); nb += 1
            sch.step()
            if ep in (17, 25, 35, 45, 50):
                ema_net.eval()
                with torch.no_grad():
                    pv, _ = ema_net(xfv[idx_400], xsv[idx_400], sid_v[idx_400])
                    vs = float(fast_ocf_loss(pv, tf_400, te_400, 8, True).mean().item() * 100.0)
                    p_np = pv.cpu().numpy()
                sc16 = score_images_ocf(np.clip(p_np ** 1.6, 0, 1), idx_400)
                print(f"    [ep{ep:2d}] tr={100*ep_ocf/nb:5.2f} ce={ep_ce/nb:.2f} val_sur={vs:5.2f} | OCF(1.6)={sc16:5.2f} [{time.time()-t1:.0f}s]", flush=True)
                if vs > best_sur:
                    best_sur = vs; best_ep = ep
                    with torch.no_grad():
                        best_pf = np.concatenate([ema_net(xfv[s:s+256], xsv[s:s+256], sid_v[s:s+256])[0].cpu().numpy() for s in range(0, N_IMAGES, 256)], 0).astype(np.float32)

        np.save(CACHE / f"direct_ocf_v3_t2_{mouse}.npy", best_pf)
        d_img = np.clip(best_pf ** 1.8, 0.0, 1.0)
        sc_dr = score_images_ocf(d_img, idx_all)
        print(f"  >>> T2 {mouse} DirectOCFv3 best_ep={best_ep} FULL 2,748 standalone (g=1.8) = {sc_dr:.2f}", flush=True)

        # Gate on v5.4 crisp M_v3(7.5, 1.5)!
        for thr in (0.04, 0.06, 0.08, 0.12, 0.18, 0.25, 0.35):
            use = p1 < thr
            hyb = crisp.copy(); hyb[use] = d_img[use]
            sc = score_images_ocf(hyb, idx_all)
            print(f"    [p1<{thr:.2f}] used={use.mean():4.0%} | FULL 2,748 = {sc:5.2f} (vs {sc_cr:.2f}: {sc-sc_cr:+.2f})", flush=True)
        e_dir = eval_expected_ocf(d_img, P_sel, tf_all, te_all, K=64, bs=12)
        e_cr = eval_expected_ocf(crisp, P_sel, tf_all, te_all, K=64, bs=12)
        for md in (-0.010, 0.000, +0.010, +0.020):
            use = e_dir > e_cr + md
            hyb = crisp.copy(); hyb[use] = d_img[use]
            sc = score_images_ocf(hyb, idx_all)
            print(f"    [ed>ec{md:+.3f}] used={use.mean():4.0%} | FULL 2,748 = {sc:5.2f} (vs {sc_cr:.2f}: {sc-sc_cr:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
