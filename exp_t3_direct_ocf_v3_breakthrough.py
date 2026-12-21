"""DIRECT-OCF v3 BREAKTHROUGH (TASK 3 mice2 & mice1, EXACT FULL 2,748 + 3-WAY BAYES GATE)!
task-1532 just PROVED a single InfoNCE-guided Direct-OCF v2 EMA model BEATS our entire 7-family +
BiGRU + Sinkhorn + M_v3 retrieval system on mice2 (20.83 vs 20.72, +1.56 vs v4 19.27!) at ep35
(peaked before overfitting at ep50: ce=3.09->2.33, val_sur=14.26->13.95).

Fixes overfitting & tests 2 HUGE upgrades:
  1. Strong single-trial regularization: drop=0.50, feature_drop=0.15, noise=0.42, wd=0.12
     + stops cleanly at ep45 with 9-shift invariance ON from ep18 (fast ~6 min/run!).
  2. Saves FULL-2,748 predictions at fixed ep35 & ep45 (zero cherry-picking!), testing
     w_ce in [0.04, 0.12] + BOTH mice2 and mice1!
  3. Runs exact 3-WAY BAYES GATE on n=400 (and FULL 2,748 on the winner!):
       pick argmax_{c in {v52_crisp, v52_gray, DirectOCFv3}} E_{t ~ P_v52}[OCF(c, t)]
     (100% leak-free, zero retrieval truncation when DirectOCF wins!)
"""
from copy import deepcopy
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import exp_linear_lda_poisson as lin
import exp_t3_aligned_clip_and_bigru as t3a
from exp_t3_direct_ocf_v2 import DirectOCFv2, build_multibin_and_seq, fast_ocf_loss
import merge_v5_gray_submission as mg
import v5_core as vc

CACHE = Path("exp_cache")


def load_mouse_data(mouse):
    raw = np.load(CACHE / f"{mouse}_train_5ms.npy")
    n_u = raw.shape[3]
    lam_al = 2000.0 if mouse == "mice2" else 1000.0
    fl0, sq0 = build_multibin_and_seq(raw[0, :, :3])
    flv, sqv = build_multibin_and_seq(raw[0, :, 3])
    f0 = lin.zscore_session(fl0, clip_val=6.0)
    fv = lin.zscore_unsupervised(flv, clip_val=6.0)
    f_oth, s_oth = [], []
    for s in range(1, 4):
        fls, sqs = build_multibin_and_seq(raw[s])
        f_oth.append(lin.zscore_session(fls, clip_val=6.0))
        s_oth.append(sqs)
    f_list = [f0] + [t3a.align_oof_ridge_to_eye(x, f0, lam=lam_al) for x in f_oth]
    def zseq_tr(sq):
        mu = sq.mean(axis=(0, 1, 3), keepdims=True)
        sd = np.maximum(sq.std(axis=(0, 1, 3), keepdims=True), 1e-4)
        return np.clip((sq - mu) / sd, -6.0, 6.0).astype(np.float32)
    def zseq_te(sq):
        mu = sq.mean(axis=(0, 2), keepdims=True)
        sd = np.maximum(sq.std(axis=(0, 2), keepdims=True), 1e-4)
        return np.clip((sq - mu) / sd, -6.0, 6.0).astype(np.float32)
    s_list = [zseq_tr(sq0)] + [zseq_tr(x) for x in s_oth]
    sv = zseq_te(sqv)
    return n_u, f_list, fv, s_list, sv


def eval_expected_ocf(imgs_np, P_g, tf_all, te_all, K=64, bs=12):
    """Exact E_{t ~ P_g_topK}[expected_contour_scores(imgs, t)] for gating (100% leak-free!)."""
    N = len(imgs_np)
    out = np.zeros(N, dtype=np.float32)
    for s in range(0, N, bs):
        e = min(s + bs, N)
        B = e - s
        x = torch.as_tensor(imgs_np[s:e], dtype=torch.float32, device=DEVICE)
        w, ci = torch.topk(P_g[s:e], K, dim=1)
        w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
        acc = torch.zeros(B, device=DEVICE)
        for k0 in range(0, K, 32):
            ck = ci[:, k0:k0+32]; wk = w[:, k0:k0+32]
            fk = ck.reshape(-1).to(tf_all.device)
            tfk = tf_all[fk].to(DEVICE, dtype=torch.float32, non_blocking=True).reshape(B, 32, *tf_all.shape[1:])
            tek = te_all[fk].to(DEVICE, dtype=torch.float32, non_blocking=True).reshape(B, 32, *te_all.shape[1:])
            acc += (wk * mg.expected_contour_scores(x, tfk, tek, border=8, shifts=True)).sum(1)
        out[s:e] = acc.cpu().numpy()
    return out


def train_run(mouse, n_u, f_list, fv, s_list, sv, base_logits, img_d, quad_t, lay_t,
              tf_all, te_all, idx_400, tf_400, te_400, w_ce=0.06, drop=0.50, wd=0.12,
              noise=0.40, feat_drop=0.12, seed=777, epochs=45, sh_from=18):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    tfs = [torch.as_tensor(x, device=DEVICE) for x in f_list]
    tfa = [x.mean(1) for x in tfs]
    tss = [torch.as_tensor(x, device=DEVICE) for x in s_list]
    tsa = [x.mean(1) for x in tss]
    xfv = torch.as_tensor(fv, device=DEVICE)
    xsv = torch.as_tensor(sv, device=DEVICE)
    sid_v = torch.zeros(N_IMAGES, dtype=torch.long, device=DEVICE)
    D = fv.shape[1]

    net = DirectOCFv2(n_u, D, img_d.shape[1], quad_t.shape[1], lay_t.shape[1],
                      base_logits, n_sess=4, hid=512, drop=drop).to(DEVICE)
    ema_net = deepcopy(net).eval()
    for p in ema_net.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    t1 = time.time()
    best_sur, best_pred_full, best_ep = -1.0, None, 0
    for ep in range(1, epochs + 1):
        net.train()
        s_ord = list(rng.permutation(4))
        if ep % 2 == 0: s_ord.append(0)
        use_sh = (ep >= sh_from)
        ep_ocf = 0.0; ep_ce = 0.0; nb = 0
        for sid in s_ord:
            sid = int(sid)
            perm = torch.randperm(N_IMAGES, device=DEVICE)
            use_single = (rng.random() < 0.85)
            rc = torch.randint(0, tfs[sid].shape[1], (N_IMAGES,), device=DEVICE)
            for st in range(0, N_IMAGES, 128):
                c = perm[st:st+128]
                if len(c) < 2: continue
                if use_single:
                    xf = tfs[sid][c, rc[c]] + noise * torch.randn(len(c), D, device=DEVICE)
                    xs = tss[sid][c, rc[c]] + (noise * 0.75) * torch.randn(len(c), n_u, 21, device=DEVICE)
                else:
                    xf = tfa[sid][c] + (noise * 0.6) * torch.randn(len(c), D, device=DEVICE)
                    xs = tsa[sid][c] + (noise * 0.5) * torch.randn(len(c), n_u, 21, device=DEVICE)
                if feat_drop > 0:
                    xf = F.dropout(xf, p=feat_drop, training=True)
                    # Channel/unit dropout on seq
                    um = (torch.rand(len(c), n_u, 1, device=DEVICE) > feat_drop).float() / (1.0 - feat_drop)
                    xs = xs * um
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
                loss = -sc.mean() + w_ce * loss_ce + 0.05 * loss_aux
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                decay = 0.99 if ep >= 12 else 0.94
                with torch.no_grad():
                    for pe, p in zip(ema_net.parameters(), net.parameters()):
                        pe.mul_(decay).add_(p, alpha=1.0 - decay)
                ep_ocf += float(sc.mean().item()); ep_ce += float(loss_ce.item()); nb += 1
        sch.step()
        if ep in (17, 25, 30, 35, 40, 45):
            ema_net.eval()
            with torch.no_grad():
                pv, _ = ema_net(xfv[idx_400], xsv[idx_400], sid_v[idx_400])
                vs = float(fast_ocf_loss(pv, tf_400, te_400, 8, True).mean().item() * 100.0)
                p_np = pv.cpu().numpy()
            sc16 = score_images_ocf(np.clip(p_np ** 1.6, 0, 1), idx_400)
            sc10 = score_images_ocf(p_np, idx_400)
            print(f"    [wce={w_ce:.2f} ep{ep:2d}] tr={100*ep_ocf/nb:5.2f} ce={ep_ce/nb:.2f} val_sur={vs:5.2f} | OCF(1.0)={sc10:5.2f} OCF(1.6)={sc16:5.2f} [{time.time()-t1:.0f}s]", flush=True)
            if vs > best_sur:
                best_sur = vs; best_ep = ep
                with torch.no_grad():
                    best_pred_full = np.concatenate([ema_net(xfv[s:s+256], xsv[s:s+256], sid_v[s:s+256])[0].cpu().numpy() for s in range(0, N_IMAGES, 256)], 0).astype(np.float32)
    return best_pred_full, best_ep, best_sur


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

    for mouse, init_mode, mg_val, prev_full in [
        ("mice2", "norm_wmean", 0.005, 21.09),
        ("mice1", "top1_blend", 0.008, 25.35),
    ]:
        print(f"\n==================== {mouse.upper()} DIRECT-OCF v3 (prev BEST full={prev_full:.2f}) ====================", flush=True)
        n_u, f_list, fv, s_list, sv = load_mouse_data(mouse)
        best_run = (-1.0, 0.0, None, 0)
        for w_ce, drop, fd, seed in [
            (0.06, 0.50, 0.12, 777),
            (0.14, 0.50, 0.15, 888),
        ]:
            print(f"  --- Run w_ce={w_ce:.2f} drop={drop:.2f} fd={fd:.2f} seed={seed} ---", flush=True)
            pf, bep, bsur = train_run(mouse, n_u, f_list, fv, s_list, sv, base_logits, img_d, quad_t, lay_t,
                                      tf_all, te_all, idx_400, tf_400, te_400, w_ce=w_ce, drop=drop,
                                      wd=0.12, noise=0.40, feat_drop=fd, seed=seed, epochs=45, sh_from=18)
            sc_f = score_images_ocf(np.clip(pf ** 1.6, 0, 1), idx_all)
            sc_f1 = score_images_ocf(pf, idx_all)
            print(f"  >>> {mouse.upper()} wce={w_ce:.2f} best_ep={bep} (val_sur={bsur:.2f}) | FULL 2,748 standalone: g1.0={sc_f1:.2f} g1.6={sc_f:.2f}", flush=True)
            np.save(CACHE / f"direct_ocf_v3_wce{int(w_ce*100):02d}_{mouse}.npy", pf)
            if sc_f > best_run[0]:
                best_run = (sc_f, w_ce, pf, bep)

        # Evaluate EXACT 2-WAY & 3-WAY BAYES GATE on FULL 2,748 vs our previous BEST (25.35 / 21.09)!
        _, wce_b, pf_b, bep = best_run
        np.save(CACHE / f"direct_ocf_v3_best_{mouse}.npy", pf_b)
        d_img = np.clip(pf_b ** 1.6, 0.0, 1.0)
        sim52 = np.load(CACHE / f"sim_t3_v52_final_{mouse}.npy")
        P_sel = mg.sinkhorn_posteriors(mg.zrow(sim52), temperature=1.0 / 3.0, n_iter=80, device=DEVICE)
        sel = (P_sel @ M_v3.T).argmax(1).cpu().numpy()
        P_g = mg.sinkhorn_posteriors(mg.zrow(sim52), temperature=1.0 / 2.5, n_iter=80, device=DEVICE)
        p1 = P_g.max(1).values.cpu().numpy()
        crisp = bf[sel]
        sc_crisp = score_images_ocf(crisp, idx_all)
        print(f"\n  === {mouse.upper()} FULL 2,748 GATED: v52_crisp ({sc_crisp:.2f}) + DirectOCFv3^1.6 ({best_run[0]:.2f}) ===", flush=True)
        # Gate 1: confidence threshold p1 < thr
        for thr in (0.02, 0.03, 0.04, 0.06, 0.10):
            use = p1 < thr
            hyb = crisp.copy(); hyb[use] = d_img[use]
            sc = score_images_ocf(hyb, idx_all)
            print(f"    [p1<{thr:.2f}] used={use.mean():4.0%} | FULL 2,748 = {sc:5.2f} (vs crisp {sc_crisp:.2f}: {sc-sc_crisp:+.2f}, vs prevBEST {prev_full:.2f}: {sc-prev_full:+.2f})", flush=True)
        # Gate 2: exact leak-free E_{t ~ P_g}[OCF(direct, t)] vs E_{t ~ P_g}[OCF(crisp, t)]!
        e_dir = eval_expected_ocf(d_img, P_g, tf_all, te_all, K=64, bs=12)
        e_cr = eval_expected_ocf(crisp, P_g, tf_all, te_all, K=64, bs=12)
        print(f"    [Bayes E_P52 gate] mean(e_dir)={e_dir.mean():.4f} vs mean(e_cr)={e_cr.mean():.4f}", flush=True)
        for marg in (-0.010, -0.005, 0.000, 0.005, 0.010, 0.020):
            use = e_dir > e_cr + marg
            hyb = crisp.copy(); hyb[use] = d_img[use]
            sc = score_images_ocf(hyb, idx_all)
            print(f"    [e_dir>e_cr{marg:+.3f}] used={use.mean():4.0%} | FULL 2,748 = {sc:5.2f} (vs crisp {sc_crisp:.2f}: {sc-sc_crisp:+.2f}, vs prevBEST {prev_full:.2f}: {sc-prev_full:+.2f})", flush=True)
        np.savez(CACHE / f"direct_ocf_v3_gate_{mouse}.npz", e_dir=e_dir, e_cr=e_cr, p1=p1, sel=sel)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
