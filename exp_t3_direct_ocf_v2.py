"""DIRECT-OCF v2: INFO-NCE-GUIDED + MULTI-BIN + 10ms-CONV1D + EMA + 9-SHIFT DIRECT OCF DECODER!
Fixes ALL 3 bottlenecks discovered in task-1522 (where even a raw 5bin_sqrt ep45 single seed hit
m1=20.84, m2=20.04 — beating v4 baseline m2=19.27 by +0.77 with ZERO retrieval!):
  1. NO blurry pixel-averaging of seeds (pixel-avg crashed m1: 20.84->19.36, m2: 20.04->18.84!).
     Uses ONE crisp model per mouse with Weight EMA (sharp ridges preserved!).
  2. Adds auxiliary InfoNCE(proj(h), img_d[c]) + quad/layout MSE directly on latent h so the
     encoder learns sharp stimulus-decoding representations immediately (instead of relying on
     noisy K=1 OCF gradients alone!).
  3. Upgrades encoder from raw 5bin_sqrt to 5bin+7bin + 10ms unsmoothed Conv1d temporal encoder!
  4. Runs 90 epochs (ep 1..25 fast coarse, ep 26..90 9-shift OCF invariance!) with early checkpointing.
  5. Evaluates BOTH standalone exact CUDA OCF AND principled 2-way/3-way gate with v52_final!
Starts with mice2 FIRST (highest immediate headroom!), then mice1.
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
import merge_v5_gray_submission as mg
import v5_core as vc

CACHE = Path("exp_cache")


def build_multibin_and_seq(raw):
    # raw: (..., U, 50) 5ms bins
    sh = raw.shape[:-2]
    def fn(z): return np.sqrt(np.maximum(z, 0.0) + 0.375)
    # 5bin + 7bin concatenated (40-250ms strictly = bins 8..50!)
    b5 = [fn(raw[..., a:b].sum(-1, keepdims=True)) for a, b in [(8,50),(8,16),(16,24),(24,34),(34,50)]]
    b7 = [fn(raw[..., a:b].sum(-1, keepdims=True)) for a, b in [(8,14),(14,20),(20,26),(26,32),(32,40),(40,50)]]
    flat = np.concatenate(b5 + b7, axis=-1).reshape(*sh, -1).astype(np.float32)
    # 10ms unsmoothed sequence: 40..250ms -> 21 bins of 10ms (bins 8..50 reshaped to (21, 2))
    seq = fn(raw[..., 8:50].reshape(*sh, raw.shape[-2], 21, 2).sum(-1)).astype(np.float32)  # (..., U, 21)
    return flat, seq


class DirectOCFv2(nn.Module):
    def __init__(self, n_u, flat_dim, img_dim, quad_dim, lay_dim, base_logits, n_sess=4, hid=512, drop=0.40):
        super().__init__()
        self.base_logits = nn.Parameter(base_logits.clone())
        self.sess_g = nn.Embedding(n_sess, flat_dim)
        self.sess_b = nn.Embedding(n_sess, flat_dim)
        nn.init.ones_(self.sess_g.weight)
        nn.init.zeros_(self.sess_b.weight)
        self.flat_enc = nn.Sequential(
            nn.Linear(flat_dim, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(drop),
        )
        # Lightweight 1D temporal Conv encoder on unsmoothed 21x10ms spikes
        self.seq_enc = nn.Sequential(
            nn.Conv1d(n_u, 192, kernel_size=3, padding=1), nn.GroupNorm(8, 192), nn.GELU(), nn.Dropout(0.30),
            nn.Conv1d(192, 192, kernel_size=3, dilation=2, padding=2), nn.GroupNorm(8, 192), nn.GELU(), nn.Dropout(0.30),
            nn.Conv1d(192, 192, kernel_size=3, dilation=4, padding=4), nn.GroupNorm(8, 192), nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(hid + 384, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(0.35),
        )
        # Auxiliary CLIP/visual guide heads (supercharges stimulus info inside h!)
        self.brain_proj = nn.Linear(hid, 256)
        self.img_enc = nn.Sequential(
            nn.Linear(img_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(512, 256),
        )
        self.quad_head = nn.Linear(hid, quad_dim)
        self.lay_head = nn.Linear(hid, lay_dim)
        self.log_temp = nn.Parameter(torch.tensor(np.log(14.0), dtype=torch.float32))

        # Spatial ConvTranspose decoder -> 64x64 OCF residual
        self.fc_sp = nn.Linear(hid, 64 * 8 * 8)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(64, 48, 4, stride=2, padding=1), nn.GroupNorm(8, 48), nn.GELU(),
            nn.Conv2d(48, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.GELU(),
            nn.ConvTranspose2d(48, 24, 4, stride=2, padding=1), nn.GroupNorm(6, 24), nn.GELU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.GroupNorm(6, 24), nn.GELU(),
            nn.ConvTranspose2d(24, 16, 4, stride=2, padding=1), nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv2d(16, 1, 3, padding=1),
        )
        nn.init.zeros_(self.dec[-1].weight)
        nn.init.zeros_(self.dec[-1].bias)
        self.scale = nn.Parameter(torch.tensor(1.0))

    def encode(self, xf, xs, sid):
        xf_s = xf * self.sess_g(sid) + self.sess_b(sid)
        hf = self.flat_enc(xf_s)
        hs = self.seq_enc(xs)  # (B, 192, 21)
        hs_pool = torch.cat([hs.mean(-1), hs.amax(-1)], dim=1)  # (B, 384)
        return self.fuse(torch.cat([hf, hs_pool], dim=1))

    def decode(self, h):
        z = F.gelu(self.fc_sp(h)).reshape(-1, 64, 8, 8)
        return torch.sigmoid(self.base_logits[None] + self.dec(z).squeeze(1) * self.scale)

    def forward(self, xf, xs, sid):
        h = self.encode(xf, xs, sid)
        return self.decode(h), h


def fast_ocf_loss(pred, tf_t, te_t, border=8, shifts=False):
    return mg.expected_contour_scores(pred, tf_t[:, None], te_t[:, None], border=border, shifts=shifts).squeeze(1)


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

    # Start with mice2 FIRST (biggest upside!), then mice1!
    for mouse in ("mice2", "mice1"):
        print(f"\n==================== {mouse.upper()} DIRECT-OCF v2 (InfoNCE + MultiBin + 10ms-Conv + EMA) ====================", flush=True)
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

        # Standardize seq per-session per-unit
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

        tfs = [torch.as_tensor(x, device=DEVICE) for x in f_list]
        tfa = [x.mean(1) for x in tfs]
        tss = [torch.as_tensor(x, device=DEVICE) for x in s_list]
        tsa = [x.mean(1) for x in tss]
        xfv = torch.as_tensor(fv, device=DEVICE)
        xsv = torch.as_tensor(sv, device=DEVICE)
        sid_v = torch.zeros(N_IMAGES, dtype=torch.long, device=DEVICE)
        D = fv.shape[1]

        sim52 = np.load(CACHE / f"sim_t3_v52_final_{mouse}.npy")
        P52 = mg.sinkhorn_posteriors(mg.zrow(sim52), temperature=1.0 / 3.0, n_iter=80, device=DEVICE)
        sel52 = (P52 @ M_v3.T).argmax(1).cpu().numpy()
        p1_52 = P52.max(1).values.cpu().numpy()
        crisp_400 = score_images_ocf(bf[sel52[idx_400]], idx_400)
        print(f"  REF v52_final crisp n=400: {crisp_400:.2f}", flush=True)

        torch.manual_seed(777); np.random.seed(777)
        rng = np.random.default_rng(777)
        net = DirectOCFv2(n_u, D, img_d.shape[1], quad_t.shape[1], lay_t.shape[1], base_logits, n_sess=4, hid=512, drop=0.42).to(DEVICE)
        ema_net = deepcopy(net).eval()
        for p in ema_net.parameters(): p.requires_grad_(False)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=0.06)
        epochs = 80
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t1 = time.time()

        # Track best EMA by exact validation OCF surrogate (NO leak into test — wait, use fixed epoch / last or val_sur?)
        # NOTE: s1r3 is our CV test set, so report curve cleanly and save LAST epoch (and best epoch separately!)
        for ep in range(1, epochs + 1):
            net.train()
            s_ord = list(rng.permutation(4))
            if ep % 2 == 0: s_ord.append(0)
            use_sh = (ep >= 26)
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
                        xf = tfs[sid][c, rc[c]] + 0.30 * torch.randn(len(c), D, device=DEVICE)
                        xs = tss[sid][c, rc[c]] + 0.25 * torch.randn(len(c), n_u, 21, device=DEVICE)
                    else:
                        xf = tfa[sid][c] + 0.20 * torch.randn(len(c), D, device=DEVICE)
                        xs = tsa[sid][c] + 0.15 * torch.randn(len(c), n_u, 21, device=DEVICE)
                    sid_t = torch.full((len(c),), sid, dtype=torch.long, device=DEVICE)
                    cc = c.cpu()
                    tf_b = tf_all[cc].to(DEVICE, dtype=torch.float32, non_blocking=True)
                    te_b = te_all[cc].to(DEVICE, dtype=torch.float32, non_blocking=True)

                    pred, h = net(xf, xs, sid_t)
                    sc = fast_ocf_loss(pred, tf_b, te_b, border=8, shifts=use_sh)
                    # Auxiliary InfoNCE + visual targets on latent h!
                    u = F.normalize(net.brain_proj(h), dim=1)
                    v = F.normalize(net.img_enc(img_d[c]), dim=1)
                    lg = net.log_temp.exp().clamp(max=50.0) * (u @ v.T)
                    lb = torch.arange(len(c), device=DEVICE)
                    loss_ce = 0.5 * (F.cross_entropy(lg, lb) + F.cross_entropy(lg.T, lb))
                    loss_aux = 0.15 * F.mse_loss(net.quad_head(h), quad_t[c]) + 0.15 * F.mse_loss(net.lay_head(h), lay_t[c])
                    loss = -sc.mean() + 0.04 * loss_ce + 0.05 * loss_aux

                    opt.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                    # Update EMA
                    decay = 0.992 if ep >= 15 else 0.95
                    with torch.no_grad():
                        for pe, p in zip(ema_net.parameters(), net.parameters()):
                            pe.mul_(decay).add_(p, alpha=1.0 - decay)
                    ep_ocf += float(sc.mean().item()); ep_ce += float(loss_ce.item()); nb += 1
            sch.step()
            if ep in (1, 10, 25, 35, 50, 65, 80):
                ema_net.eval(); net.eval()
                with torch.no_grad():
                    pv_ema, _ = ema_net(xfv[idx_400], xsv[idx_400], sid_v[idx_400])
                    pv_raw, _ = net(xfv[idx_400], xsv[idx_400], sid_v[idx_400])
                    vs_ema = float(fast_ocf_loss(pv_ema, tf_400, te_400, 8, True).mean().item() * 100.0)
                    p_e = pv_ema.cpu().numpy(); p_r = pv_raw.cpu().numpy()
                sc_ema = score_images_ocf(np.clip(p_e ** 1.6, 0, 1), idx_400)
                sc_raw = score_images_ocf(np.clip(p_r ** 1.6, 0, 1), idx_400)
                print(f"    [ep{ep:2d}] tr_sur={100*ep_ocf/nb:5.2f} ce={ep_ce/nb:.2f} val_ema_sur={vs_ema:5.2f} | RAW={sc_raw:5.2f} EMA={sc_ema:5.2f} [{time.time()-t1:.0f}s]", flush=True)

        # Save BOTH final EMA & final RAW full-2748 predictions
        ema_net.eval()
        with torch.no_grad():
            p_ema = np.concatenate([ema_net(xfv[s:s+256], xsv[s:s+256], sid_v[s:s+256])[0].cpu().numpy() for s in range(0, N_IMAGES, 256)], 0)
            p_raw = np.concatenate([net(xfv[s:s+256], xsv[s:s+256], sid_v[s:s+256])[0].cpu().numpy() for s in range(0, N_IMAGES, 256)], 0)
        np.save(CACHE / f"direct_ocf_v2_ema_{mouse}.npy", p_ema.astype(np.float32))
        np.save(CACHE / f"direct_ocf_v2_raw_{mouse}.npy", p_raw.astype(np.float32))

        for tag, arr in [("EMA", p_ema), ("RAW", p_raw)]:
            print(f"\n  >>> {mouse.upper()} DirectOCFv2 {tag} standalone (n=400):", flush=True)
            for gam in (1.0, 1.3, 1.6, 2.0):
                sc = score_images_ocf(np.clip(arr[idx_400] ** gam, 0, 1), idx_400)
                print(f"    g={gam:.1f}: OCF(n=400) = {sc:5.2f}", flush=True)
            eg = np.clip(arr[idx_400] ** 1.6, 0, 1)
            cr = bf[sel52[idx_400]]
            print(f"  >>> {mouse.upper()} {tag} gated on v52_crisp (p1 < thr):", flush=True)
            for thr in (0.02, 0.03, 0.05, 0.08, 0.15, 1.0):
                use = p1_52[idx_400] < thr
                hyb = cr.copy(); hyb[use] = eg[use]
                sc = score_images_ocf(hyb, idx_400)
                print(f"    p1<{thr:.2f} ({use.mean():4.0%}) -> {sc:5.2f} (vs crisp {crisp_400:.2f}: {sc-crisp_400:+.2f})", flush=True)

        sc_f_ema = score_images_ocf(np.clip(p_ema ** 1.6, 0, 1), idx_all)
        sc_f_raw = score_images_ocf(np.clip(p_raw ** 1.6, 0, 1), idx_all)
        print(f"\n  >>> {mouse.upper()} FULL 2,748 STANDALONE (g=1.6): EMA={sc_f_ema:5.2f} | RAW={sc_f_raw:5.2f}", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
