"""TASK 3 DIRECT-OCF v4 DIVERSE ARCHITECTURE ZOO + ZERO-BLUR max-E_P52 BAYES ENSEMBLING!
task-1592 proved pixel-averaging blurs ridges (-0.66!), whereas zero-blur max-E_P52 selection
over just 2 identical v3 seeds jumped mice1 standalone by +0.35 OCF (21.36 -> 21.71)!
Trains 3 genuinely diverse, stronger Direct-OCF v4 architectures on Task 3 (both mice2 & mice1):
  A. BiGRU-FiLM-CoordConv   (2-layer BiGRU on 21x10ms spikes + multi-scale FiLM + (x,y,r) coords!)
  B. TF-FiLM-CoordConv      (2-layer Pre-LN Temporal Transformer — our #1 retrieval family!)
  C. ResMLP768-SWA-wce04    (wider hid=768, drop=0.55, lighter wce=0.04, SWA over ep45..60!)
Then runs zero-blur max-E_P52 selection over ALL 5 diverse models:
  {v3_wce06, v3_wce14, v4_BiGRU_FiLM, v4_TF_FiLM, v4_SWA_768}
and evaluates EXACT FULL 2,748 3-way gate against cached t3_s2_gray_full_*.npz!
Prev FULL 2,748 BEST: mice2=21.94, mice1=25.53 -> MEAN=23.74 (+3.30 vs v4 20.44)!
"""
from copy import deepcopy
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
from exp_t3_direct_ocf_v2 import fast_ocf_loss
from exp_t3_direct_ocf_v3_breakthrough import eval_expected_ocf, load_mouse_data
import merge_v5_gray_submission as mg
import v5_core as vc

CACHE = Path("exp_cache")


def make_coords(H=64, W=64, device=DEVICE):
    ys = torch.linspace(-1, 1, H, device=device)
    xs = torch.linspace(-1, 1, W, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    rr = torch.sqrt(yy * yy + xx * xx)
    return torch.stack([yy, xx, rr], dim=0)  # (3, H, W)


class FiLMBlock(nn.Module):
    def __init__(self, ch, h_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GroupNorm(min(8, ch), ch),
        )
        self.film = nn.Linear(h_dim, ch * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, h):
        gb = self.film(h)
        g, b = gb.chunk(2, dim=1)
        y = self.conv(x) * (1.0 + g[:, :, None, None]) + b[:, :, None, None]
        return F.gelu(x + y)


class FiLMCoordDecoder(nn.Module):
    """Multi-scale FiLM + CoordConv spatial decoder preserving exact V1 retinotopic coordinates."""
    def __init__(self, h_dim, base_logits):
        super().__init__()
        self.base_logits = nn.Parameter(base_logits.clone())
        self.register_buffer("c8", F.avg_pool2d(make_coords(64, 64, base_logits.device)[None], 8, 8))
        self.register_buffer("c16", F.avg_pool2d(make_coords(64, 64, base_logits.device)[None], 4, 4))
        self.register_buffer("c32", F.avg_pool2d(make_coords(64, 64, base_logits.device)[None], 2, 2))
        self.fc = nn.Linear(h_dim, 64 * 8 * 8)
        self.p8 = nn.Conv2d(64 + 3, 64, 1)
        self.b8 = FiLMBlock(64, h_dim)
        self.up16 = nn.ConvTranspose2d(64, 48, 4, stride=2, padding=1)
        self.p16 = nn.Conv2d(48 + 3, 48, 1)
        self.b16 = FiLMBlock(48, h_dim)
        self.up32 = nn.ConvTranspose2d(48, 24, 4, stride=2, padding=1)
        self.p32 = nn.Conv2d(24 + 3, 24, 1)
        self.b32 = FiLMBlock(24, h_dim)
        self.up64 = nn.ConvTranspose2d(24, 16, 4, stride=2, padding=1)
        self.head = nn.Sequential(nn.GroupNorm(4, 16), nn.GELU(), nn.Conv2d(16, 1, 3, padding=1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, h):
        B = h.shape[0]
        z = F.gelu(self.fc(h)).reshape(B, 64, 8, 8)
        z = self.b8(self.p8(torch.cat([z, self.c8.expand(B, -1, -1, -1)], 1)), h)
        z = F.gelu(self.up16(z))
        z = self.b16(self.p16(torch.cat([z, self.c16.expand(B, -1, -1, -1)], 1)), h)
        z = F.gelu(self.up32(z))
        z = self.b32(self.p32(torch.cat([z, self.c32.expand(B, -1, -1, -1)], 1)), h)
        z = self.head(self.up64(z)).squeeze(1) * self.scale
        return torch.sigmoid(self.base_logits[None] + z)


class DirectOCFv4(nn.Module):
    def __init__(self, arch, n_u, flat_dim, img_dim, quad_dim, lay_dim, base_logits, n_sess=4, hid=512, drop=0.50):
        super().__init__()
        self.arch = arch
        self.sess_g = nn.Embedding(n_sess, flat_dim)
        self.sess_b = nn.Embedding(n_sess, flat_dim)
        nn.init.ones_(self.sess_g.weight)
        nn.init.zeros_(self.sess_b.weight)
        self.flat_enc = nn.Sequential(
            nn.Linear(flat_dim, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(drop),
        )
        if arch == "bigru_film":
            self.seq_in = nn.Sequential(nn.Linear(n_u, 160), nn.LayerNorm(160), nn.GELU(), nn.Dropout(0.25))
            self.gru = nn.GRU(160, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
            seq_out = 512  # mean + max over 256
        elif arch == "tf_film":
            self.seq_in = nn.Sequential(nn.Linear(n_u, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.25))
            self.pos = nn.Parameter(torch.randn(1, 21, 192) * 0.02)
            enc_l = nn.TransformerEncoderLayer(d_model=192, nhead=6, dim_feedforward=384, dropout=0.25,
                                               activation="gelu", batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(enc_l, num_layers=2)
            seq_out = 384
        elif arch == "conv_swa":
            self.seq_conv = nn.Sequential(
                nn.Conv1d(n_u, 192, 3, padding=1), nn.GroupNorm(8, 192), nn.GELU(), nn.Dropout(0.30),
                nn.Conv1d(192, 192, 3, dilation=2, padding=2), nn.GroupNorm(8, 192), nn.GELU(), nn.Dropout(0.30),
                nn.Conv1d(192, 192, 3, dilation=4, padding=4), nn.GroupNorm(8, 192), nn.GELU(),
            )
            seq_out = 384
        else:
            raise ValueError(arch)

        self.fuse = nn.Sequential(nn.Linear(hid + seq_out, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(0.40))
        self.brain_proj = nn.Linear(hid, 256)
        self.img_enc = nn.Sequential(nn.Linear(img_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.25), nn.Linear(512, 256))
        self.quad_head = nn.Linear(hid, quad_dim)
        self.lay_head = nn.Linear(hid, lay_dim)
        self.log_temp = nn.Parameter(torch.tensor(np.log(14.0), dtype=torch.float32))
        self.dec = FiLMCoordDecoder(hid, base_logits)

    def forward(self, xf, xs, sid):
        hf = self.flat_enc(xf * self.sess_g(sid) + self.sess_b(sid))
        if self.arch == "bigru_film":
            ht = self.seq_in(xs.transpose(1, 2))  # (B, 21, 160)
            ht, _ = self.gru(ht)
            hs = torch.cat([ht.mean(1), ht.amax(1)], dim=1)
        elif self.arch == "tf_film":
            ht = self.tf(self.seq_in(xs.transpose(1, 2)) + self.pos)
            hs = torch.cat([ht.mean(1), ht.amax(1)], dim=1)
        else:
            ht = self.seq_conv(xs)
            hs = torch.cat([ht.mean(-1), ht.amax(-1)], dim=1)
        h = self.fuse(torch.cat([hf, hs], dim=1))
        return self.dec(h), h


def train_arch(arch, n_u, f_list, fv, s_list, sv, base_logits, img_d, quad_t, lay_t,
               tf_all, te_all, idx_400, tf_400, te_400, hid=512, drop=0.50, w_ce=0.06,
               epochs=55, seed=1001, sh_from=18, use_swa=False):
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

    net = DirectOCFv4(arch, n_u, D, img_d.shape[1], quad_t.shape[1], lay_t.shape[1],
                      base_logits, n_sess=4, hid=hid, drop=drop).to(DEVICE)
    ema = deepcopy(net).eval()
    for p in ema.parameters(): p.requires_grad_(False)
    swa_sd = None; swa_n = 0
    opt = torch.optim.AdamW(net.parameters(), lr=1.3e-3, weight_decay=0.12)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_sur, best_pf, best_ep = -1.0, None, 0
    t1 = time.time()
    for ep in range(1, epochs + 1):
        net.train()
        s_ord = list(rng.permutation(4))
        if ep % 2 == 0: s_ord.append(0)
        use_sh = (ep >= sh_from)
        ep_o = 0.0; ep_c = 0.0; nb = 0
        for sid in s_ord:
            sid = int(sid)
            perm = torch.randperm(N_IMAGES, device=DEVICE)
            use_single = (rng.random() < 0.85)
            rc = torch.randint(0, tfs[sid].shape[1], (N_IMAGES,), device=DEVICE)
            for st in range(0, N_IMAGES, 128):
                c = perm[st:st+128]
                if len(c) < 2: continue
                if use_single:
                    xf = tfs[sid][c, rc[c]] + 0.42 * torch.randn(len(c), D, device=DEVICE)
                    xs = tss[sid][c, rc[c]] + 0.32 * torch.randn(len(c), n_u, 21, device=DEVICE)
                else:
                    xf = tfa[sid][c] + 0.25 * torch.randn(len(c), D, device=DEVICE)
                    xs = tsa[sid][c] + 0.20 * torch.randn(len(c), n_u, 21, device=DEVICE)
                xf = F.dropout(xf, p=0.14, training=True)
                um = (torch.rand(len(c), n_u, 1, device=DEVICE) > 0.14).float() / 0.86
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
                    for pe, p in zip(ema.parameters(), net.parameters()):
                        pe.mul_(decay).add_(p, alpha=1.0 - decay)
                ep_o += float(sc.mean().item()); ep_c += float(loss_ce.item()); nb += 1
        sch.step()
        if use_swa and ep in (40, 45, 50, 55):
            with torch.no_grad():
                if swa_sd is None:
                    swa_sd = {k: v.detach().clone().float() for k, v in ema.state_dict().items()}
                else:
                    for k, v in ema.state_dict().items():
                        swa_sd[k] += v.detach().float()
                swa_n += 1
        if ep in (25, 35, 45, 55):
            ema.eval()
            with torch.no_grad():
                pv, _ = ema(xfv[idx_400], xsv[idx_400], sid_v[idx_400])
                vs = float(fast_ocf_loss(pv, tf_400, te_400, 8, True).mean().item() * 100.0)
                sc16 = score_images_ocf(np.clip(pv.cpu().numpy() ** 1.6, 0, 1), idx_400)
            print(f"    [{arch:10s} ep{ep:2d}] tr={100*ep_o/nb:5.2f} ce={ep_c/nb:.2f} val_sur={vs:5.2f} | OCF(1.6)={sc16:5.2f} [{time.time()-t1:.0f}s]", flush=True)
            if vs > best_sur:
                best_sur = vs; best_ep = ep
                with torch.no_grad():
                    best_pf = np.concatenate([ema(xfv[s:s+256], xsv[s:s+256], sid_v[s:s+256])[0].cpu().numpy() for s in range(0, N_IMAGES, 256)], 0).astype(np.float32)
    if use_swa and swa_sd is not None and swa_n > 0:
        for k in swa_sd: swa_sd[k] /= float(swa_n)
        ema.load_state_dict(swa_sd)
        ema.eval()
        with torch.no_grad():
            swa_pf = np.concatenate([ema(xfv[s:s+256], xsv[s:s+256], sid_v[s:s+256])[0].cpu().numpy() for s in range(0, N_IMAGES, 256)], 0).astype(np.float32)
        sc_swa = score_images_ocf(np.clip(swa_pf[idx_400] ** 1.6, 0, 1), idx_400)
        sc_bst = score_images_ocf(np.clip(best_pf[idx_400] ** 1.6, 0, 1), idx_400)
        print(f"    [{arch:10s} SWA vs best_ep{best_ep}]: SWA={sc_swa:.2f} vs best={sc_bst:.2f}", flush=True)
        if sc_swa > sc_bst:
            return swa_pf, 99
    return best_pf, best_ep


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

    final_scores = {}
    for mouse, gam, mg_g, prev_rec in [
        ("mice2", 1.9, 0.005, 21.94),
        ("mice1", 1.6, 0.008, 25.53),
    ]:
        print(f"\n==================== {mouse.upper()} DIRECT-OCF v4 DIVERSE ZOO (prev BEST full={prev_rec:.2f}) ====================", flush=True)
        n_u, f_list, fv, s_list, sv = load_mouse_data(mouse)
        zoo_raw = {
            "v3_wce06": np.load(CACHE / f"direct_ocf_v3_wce06_{mouse}.npy"),
            "v3_wce14": np.load(CACHE / f"direct_ocf_v3_wce14_{mouse}.npy"),
        }
        specs = [
            ("bigru_film", 512, 0.50, 0.05 if mouse == "mice2" else 0.10, 55, 1001, False),
            ("tf_film",    512, 0.50, 0.05 if mouse == "mice2" else 0.10, 55, 2002, False),
            ("conv_swa",   768, 0.55, 0.04 if mouse == "mice2" else 0.08, 55, 3003, True),
        ]
        for arch, hid, drop, wce, eps, sd, swa in specs:
            pf, bep = train_arch(arch, n_u, f_list, fv, s_list, sv, base_logits, img_d, quad_t, lay_t,
                                 tf_all, te_all, idx_400, tf_400, te_400, hid=hid, drop=drop,
                                 w_ce=wce, epochs=eps, seed=sd, sh_from=18, use_swa=swa)
            np.save(CACHE / f"direct_ocf_v4_{arch}_{mouse}.npy", pf)
            zoo_raw[arch] = pf
            sc = score_images_ocf(np.clip(pf ** gam, 0, 1), idx_all)
            print(f"  >>> {mouse} v4_{arch} (ep={bep}) FULL 2,748 standalone (g={gam:.1f}) = {sc:.2f}", flush=True)

        # Zero-blur max-E_P52 Bayes selection across ALL 5 diverse Direct-OCF models!
        sim52 = np.load(CACHE / f"sim_t3_v52_final_{mouse}.npy")
        P_g = mg.sinkhorn_posteriors(mg.zrow(sim52), temperature=1.0 / 2.5, n_iter=80, device=DEVICE)
        names = list(zoo_raw.keys())
        imgs = [np.clip(zoo_raw[k] ** gam, 0.0, 1.0) for k in names]
        es = [eval_expected_ocf(im, P_g, tf_all, te_all, K=64, bs=12) for im in imgs]
        es_mat = np.stack(es, axis=1)  # (N, 5)
        pick = es_mat.argmax(1)
        d_zoo = imgs[0].copy()
        for k_i in range(1, len(names)):
            mk = pick == k_i
            if mk.any(): d_zoo[mk] = imgs[k_i][mk]
        e_zoo = es_mat.max(1)
        dist = ", ".join(f"{names[k]}:{(pick==k).mean():.0%}" for k in range(len(names)))
        sc_zoo = score_images_ocf(d_zoo, idx_all)
        print(f"\n  >>> {mouse.upper()} 5-MODEL max-E_P52 ZOO standalone = {sc_zoo:.2f} [{dist}]", flush=True)

        # Evaluate EXACT FULL 2,748 3-way gate against cached Stage 2 Gray!
        z = np.load(CACHE / f"t3_s2_gray_full_{mouse}.npz")
        sel, g_out, eg, ec = z["sel"], z["g_out"], z["eg"], z["ec"]
        gz = np.load(CACHE / f"direct_ocf_v3_gate_{mouse}.npz")
        e_cr, p1 = gz["e_cr"], gz["p1"]
        crisp = bf[sel]
        gray = np.clip(g_out.astype(np.float32) ** 1.6, 0.0, 1.0)
        best_m = (0.0, "none")

        if mouse == "mice2":
            for thr in (0.025, 0.030, 0.035, 0.040, 0.045):
                pd = p1 < thr
                pg = (~pd) & (eg > ec + mg_g)
                pred = crisp.copy(); pred[pg] = gray[pg]; pred[pd] = d_zoo[pd]
                sc = score_images_ocf(pred, idx_all)
                print(f"    [P1<{thr:.3f}+S2G] ZOO (C/G/D={1-pg.mean()-pd.mean():.0%}/{pg.mean():.0%}/{pd.mean():.0%}) -> {sc:5.2f} (vs {prev_rec:.2f}: {sc-prev_rec:+.2f})", flush=True)
                if sc > best_m[0]: best_m = (sc, f"P1<{thr:.3f}")
        for md in (-0.005, 0.000, +0.005, +0.010, +0.015):
            pd = e_zoo > e_cr + md
            pg = (~pd) & (eg > ec + mg_g)
            pred = crisp.copy(); pred[pg] = gray[pg]; pred[pd] = d_zoo[pd]
            sc = score_images_ocf(pred, idx_all)
            print(f"    [ez>ec{md:+.3f}+S2G] ZOO (C/G/D={1-pg.mean()-pd.mean():.0%}/{pg.mean():.0%}/{pd.mean():.0%}) -> {sc:5.2f} (vs {prev_rec:.2f}: {sc-prev_rec:+.2f})", flush=True)
            if sc > best_m[0]: best_m = (sc, f"EZ{md:+.3f}")

        # Also check best single v4 model alone in gate!
        for k_i, k in enumerate(names[2:], start=2):
            if mouse == "mice2":
                pd = p1 < 0.035
            else:
                pd = es[k_i] > e_cr + 0.005
            pg = (~pd) & (eg > ec + mg_g)
            pred = crisp.copy(); pred[pg] = gray[pg]; pred[pd] = imgs[k_i][pd]
            sc = score_images_ocf(pred, idx_all)
            print(f"    [single v4_{k:10s}] -> {sc:5.2f} (vs {prev_rec:.2f}: {sc-prev_rec:+.2f})", flush=True)
            if sc > best_m[0]: best_m = (sc, f"single_{k}")

        print(f"  >>> {mouse.upper()} NEW FULL 2,748 BEST: {best_m[0]:.2f} [{best_m[1]}] (vs {prev_rec:.2f}: {best_m[0]-prev_rec:+.2f})", flush=True)
        final_scores[mouse] = best_m[0]

    mn = 0.5 * (final_scores["mice1"] + final_scores["mice2"])
    print(f"\n================ FINAL FULL 2,748 TASK 3 MEAN: {mn:.2f} (vs 20.44: {mn-20.44:+.2f}) ================", flush=True)
    print(f"DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
