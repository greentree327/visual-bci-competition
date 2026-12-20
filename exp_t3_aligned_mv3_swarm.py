"""TASK 3 M_v3-GUIDED MANIFOLD-ALIGNED 6-MODEL SWARM (BOTH mice1 & mice2!):
Combines our THREE biggest verified Task 3 discoveries into ONE cohesive family:
  1. M_v3 (corr=0.9217, R^2=0.8492!) as the soft-target OCF-KL supervision!
     (Optimizes TRUE rigid+nonrigid official OCF directly during training!)
  2. Supervised 5-fold OOF `ridge_to_eye` cross-session manifold alignment (s1..3 -> s0)
     (NO EarlyReg on single-trial Task 3 — verified Earlier that EarlyReg hurts 1-rep Task 3!)
  3. Diverse architectures on strictly carryover-free 40-250ms Anscombe-sqrt spikes:
       - 2x Multi-Scale ResOnly-SwiGLU (3bin + 5bin) with M_v3-KL (tau=10.0)
       - 2x FastDilated-CLIP (21x10ms unsmoothed 40-250ms) with M_v3-KL (tau=10.0)
       - 2x SpikeBiGRU (21x10ms 40-250ms) with M_v3-KL (tau=10.0)
Evaluates standalone + blended with `sim_t3_7fam_ens` -> FULL 2,748 Official CUDA OCF w/ M_v3(2.5, 1.3)!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, N_UNITS, load_images, score_images_ocf
import exp_linear_lda_poisson as lin
import exp_t3_aligned_clip_and_bigru as t3a
import exp_t3_7fam_and_ocf_full as t3f
import v5_core as vc

CACHE = Path("exp_cache")


def quick_m(sim):
    r = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return float((r == 1).mean()), float((r <= 5).mean()), float((r <= 20).mean()), float((1.0 / r).mean())


class AlignedBiGRUOCF(nn.Module):
    def __init__(self, n_units, flat_dim, img_dim, n_sessions=4, emb_dim=256):
        super().__init__()
        self.s_g = nn.Parameter(torch.ones(n_sessions, flat_dim))
        self.s_b = nn.Parameter(torch.zeros(n_sessions, flat_dim))
        self.gru = nn.GRU(n_units, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
        self.attn = nn.Linear(256, 1)
        self.f_net = nn.Sequential(
            nn.Dropout(0.35), nn.Linear(flat_dim, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(0.30), nn.Linear(512, 384), nn.LayerNorm(384), nn.GELU(),
        )
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(384 + 512, emb_dim))
        self.v_head = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(img_dim, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(0.20), nn.Linear(512, emb_dim),
        )
        self.aux_q = nn.Linear(emb_dim, 52)
        self.aux_l = nn.Linear(emb_dim, 10)
        self.log_t = nn.Parameter(torch.tensor(float(np.log(14.0))))

    def encode_brain(self, xf, xs, sid):
        xa = xf * self.s_g[sid] + self.s_b[sid]
        hf = self.f_net(xa)
        h, _ = self.gru(F.dropout(xs.transpose(1, 2), 0.20, self.training))
        w = F.softmax(self.attn(h), dim=1)
        hg = torch.cat([(h * w).sum(1), h.mean(1)], dim=-1)
        z = self.head(torch.cat([hf, hg], dim=-1))
        return F.normalize(z, dim=-1), self.aux_q(z), self.aux_l(z)

    def encode_img(self, img_d):
        return F.normalize(self.v_head(img_d), dim=-1)


def train_model(kind, U, z_fl, z_fv, z_sl, z_sv, img_d, quad_t, lay_t, M_v3, w_ocf=0.40, epochs=60, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    use_bf16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
    D = z_fv.shape[1]
    tr_fs = [torch.as_tensor(x, device=DEVICE) for x in z_fl]
    tr_fa = [x.mean(1) for x in tr_fs]
    tr_ss = [torch.as_tensor(x, device=DEVICE) for x in z_sl]
    tr_sa = [x.mean(1) for x in tr_ss]
    xf_v, xs_v = torch.as_tensor(z_fv, device=DEVICE), torch.as_tensor(z_sv, device=DEVICE)
    sid_v = torch.zeros(N_IMAGES, dtype=torch.long, device=DEVICE)

    if kind == "res":
        net = t3a.CleanAlignedResCLIP(U, D, img_d.shape[1], use_seq=False, emb_dim=256, n_sessions=4, hid=512).to(DEVICE)
    elif kind == "conv":
        net = t3a.CleanAlignedResCLIP(U, D, img_d.shape[1], use_seq=True, emb_dim=256, n_sessions=4, hid=512).to(DEVICE)
    elif kind == "gru":
        net = AlignedBiGRUOCF(U, D, img_d.shape[1], n_sessions=4, emb_dim=256).to(DEVICE)
    else:
        raise ValueError(kind)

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
                    xs = tr_ss[sid][c, rc[c]] + 0.25 * torch.randn(len(c), U, 21, device=DEVICE)
                else:
                    xf = tr_fa[sid][c] + 0.25 * torch.randn(len(c), D, device=DEVICE)
                    xs = tr_sa[sid][c] + 0.20 * torch.randn(len(c), U, 21, device=DEVICE)
                sid_t = torch.full((len(c),), sid, dtype=torch.long, device=DEVICE)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    u, qp, lp = net.encode_brain(xf, xs, sid_t)
                    v = net.encode_img(img_d[c])
                temp = net.log_temp.exp().clamp(max=50.0) if hasattr(net, "log_temp") else net.log_t.exp().clamp(max=50.0)
                lg = temp * (u.float() @ v.float().T)
                lb = torch.arange(len(c), device=DEVICE)
                loss = 0.5 * (F.cross_entropy(lg, lb) + F.cross_entropy(lg.T, lb))
                loss += 0.25 * F.mse_loss(qp.float(), quad_t[c]) + 0.20 * F.mse_loss(lp.float(), lay_t[c])
                if w_ocf > 0:
                    # M_v3 rigid+nonrigid OCF soft target (R^2=0.8492!)
                    soft_t = F.softmax(M_v3[c][:, c] * 10.0, dim=1)
                    loss_kl = F.kl_div(F.log_softmax(lg, dim=1), soft_t, reduction="batchmean")
                    loss = (1.0 - w_ocf) * loss + w_ocf * loss_kl
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sch.step()
    net.eval()
    with torch.no_grad():
        u_v, _, _ = net.encode_brain(xf_v, xs_v, sid_v)
        v_all = net.encode_img(img_d)
        return vc.zrow((u_v @ v_all.T).cpu().numpy())


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    img_desc_raw, quad_raw, _, lay_raw, _ = vc.compute_visual_targets(bf, DEVICE)
    def std_t(t):
        return ((t - t.mean(0, keepdims=True)) / (t.std(0, keepdims=True) + 1e-5)).to(DEVICE)
    img_d, quad_t, lay_t = std_t(img_desc_raw), std_t(quad_raw), std_t(lay_raw)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), dtype=torch.float32, device=DEVICE)
    M_v3.fill_diagonal_(1.0)
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}

    s_new_dict, s_comb_dict = {}, {}
    for m in ("mice1", "mice2"):
        print(f"\n==================== {m.upper()} M_v3-GUIDED ALIGNED 6-MODEL SWARM ====================", flush=True)
        raw = data[m]
        U = N_UNITS[m]
        lam = 1000.0 if m == "mice1" else 2000.0

        # Sequence 21x10ms (strictly 40-250ms Anscombe sqrt!)
        s_all = [t3a.build_clean_40_250_seq(raw[s]) for s in range(4)]
        def zseq(x):
            fl = x.transpose(0, 1, 3, 2).reshape(-1, U)
            mu, sd = fl.mean(0), np.maximum(fl.std(0), 1e-4)
            return np.clip((x - mu[None, None, :, None]) / sd[None, None, :, None], -6, 6).astype(np.float32)
        z_sl = [zseq(s_all[0][:, :3])] + [zseq(s_all[s]) for s in range(1, 4)]
        z_sv = np.clip((s_all[0][:, 3] - s_all[0][:, 3].mean(0, keepdims=True)) / np.maximum(s_all[0][:, 3].std(0, keepdims=True), 1e-4), -6, 6).astype(np.float32)

        # Build aligned 5bin & 3bin features (NO EarlyReg — verified cleaner for 1-rep Task 3!)
        f_sets = {}
        for fkind in ("5bin", "3bin_raw"):
            f0 = lin.zscore_session(t3f.build_multibin_feat(raw[0, :, :3], fkind, "sqrt"), clip_val=6.0)
            fv = lin.zscore_unsupervised(t3f.build_multibin_feat(raw[0, :, 3], fkind, "sqrt"), clip_val=6.0)
            f_oth = [lin.zscore_session(t3f.build_multibin_feat(raw[s], fkind, "sqrt"), clip_val=6.0) for s in range(1, 4)]
            f_sets[fkind] = ([f0] + [t3a.align_oof_ridge_to_eye(x, f0, lam=lam) for x in f_oth], fv)

        sims = []
        for kind, fkind, w_ocf, seed in [
            ("res",  "5bin",     0.45, 701),
            ("res",  "3bin_raw", 0.45, 702),
            ("conv", "5bin",     0.40, 703),
            ("conv", "3bin_raw", 0.00, 704),
            ("gru",  "5bin",     0.40, 705),
            ("gru",  "3bin_raw", 0.00, 706),
        ]:
            fl, fv = f_sets[fkind]
            sm = train_model(kind, U, fl, fv, z_sl, z_sv, img_d, quad_t, lay_t, M_v3, w_ocf=w_ocf, epochs=60, seed=seed)
            t1, t5, t20, mrr = quick_m(sm)
            print(f"  [Mv3-{kind:4s} {fkind:8s} ocf={w_ocf:.2f}] Top1={t1:.2%} Top5={t5:.2%} Top20={t20:.2%} MRR={mrr:.4f}", flush=True)
            sims.append(sm)

        s_mv3 = sum(sims) / len(sims)
        np.save(CACHE / f"sim_t3_mv3swarm6_{m}.npy", s_mv3)
        s_new_dict[m] = s_mv3
        print(f"  >>> M_v3 Swarm6        : Top1={quick_m(s_mv3)[0]:.2%} Top5={quick_m(s_mv3)[1]:.2%} Top20={quick_m(s_mv3)[2]:.2%} MRR={quick_m(s_mv3)[3]:.4f}", flush=True)

        # Clean blend with existing 7-fam ensemble (and check 5fam too for m2!)
        s_7 = vc.zrow(np.load(CACHE / f"sim_t3_7fam_ens_{m}.npy"))
        s_5 = vc.zrow(np.load(CACHE / f"sim_t3_5fam_ens_{m}.npy"))
        print(f"  [CMP] Prev 7-fam       : Top1={quick_m(s_7)[0]:.2%} Top5={quick_m(s_7)[1]:.2%} Top20={quick_m(s_7)[2]:.2%} MRR={quick_m(s_7)[3]:.4f}", flush=True)
        for w in (0.20, 0.30, 0.40):
            sb = (1.0 - w) * s_7 + w * vc.zrow(s_mv3)
            print(f"  [CMP] (1-{w:.2f})*7f+{w:.2f}*Mv3 : Top1={quick_m(sb)[0]:.2%} Top5={quick_m(sb)[1]:.2%} Top20={quick_m(sb)[2]:.2%} MRR={quick_m(sb)[3]:.4f}", flush=True)
        s_best = 0.70 * s_7 + 0.30 * vc.zrow(s_mv3)
        s_comb_dict[m] = s_best
        np.save(CACHE / f"sim_t3_8fam_mv3_{m}.npy", s_best)

    # FULL 2,748 OFFICIAL CUDA OCF CHECK WITH M_v3(b=2.5, d=1.3)!!
    print("\n================ EXACT FULL 2,748 OFFICIAL CUDA OCF: 8-FAM (7f + Mv3Swarm6) vs 7-FAM (22.50) ================", flush=True)
    idx_all = np.arange(N_IMAGES)
    Mb = M_v3.clone(); Mb.fill_diagonal_(1.3)
    for label, sd in [("7-FAM (prev 22.50)", {m: np.load(CACHE / f"sim_t3_7fam_ens_{m}.npy") for m in ("mice1", "mice2")}), ("8-FAM (+Mv3Swarm6)", s_comb_dict)]:
        ocfs, t1s, ws = [], [], []
        for m in ("mice1", "mice2"):
            P25 = torch.as_tensor(vc.sinkhorn_log(vc.zrow(sd[m]), beta=2.5, n_iter=80, device=DEVICE), device=DEVICE)
            sel = (P25 @ Mb.T).argmax(1).cpu().numpy()
            t1 = float((sel == idx_all).mean())
            ocf = score_images_ocf(bf[sel], idx_all)
            ocfs.append(ocf); t1s.append(t1); ws.append((ocf - 100*t1) / max(1 - t1, 1e-6))
        print(f"  {label:20s} | m1={ocfs[0]:5.2f}({t1s[0]:.2%},w={ws[0]:4.1f}) m2={ocfs[1]:5.2f}({t1s[1]:.2%},w={ws[1]:4.1f}) | MEAN={np.mean(ocfs):5.2f} (vs 20.44: {np.mean(ocfs)-20.44:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
