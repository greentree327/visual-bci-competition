"""Test TWO brand-new high-ROI Task 3 upgrades:
  1. Complete mice2 HybEns (Conv + TF + OCF-SoftTarget + CLIP-DP) — previously missing!
  2. BiGRU temporal sequence decoder on raw 40-250ms 5ms (42-bin) spikes — BOTH mice!
     (Recurrent BiGRU handles variable single-trial onset latency better than pooled convs!)
  3. Score updated full Task 3 ensemble + GatedBin(tau=2.0, K=12) on BOTH mice (1,000 imgs Official CUDA OCF)!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, N_UNITS, load_images, score_images_ocf, eval_similarity
import exp_run_deep_swarm as ds
import exp_test_gray_opt as gopt
import v5_core as vc

CACHE = Path("exp_cache")


def quick_m(sim):
    r = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return float((r == 1).mean()), float((r <= 5).mean()), float((r <= 20).mean()), float((1.0 / r).mean())


class SpikeBiGRU(nn.Module):
    """2-layer Bidirectional GRU over unsmoothed 5ms spikes (42 bins, 40-250ms) + flat Anscombe MLP."""
    def __init__(self, n_units: int, flat_dim: int, img_dim: int, n_sessions: int = 4, emb_dim: int = 256):
        super().__init__()
        self.s_emb = nn.Embedding(n_sessions, 32)
        self.sa_g = nn.Parameter(torch.ones(n_sessions, flat_dim))
        self.sa_b = nn.Parameter(torch.zeros(n_sessions, flat_dim))
        self.gru = nn.GRU(n_units, 160, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
        self.attn = nn.Linear(320, 1)
        self.mlp = nn.Sequential(
            nn.Dropout(0.30), nn.Linear(flat_dim + 32, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(0.40), nn.Linear(512, 384), nn.LayerNorm(384), nn.GELU(),
        )
        self.head = nn.Sequential(nn.Dropout(0.30), nn.Linear(384 + 640, emb_dim))
        self.img_enc = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(img_dim, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(0.25), nn.Linear(512, emb_dim),
        )
        self.log_t = nn.Parameter(torch.tensor(float(np.log(14.0))))

    def encode_brain(self, xf, xs_5ms, sid):
        # xs_5ms: (B, U, 42) -> (B, 42, U)
        xa = xf * self.sa_g[sid] + self.sa_b[sid]
        hf = self.mlp(torch.cat([xa, self.s_emb(sid)], dim=-1))
        h, _ = self.gru(F.dropout(xs_5ms.transpose(1, 2), 0.20, self.training))
        w = F.softmax(self.attn(h), dim=1)
        hg = torch.cat([(h * w).sum(1), h.mean(1)], dim=-1)
        return F.normalize(self.head(torch.cat([hf, hg], dim=-1)), dim=-1)

    def encode_img(self, img_d):
        return F.normalize(self.img_enc(img_d), dim=-1)


def train_bigru(mouse: str, data_all, img_desc_tr, epochs=55, seed=77):
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    U = N_UNITS[mouse]
    raw = data_all[mouse]
    fls, _ = zip(*[ds.build_psth_v2(raw[s], t_start_bin=8, transform="sqrt") for s in range(4)])
    # Raw 40-250ms 5ms Anscombe-sqrt sequence (42 bins!)
    s5 = [np.sqrt(raw[s, :, :, :, 8:] + 0.375).astype(np.float32) for s in range(4)]

    tr_fa, tr_fs, tr_sa, tr_ss = [], [], [], []
    for s in range(4):
        if s == 0:
            zf_a = ds.zscore_pair(fls[0][:, :3].mean(1))
            zf_s, te_f = ds.zscore_pair(fls[0][:, :3], fls[0][:, 3])
            zs_a = ds.zscore_pair(s5[0][:, :3].mean(1), is_seq=True)
            zs_s, te_s = ds.zscore_pair(s5[0][:, :3], s5[0][:, 3])
        else:
            zf_a = ds.zscore_pair(fls[s].mean(1))
            zf_s = ds.zscore_pair(fls[s])
            zs_a = ds.zscore_pair(s5[s].mean(1), is_seq=True)
            zs_s = ds.zscore_pair(s5[s])
        tr_fa.append(torch.as_tensor(zf_a, device=DEVICE))
        tr_fs.append(torch.as_tensor(zf_s, device=DEVICE))
        tr_sa.append(torch.as_tensor(zs_a, device=DEVICE))
        tr_ss.append(torch.as_tensor(zs_s, device=DEVICE))
    te_f_t, te_s_t = torch.as_tensor(te_f, device=DEVICE), torch.as_tensor(te_s, device=DEVICE)
    sid_v = torch.zeros(N_IMAGES, dtype=torch.long, device=DEVICE)

    m = SpikeBiGRU(U, tr_fa[0].shape[-1], img_desc_tr.shape[1], n_sessions=4, emb_dim=256).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.10)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_bf16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        m.train()
        for sid in rng.permutation(4):
            sid = int(sid)
            perm = torch.randperm(N_IMAGES, device=DEVICE)
            use_s = rng.random() < 0.72
            rc = torch.randint(0, tr_fs[sid].shape[1], (N_IMAGES,), device=DEVICE)
            for st in range(0, N_IMAGES, 256):
                c = perm[st:st+256]
                if len(c) < 2: continue
                if use_s:
                    xf = tr_fs[sid][c, rc[c]] + 0.28 * torch.randn(len(c), tr_fa[0].shape[-1], device=DEVICE)
                    xs = tr_ss[sid][c, rc[c]] + 0.28 * torch.randn(len(c), U, 42, device=DEVICE)
                else:
                    xf = tr_fa[sid][c] + 0.22 * torch.randn(len(c), tr_fa[0].shape[-1], device=DEVICE)
                    xs = tr_sa[sid][c] + 0.22 * torch.randn(len(c), U, 42, device=DEVICE)
                sid_t = torch.full((len(c),), sid, dtype=torch.long, device=DEVICE)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    u = m.encode_brain(xf, xs, sid_t)
                    v = m.encode_img(img_desc_tr[c])
                lg = m.log_t.exp().clamp(max=50.0) * (u.float() @ v.float().T)
                lb = torch.arange(len(c), device=DEVICE)
                loss = 0.5 * (F.cross_entropy(lg, lb) + F.cross_entropy(lg.T, lb))
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sch.step()
    m.eval()
    with torch.no_grad():
        sim = vc.zrow((m.encode_brain(te_f_t, te_s_t, sid_v) @ m.encode_img(img_desc_tr).T).cpu().numpy())
    print(f"  [BiGRU-5ms {mouse} s{seed}] Top1={quick_m(sim)[0]:.2%} Top5={quick_m(sim)[1]:.2%} Top20={quick_m(sim)[2]:.2%} MRR={quick_m(sim)[3]:.4f} ({time.time()-t0:.0f}s)", flush=True)
    return sim


def main():
    t0 = time.time()
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    img_rich, quad_t, lay_t, img_desc = ds.get_rich_targets()
    ocf_Q = ds.build_ocf_soft_targets(tau=22.0)

    # 1. Train 2x BiGRU on raw 5ms (42-bin) spikes for BOTH mice!
    print("=== 1. TRAINING 5ms BiGRU DECODERS (Task 3 s1r3, BOTH mice!) ===", flush=True)
    bigru_sims = {}
    for m in ("mice1", "mice2"):
        s1 = train_bigru(m, data, img_rich, epochs=55, seed=77)
        s2 = train_bigru(m, data, img_rich, epochs=55, seed=88)
        bigru_sims[m] = 0.5 * (s1 + s2)
        np.save(CACHE / f"sim_t3_bigru2_{m}.npy", bigru_sims[m])

    # 2. Complete mice2 HybEns (Conv + TF + OCF-SoftTarget, fast 55 ep)!
    print("\n=== 2. COMPLETING mice2 HybEns (Conv + TF + OCF-SoftTarget, Task 3 s1r3!) ===", flush=True)
    m = "mice2"
    U = N_UNITS[m]
    fls, sqs = zip(*[ds.build_psth_v2(data[m][s], t_start_bin=8, transform="sqrt") for s in range(4)])
    tr_fa, tr_sa, tr_fs, tr_ss = [], [], [], []
    for s in range(4):
        if s == 0:
            zf_a, zq_a = ds.zscore_pair(fls[0][:, :3].mean(1)), ds.zscore_pair(sqs[0][:, :3].mean(1), is_seq=True)
            zf_s, te_f = ds.zscore_pair(fls[0][:, :3], fls[0][:, 3])
            zq_s, te_q = ds.zscore_pair(sqs[0][:, :3], sqs[0][:, 3])
        else:
            zf_a, zq_a = ds.zscore_pair(fls[s].mean(1)), ds.zscore_pair(sqs[s].mean(1), is_seq=True)
            zf_s, zq_s = ds.zscore_pair(fls[s]), ds.zscore_pair(sqs[s])
        tr_fa.append(torch.as_tensor(zf_a, device=DEVICE)); tr_sa.append(torch.as_tensor(zq_a, device=DEVICE))
        tr_fs.append(torch.as_tensor(zf_s, device=DEVICE)); tr_ss.append(torch.as_tensor(zq_s, device=DEVICE))
    te_f_t, te_q_t = torch.as_tensor(te_f, device=DEVICE), torch.as_tensor(te_q, device=DEVICE)
    sid_0 = torch.zeros(N_IMAGES, dtype=torch.long, device=DEVICE)

    m2_hybs = []
    for name, kw in [
        ("t3_hyb_conv_s1", dict(arch="resmlp_conv", ce_w=1.0, clip_w=0.5, day_pair_w=0.2, ocf_smooth=0.0,  delta_wd=0.05, single_prob=0.75, epochs=55, seed=111)),
        ("t3_hyb_tf_s2",   dict(arch="resmlp_tf",   ce_w=1.0, clip_w=0.5, day_pair_w=0.2, ocf_smooth=0.0,  delta_wd=0.05, single_prob=0.75, epochs=55, seed=222)),
        ("t3_hyb_ocf_s4",  dict(arch="resmlp_conv", ce_w=1.0, clip_w=0.4, day_pair_w=0.2, ocf_smooth=0.30, delta_wd=0.05, single_prob=0.75, epochs=55, seed=444)),
    ]:
        sw, _, _ = ds.train_clip_v2(tr_fa, tr_sa, tr_fs, tr_ss, img_rich, quad_t, lay_t, U, use_sa=True, cd_aug=False, ocf_Q=ocf_Q, val_tuple=(te_f_t, te_q_t, sid_0), **kw)
        m2_hybs.append(vc.zrow(sw))
        print(f"  [{name:16s} m2] Top1={quick_m(sw)[0]:.2%} Top5={quick_m(sw)[1]:.2%} ({time.time()-t0:.0f}s)", flush=True)
    m2_hyb_ens = sum(m2_hybs) / len(m2_hybs)
    np.save(CACHE / "sim_t3_deep_ens_mice2.npy", m2_hyb_ens)
    print(f"  >>> mice2 HybEns (3 models): Top1={quick_m(m2_hyb_ens)[0]:.2%} Top5={quick_m(m2_hyb_ens)[1]:.2%}", flush=True)

    # 3. Combine EVERYTHING on Task 3 (CLIP4 + HybEns + BiGRU-5ms + RF-EB-LDA + Same-Sess!) & score Official CUDA OCF!
    print("\n=== 3. FULL TASK 3 ENSEMBLE + GATEDBIN(tau=2.0, K=12) (1,000 IMGS OFFICIAL CUDA OCF!) ===", flush=True)
    _, bf, _ = load_images()
    glyph_t = torch.as_tensor(bf, dtype=torch.float32, device=DEVICE)
    idx = np.linspace(0, N_IMAGES - 1, 1000, dtype=int)
    ocf_crisp, ocf_gb, ocf_gg = [], [], []
    for m in ("mice1", "mice2"):
        s_c4 = vc.zrow(np.load(CACHE / f"sim_t3_clip4_{m}.npy"))
        s_hyb = vc.zrow(np.load(CACHE / f"sim_t3_deep_ens_{m}.npy"))
        s_gru = vc.zrow(bigru_sims[m])
        s_prev = vc.zrow(np.load(CACHE / f"sim_t3_final_ens_{m}.npy"))
        s_rf = vc.zrow(np.load(CACHE / f"sim_t3_rf_eblda_{m}.npy"))
        # Clean balanced blend across ALL 5 distinct families!
        s_all = 0.25 * s_c4 + 0.22 * s_hyb + 0.25 * s_gru + 0.13 * s_rf + 0.15 * s_prev
        t1, t5, t20, mrr = quick_m(s_all)
        print(f"  >>> {m} T3 5-FAMILY ENS: Top1={t1:.2%} Top5={t5:.2%} Top20={t20:.2%} MRR={mrr:.4f}", flush=True)
        np.save(CACHE / f"sim_t3_5fam_ens_{m}.npy", s_all)

        P_c = vc.sinkhorn_log(vc.zrow(s_all), beta=3.5, n_iter=80, device=DEVICE)
        sel = np.argmax(P_c, axis=1)
        sel_t = torch.as_tensor(sel[idx], dtype=torch.long, device=DEVICE)
        pred_c = glyph_t[sel_t].cpu().numpy()
        pred_g = pred_c.copy()
        pred_b = pred_c.copy()

        P_2 = torch.as_tensor(vc.sinkhorn_log(vc.zrow(s_all), beta=2.0, n_iter=80, device=DEVICE)[idx], device=DEVICE)
        for s in range(0, len(idx), 25):
            e = min(s + 25, len(idx))
            w, ci = torch.topk(P_2[s:e], 12, dim=1)
            w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
            xq, xb, eg, ec, eb_s = gopt.optimize_gray_batch(ci, w, glyph_t, sel_t[s:e], n_steps=32, shift_steps=8, lr=0.15, border=8, init_mode="norm_wmean")
            ug = (eg > ec).cpu().numpy()
            ub = (eb_s > ec).cpu().numpy()
            pred_g[s:e][ug] = xq.cpu().numpy()[ug]
            pred_b[s:e][ub] = xb.cpu().numpy()[ub]

        rc = score_images_ocf(pred_c, idx)
        rg = score_images_ocf(pred_g, idx)
        rb = score_images_ocf(pred_b, idx)
        print(f"  OCF {m} (1k imgs): SH3.5 Crisp={rc:.2f} | GatedGray={rg:.2f} | GatedBin={rb:.2f} | SH Top1={(sel==np.arange(N_IMAGES)).mean():.2%}", flush=True)
        ocf_crisp.append(rc); ocf_gb.append(rb); ocf_gg.append(rg)
    print(f"\n>>> MEAN T3 (baseline=20.44): Crisp={np.mean(ocf_crisp):.2f} (+{np.mean(ocf_crisp)-20.44:.2f}) | GatedGray={np.mean(ocf_gg):.2f} (+{np.mean(ocf_gg)-20.44:.2f}) | GatedBin={np.mean(ocf_gb):.2f} (+{np.mean(ocf_gb)-20.44:.2f})", flush=True)
    print(f"DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
