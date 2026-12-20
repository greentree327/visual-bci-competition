"""v5.5 BREAKTHROUGH: ANCHORED-2,748-WAY CE + InfoNCE `SpikeTemporalTransformer` & `SpikeBiGRU`!
Combines our THREE strongest discoveries that were NEVER combined before:
  1. Our #1/#2 sequence architectures: Pre-LN Temporal Transformer (`AlTF`) & `AlBiGRU` (40-250ms, 21x10ms)
  2. Our #1 Task 3 alignment: 5-fold OOF `ridge_to_eye` (s1..3 -> s0, zero leakage!)
  3. Our #1 objective (proven on HybEns: 2.91% m2, 5.57% m1!):
       FULL 2,748-WAY ANCHORED-PROTOTYPE CLASSIFICATION (`W_c = norm(v_c + delta_c)`)
       + 256-way InfoNCE + visual quad/layout aux + weight-decay on `delta_c`!
     (Previously AlTF4 & AlBiGRU4 ONLY had 256-way in-batch InfoNCE, NO 2,748-way full-gallery CE!)
Also tests on Task 2 (day-invariant, cross-day drift aug, ZERO `0-40ms` carryover)!
Verifies BOTH on EXACT FULL 2,748 Official CUDA OCF vs Task 3 = 22.68 and Task 2 = 40.74!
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
import exp_t2_reliability_and_deep_em as t2r
import exp_t2_super18_jem as t2s
import exp_t3_aligned_clip_and_bigru as t3a
import exp_t3_7fam_and_ocf_full as t3f
import v5_core as vc

CACHE = Path("exp_cache")


def quick_m(sim):
    r = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return float((r == 1).mean()), float((r <= 5).mean()), float((r <= 20).mean()), float((1.0 / r).mean())


class AnchoredSeqNet(nn.Module):
    """Unified Anchored-2,748-way CE + InfoNCE temporal Transformer or BiGRU!
    Learns visual-anchored class prototype W_c = normalize(v_c + delta_c) across ALL 2,748 chars!
    """
    def __init__(self, arch, n_units, flat_dim, img_dim, n_classes=N_IMAGES, n_sessions=4, use_sa=True, emb_dim=256):
        super().__init__()
        self.arch = arch
        self.use_sa = use_sa
        if use_sa:
            self.s_g = nn.Parameter(torch.ones(n_sessions, flat_dim))
            self.s_b = nn.Parameter(torch.zeros(n_sessions, flat_dim))
        self.f_net = nn.Sequential(
            nn.Dropout(0.35), nn.Linear(flat_dim, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(0.30), nn.Linear(512, 384), nn.LayerNorm(384), nn.GELU(),
        )
        if arch == "tf":
            d_m = 192
            self.in_proj = nn.Sequential(nn.Linear(n_units, d_m), nn.LayerNorm(d_m), nn.GELU())
            self.pos = nn.Parameter(torch.randn(1, 21, d_m) * 0.02)
            el = nn.TransformerEncoderLayer(d_m, 4, d_m * 2, dropout=0.25, activation="gelu", batch_first=True, norm_first=True)
            self.seq = nn.TransformerEncoder(el, num_layers=2)
            self.aw = nn.Linear(d_m, 1)
            seq_out = d_m * 2
        elif arch == "gru":
            self.seq = nn.GRU(n_units, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
            self.aw = nn.Linear(256, 1)
            seq_out = 512
        else:
            raise ValueError(arch)

        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(384 + seq_out, emb_dim))
        self.v_head = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(img_dim, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(0.20), nn.Linear(512, emb_dim),
        )
        # Learnable neural residual prototype offset (regularized toward 0 so unseen/noisy chars stay visual-anchored!)
        self.delta = nn.Parameter(torch.zeros(n_classes, emb_dim))
        self.aux_q = nn.Linear(emb_dim, 52)
        self.aux_l = nn.Linear(emb_dim, 10)
        self.log_t_clip = nn.Parameter(torch.tensor(float(np.log(14.0))))
        self.log_t_ce = nn.Parameter(torch.tensor(float(np.log(16.0))))

    def encode_brain(self, xf, xs, sid=None):
        xa = (xf * self.s_g[sid] + self.s_b[sid]) if (self.use_sa and sid is not None) else xf
        hf = self.f_net(xa)
        xt = F.dropout(xs.transpose(1, 2), 0.20, self.training)
        if self.arch == "tf":
            h = self.seq(self.in_proj(xt) + self.pos)
        else:
            h, _ = self.seq(xt)
        w = F.softmax(self.aw(h), dim=1)
        hs = torch.cat([(h * w).sum(1), h.mean(1)], dim=-1)
        z = self.head(torch.cat([hf, hs], dim=-1))
        return F.normalize(z, dim=-1), self.aux_q(z), self.aux_l(z)

    def get_prototypes(self, img_all):
        v = F.normalize(self.v_head(img_all), dim=-1)
        w = F.normalize(v + self.delta, dim=-1)
        return v, w


def train_anchored_t3(m, raw_m, img_d, quad_t, lay_t, epochs=60):
    U = N_UNITS[m]
    lam = 1000.0 if m == "mice1" else 2000.0
    use_bf16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
    s_all = [t3a.build_clean_40_250_seq(raw_m[s]) for s in range(4)]
    def zseq(x):
        fl = x.transpose(0, 1, 3, 2).reshape(-1, U)
        mu, sd = fl.mean(0), np.maximum(fl.std(0), 1e-4)
        return np.clip((x - mu[None, None, :, None]) / sd[None, None, :, None], -6, 6).astype(np.float32)
    tr_ss = [torch.as_tensor(zseq(s_all[0][:, :3]), device=DEVICE)] + [torch.as_tensor(zseq(s_all[s]), device=DEVICE) for s in range(1, 4)]
    tr_sa = [x.mean(1) for x in tr_ss]
    xs_v = torch.as_tensor(np.clip((s_all[0][:, 3] - s_all[0][:, 3].mean(0, keepdims=True)) / np.maximum(s_all[0][:, 3].std(0, keepdims=True), 1e-4), -6, 6).astype(np.float32), device=DEVICE)
    sid_v = torch.zeros(N_IMAGES, dtype=torch.long, device=DEVICE)

    f_sets = {}
    for fk in ("3bin_raw", "5bin"):
        f0 = lin.zscore_session(t3f.build_multibin_feat(raw_m[0, :, :3], fk, "sqrt"), clip_val=6.0)
        fv = lin.zscore_unsupervised(t3f.build_multibin_feat(raw_m[0, :, 3], fk, "sqrt"), clip_val=6.0)
        fo = [lin.zscore_session(t3f.build_multibin_feat(raw_m[s], fk, "sqrt"), clip_val=6.0) for s in range(1, 4)]
        fl = [f0] + [t3a.align_oof_ridge_to_eye(x, f0, lam=lam) for x in fo]
        tr_fs = [torch.as_tensor(x, device=DEVICE) for x in fl]
        f_sets[fk] = (tr_fs, [x.mean(1) for x in tr_fs], torch.as_tensor(fv, device=DEVICE))

    sims_w, sims_v = [], []
    for arch, fk, seed in [("tf", "3bin_raw", 511), ("tf", "5bin", 512), ("gru", "3bin_raw", 513), ("gru", "5bin", 514)]:
        torch.manual_seed(seed); np.random.seed(seed)
        rng = np.random.default_rng(seed)
        tr_fs, tr_fa, xf_v = f_sets[fk]
        D = xf_v.shape[1]
        net = AnchoredSeqNet(arch, U, D, img_d.shape[1], use_sa=True).to(DEVICE)
        # Separate modest weight decay on delta so prototypes stay anchored yet adapt cleanly!
        other_p = [p for n, p in net.named_parameters() if n != "delta"]
        opt = torch.optim.AdamW([
            {"params": other_p, "lr": 1.3e-3, "weight_decay": 0.12},
            {"params": [net.delta], "lr": 2.0e-3, "weight_decay": 0.08},
        ])
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for ep in range(1, epochs + 1):
            net.train()
            so = list(rng.permutation(4))
            if ep % 2 == 0: so.append(0)
            for sid in so:
                sid = int(sid)
                perm = torch.randperm(N_IMAGES, device=DEVICE)
                use_s = rng.random() < 0.78
                rc = torch.randint(0, tr_fs[sid].shape[1], (N_IMAGES,), device=DEVICE)
                for st in range(0, N_IMAGES, 256):
                    c = perm[st:st+256]
                    if len(c) < 2: continue
                    xf = (tr_fs[sid][c, rc[c]] if use_s else tr_fa[sid][c]) + 0.30 * torch.randn(len(c), D, device=DEVICE)
                    xs = (tr_ss[sid][c, rc[c]] if use_s else tr_sa[sid][c]) + 0.25 * torch.randn(len(c), U, 21, device=DEVICE)
                    sid_t = torch.full((len(c),), sid, dtype=torch.long, device=DEVICE)
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        u, qp, lp = net.encode_brain(xf, xs, sid_t)
                        v_all, w_all = net.get_prototypes(img_d)
                    # 1. FULL 2,748-WAY ANCHORED CE (label smoothing 0.05 prevents overconfidence!)
                    lg_ce = net.log_t_ce.exp().clamp(max=40.0) * (u.float() @ w_all.float().T)
                    loss_ce = F.cross_entropy(lg_ce, c, label_smoothing=0.05)
                    # 2. 256-way InfoNCE against pure visual prototypes (preserves zero-shot generalization!)
                    vb = v_all[c].float()
                    lg_cl = net.log_t_clip.exp().clamp(max=40.0) * (u.float() @ vb.T)
                    lb = torch.arange(len(c), device=DEVICE)
                    loss_cl = 0.5 * (F.cross_entropy(lg_cl, lb) + F.cross_entropy(lg_cl.T, lb))
                    loss = 0.60 * loss_ce + 0.40 * loss_cl + 0.20 * F.mse_loss(qp.float(), quad_t[c]) + 0.15 * F.mse_loss(lp.float(), lay_t[c])
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            uv, _, _ = net.encode_brain(xf_v, xs_v, sid_v)
            v_all, w_all = net.get_prototypes(img_d)
            sw = vc.zrow((uv @ w_all.T).cpu().numpy())
            sv = vc.zrow((uv @ v_all.T).cpu().numpy())
        print(f"    [T3 Anc-{arch:3s} {m} {fk:8s} s{seed}] W: {quick_m(sw)[0]:.2%}/{quick_m(sw)[1]:.2%}/MRR={quick_m(sw)[3]:.4f} | V: {quick_m(sv)[0]:.2%}/MRR={quick_m(sv)[3]:.4f}", flush=True)
        sims_w.append(sw); sims_v.append(sv)
    return sum(sims_v) / len(sims_v)


def train_anchored_t2(m, raw_m, img_d, quad_t, lay_t, epochs=60):
    U = N_UNITS[m]
    use_bf16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
    s_all = [t3a.build_clean_40_250_seq(raw_m[s]) for s in range(4)]
    def zseq(x):
        fl = x.transpose(0, 1, 3, 2).reshape(-1, U)
        mu, sd = fl.mean(0), np.maximum(fl.std(0), 1e-4)
        return np.clip((x - mu[None, None, :, None]) / sd[None, None, :, None], -6, 6).astype(np.float32)
    tr_ss = [torch.as_tensor(zseq(s_all[s]), device=DEVICE) for s in range(3)]
    tr_sa = [x.mean(1) for x in tr_ss]
    xs_v = torch.as_tensor(zseq(s_all[3].mean(1)[:, None])[:, 0], device=DEVICE)
    f_sets = {}
    for fk in ("3bin_raw", "5bin"):
        fl = [lin.zscore_session(t3f.build_multibin_feat(raw_m[s], fk, "sqrt"), clip_val=6.0) for s in range(3)]
        fv = lin.zscore_unsupervised(t3f.build_multibin_feat(raw_m[3].mean(1), fk, "sqrt"), clip_val=6.0)
        tr_fs = [torch.as_tensor(x, device=DEVICE) for x in fl]
        f_sets[fk] = (tr_fs, [x.mean(1) for x in tr_fs], torch.as_tensor(fv, device=DEVICE))

    sims_w, sims_v = [], []
    for arch, fk, seed in [("tf", "3bin_raw", 311), ("tf", "5bin", 312), ("gru", "3bin_raw", 313), ("gru", "5bin", 314)]:
        torch.manual_seed(seed); np.random.seed(seed)
        rng = np.random.default_rng(seed)
        tr_fs, tr_fa, xf_v = f_sets[fk]
        D = xf_v.shape[1]
        net = AnchoredSeqNet(arch, U, D, img_d.shape[1], use_sa=False).to(DEVICE)
        other_p = [p for n, p in net.named_parameters() if n != "delta"]
        opt = torch.optim.AdamW([
            {"params": other_p, "lr": 1.3e-3, "weight_decay": 0.12},
            {"params": [net.delta], "lr": 2.0e-3, "weight_decay": 0.08},
        ])
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for ep in range(epochs):
            net.train()
            for sid in rng.permutation(3):
                sid = int(sid)
                perm = torch.randperm(N_IMAGES, device=DEVICE)
                use_s = rng.random() < 0.35
                rc = torch.randint(0, 4, (N_IMAGES,), device=DEVICE)
                for st in range(0, N_IMAGES, 256):
                    c = perm[st:st+256]
                    if len(c) < 2: continue
                    xf = (tr_fs[sid][c, rc[c]] if use_s else tr_fa[sid][c])
                    xs = (tr_ss[sid][c, rc[c]] if use_s else tr_sa[sid][c])
                    xf = xf * (1.0 + 0.18 * torch.randn(1, D, device=DEVICE)) + 0.12 * torch.randn(1, D, device=DEVICE) + 0.30 * torch.randn_like(xf)
                    xs = xs * (1.0 + 0.18 * torch.randn(1, U, 1, device=DEVICE)) + 0.12 * torch.randn(1, U, 1, device=DEVICE) + 0.25 * torch.randn_like(xs)
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        u, qp, lp = net.encode_brain(xf, xs)
                        v_all, w_all = net.get_prototypes(img_d)
                    lg_ce = net.log_t_ce.exp().clamp(max=40.0) * (u.float() @ w_all.float().T)
                    loss_ce = F.cross_entropy(lg_ce, c, label_smoothing=0.05)
                    lg_cl = net.log_t_clip.exp().clamp(max=40.0) * (u.float() @ v_all[c].float().T)
                    lb = torch.arange(len(c), device=DEVICE)
                    loss_cl = 0.5 * (F.cross_entropy(lg_cl, lb) + F.cross_entropy(lg_cl.T, lb))
                    loss = 0.60 * loss_ce + 0.40 * loss_cl + 0.20 * F.mse_loss(qp.float(), quad_t[c]) + 0.15 * F.mse_loss(lp.float(), lay_t[c])
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            uv, _, _ = net.encode_brain(xf_v, xs_v)
            v_all, w_all = net.get_prototypes(img_d)
            sw = vc.zrow((uv @ w_all.T).cpu().numpy())
            sv = vc.zrow((uv @ v_all.T).cpu().numpy())
        print(f"    [T2 Anc-{arch:3s} {m} {fk:8s} s{seed}] W: {quick_m(sw)[0]:.2%}/{quick_m(sw)[1]:.2%}/MRR={quick_m(sw)[3]:.4f} | V: {quick_m(sv)[0]:.2%}/MRR={quick_m(sv)[3]:.4f}", flush=True)
        sims_w.append(sw); sims_v.append(sv)
    return sum(sims_v) / len(sims_v)


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    img_desc_raw, quad_raw, _, lay_raw, _ = vc.compute_visual_targets(bf, DEVICE)
    def std_t(t): return ((t - t.mean(0, keepdims=True)) / (t.std(0, keepdims=True) + 1e-5)).to(DEVICE)
    img_d, quad_t, lay_t = std_t(img_desc_raw), std_t(quad_raw), std_t(lay_raw)
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE); Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)
    idx_all = np.arange(N_IMAGES)

    # ===== 1. TASK 3 ANCHORED-2748 (AlTF + AlBiGRU) =====
    print("================ TASK 3 (s1r3): ANCHORED-2748 AlTF + AlBiGRU ================", flush=True)
    t3_v55 = {}
    for m in ("mice1", "mice2"):
        sa = train_anchored_t3(m, data[m], img_d, quad_t, lay_t, epochs=60)
        np.save(CACHE / f"sim_t3_ancseq4_V_{m}.npy", sa)
        sp = vc.zrow(np.load(CACHE / f"sim_t3_v52_final_{m}.npy"))
        sb = 0.72 * sp + 0.28 * vc.zrow(sa)
        t3_v55[m] = sb
        np.save(CACHE / f"sim_t3_v56_V_{m}.npy", sb)
        print(f"  [{m}] AncSeq4-V={quick_m(sa)[0]:.2%}/T5={quick_m(sa)[1]:.2%}/MRR={quick_m(sa)[3]:.4f} | prev={quick_m(sp)[0]:.2%}/MRR={quick_m(sp)[3]:.4f} -> v5.6={quick_m(sb)[0]:.2%}/T5={quick_m(sb)[1]:.2%}/MRR={quick_m(sb)[3]:.4f}", flush=True)

    # ===== 2. TASK 2 ANCHORED-2748 (DayInv TF + BiGRU) + ER8 =====
    print("\n================ TASK 2 (s4): ANCHORED-2748 DayInv TF + BiGRU + ER8 ================", flush=True)
    t2_v55 = {}
    for m in ("mice1", "mice2"):
        tag = "m1" if m == "mice1" else "m2"
        sa = train_anchored_t2(m, data[m], img_d, quad_t, lay_t, epochs=60)
        np.save(CACHE / f"sim_t2_ancseq4_V_{m}.npy", sa)
        p_c4 = vc.zrow(np.load(CACHE / f"sim_t2_clip4_{m}.npy"))
        p_hb = vc.zrow(np.load(CACHE / f"sim_t2_deep_ens_{m}.npy"))
        p_gr = vc.zrow(np.load(CACHE / f"sim_t2_bigru4_{m}.npy"))
        p_tf = vc.zrow(np.load(CACHE / f"sim_t2_tf4_{m}.npy"))
        p_prev = 0.30 * p_c4 + 0.22 * p_hb + 0.25 * p_gr + 0.23 * p_tf
        p_seed = 0.65 * p_prev + 0.35 * vc.zrow(sa)
        print(f"  [{m}] AncSeq4-V={quick_m(sa)[0]:.2%}/T5={quick_m(sa)[1]:.2%}/MRR={quick_m(sa)[3]:.4f} | prev_seed={quick_m(p_prev)[0]:.2%}/MRR={quick_m(p_prev)[3]:.4f} -> NEW_seed={quick_m(p_seed)[0]:.2%}/MRR={quick_m(p_seed)[3]:.4f}", flush=True)

        old_p = np.load(CACHE / f"cnn_prior_t2_s4_{tag}.npy")
        rf_p = t2s.match_prior(np.load(CACHE / f"rf_cnn_t2_s4_{tag}.npy"), old_p)
        gab_p = t2s.match_prior(np.load(CACHE / f"v1gabor_t2_s4_{tag}.npy"), old_p)
        feats = [eb.build_ms_feat(data[m][s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        tr_b = [lin.zscore_session(feats[s], clip_val=6.0) for s in range(3)]
        te_b = lin.zscore_unsupervised(feats[3].mean(1), clip_val=6.0)
        mu_b, sig_b, nt_b = eb.prep_mu_sigma(tr_b)
        mr = eb.loo_ridge_svd(U_v, S_v, mu_b, 100.0).cpu().numpy()
        p_tri = 0.45 * rf_p + 0.35 * old_p + 0.20 * mr
        p_quad = 0.32 * rf_p + 0.28 * old_p + 0.25 * gab_p + 0.15 * mr
        r_tr = [np.sqrt(data[m][s, :, :, :, 8:].sum(-1) + 0.375) for s in range(3)]
        r_te = np.sqrt(data[m][3, :, :, :, 8:].sum(-1) + 0.375).mean(1)
        rel_u, _, _ = t2r.unsupervised_unit_reliability(r_tr, r_te)
        w_f_rel = np.repeat(np.clip(rel_u, 0.05, 1.0), 4)
        tr_er, te_er = t2s.build_early_reg_u4(data[m], "sqrt", 1500.0)
        mu_er, sig_er, nt_er = eb.prep_mu_sigma(tr_er)
        _, mu_eb_er_t, Sig_eb_er_t = eb.lda_with_prior(mu_er, sig_er, nt_er, torch.as_tensor(p_tri, device=DEVICE), te_er, 0.8, 0.5, return_all=True)
        _, mu_eb_er_q, Sig_eb_er_q = eb.lda_with_prior(mu_er, sig_er, nt_er, torch.as_tensor(p_quad, device=DEVICE), te_er, 0.8, 0.5, return_all=True)
        tr_el, te_el = t2s.build_early_reg_u4(data[m], "log1p", 1500.0)
        mu_el, sig_el, nt_el = eb.prep_mu_sigma(tr_el)
        _, mu_eb_el_q, Sig_eb_el_q = eb.lda_with_prior(mu_el, sig_el, nt_el, torch.as_tensor(p_quad, device=DEVICE), te_el, 0.8, 0.5, return_all=True)
        tr_es = [x - x.mean(-1, keepdims=True) for x in tr_er]
        te_es = te_er - te_er.mean(-1, keepdims=True)
        mu_es, sig_es, nt_es = eb.prep_mu_sigma(tr_es)
        p_qs = torch.as_tensor(p_quad, device=DEVICE); p_qs = p_qs - p_qs.mean(1, keepdim=True)
        _, mu_eb_es, Sig_eb_es = eb.lda_with_prior(mu_es, sig_es, nt_es, p_qs, te_es, 0.8, 0.5, return_all=True)
        _, mu_eb_bq, Sig_eb_bq = eb.lda_with_prior(mu_b, sig_b, nt_b, torch.as_tensor(p_quad, device=DEVICE), te_b, 0.8, 0.5, return_all=True)

        er8_a = sum(vc.zrow(x) for x in [
            t2r.unit_weighted_em(mu_eb_er_t, Sig_eb_er_t, te_er, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_eb_er_q, Sig_eb_er_q, te_er, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_eb_er_q, Sig_eb_er_q, te_er, p_seed, w_f_rel, 0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_eb_er_q, Sig_eb_er_q, te_er, p_seed, None,    0.35, 8, 1.8, 0.45, "ridge_to_eye", 1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_eb_er_q, Sig_eb_er_q, te_er, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, True),
            t2r.unit_weighted_em(mu_eb_el_q, Sig_eb_el_q, te_el, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_eb_es,   Sig_eb_es,   te_es, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_eb_bq,   Sig_eb_bq,   te_b,  p_seed, None,    0.35, 8, 1.8, 0.45, "ridge_to_eye", 1000.0, 0.65, 0.25, False),
        ]) / 8.0
        sp = vc.zrow(np.load(CACHE / f"sim_t2_v54_{m}.npy"))
        sb = 0.60 * sp + 0.40 * er8_a
        t2_v55[m] = sb
        np.save(CACHE / f"sim_t2_v56_V_{m}.npy", sb)
        print(f"  [{m}] prev_v54={quick_m(sp)[0]:.2%}/MRR={quick_m(sp)[3]:.4f} -> NEW_v56={quick_m(sb)[0]:.2%}/MRR={quick_m(sb)[3]:.4f}", flush=True)

    # ===== 3. EXACT FULL 2,748 OFFICIAL CUDA OCF =====
    print("\n================ EXACT FULL 2,748 OFFICIAL CUDA OCF: v5.5 vs v5.4 ================", flush=True)
    Mb15 = M_v3.clone(); Mb15.fill_diagonal_(1.5)
    for lbl, sd, b, Mb, base in [
        ("TASK 2 v5.5 (prev 40.74)", t2_v55, 7.5, Mb15, 29.98),
        ("TASK 3 v5.5 (prev 22.68)", t3_v55, 3.0, M_v3, 20.44),
    ]:
        ocfs, t1s, ws = [], [], []
        for m in ("mice1", "mice2"):
            P = torch.as_tensor(vc.sinkhorn_log(vc.zrow(sd[m]), beta=b, n_iter=80, device=DEVICE), device=DEVICE)
            sel = (P @ Mb.T).argmax(1).cpu().numpy()
            t1 = float((sel == idx_all).mean())
            ocf = score_images_ocf(bf[sel], idx_all)
            ocfs.append(ocf); t1s.append(t1); ws.append((ocf - 100*t1) / max(1 - t1, 1e-6))
        print(f"  {lbl:26s} | m1={ocfs[0]:5.2f}({t1s[0]:.2%},w={ws[0]:4.1f}) m2={ocfs[1]:5.2f}({t1s[1]:.2%},w={ws[1]:4.1f}) | MEAN={np.mean(ocfs):5.2f} ({np.mean(ocfs)-base:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
