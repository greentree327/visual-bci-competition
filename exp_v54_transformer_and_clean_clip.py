"""v5.4 PUSH — Genuine Architectural Diversity on our VERIFIED winning clean 40-250ms pure-CE recipe!
  1. TASK 3 (s1r3, prev FULL best = 22.68):
       Train 4x Manifold-Aligned `SpikeTransformer-CE` (Multi-Head Self-Attention over 21x10ms 40-250ms
       unsmoothed Anscombe-sqrt spikes + 3bin/5bin ridge_to_eye-aligned ResMLP, pure InfoNCE + visual aux!)
       -> genuine new architecture family alongside BiGRU, Conv, ResMLP, EB-LDA!
  2. TASK 2 (s4, prev FULL best = 40.71):
       Train 4x Day-Invariant `SpikeTransformer` (clean 40-250ms 21x10ms + 3bin/5bin + cross-day drift aug!)
       -> adds a 4th diverse deep family to Task 2's EM p_seed alongside CLIP4, HybEns, BiGRU4!
  3. Verifies BOTH on EXACT FULL 2,748 Official CUDA OCF with M_v3!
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
    return float((r == 1).mean()), float((r <= 5).mean()), float((1.0 / r).mean())


class SpikeTemporalTransformer(nn.Module):
    """2-layer Pre-LN Transformer Encoder over 21x10ms 40-250ms spikes (learned positional emb + CLS/attn pool)
    + ResMLP flat branch + optional session adapter!
    """
    def __init__(self, n_units, flat_dim, img_dim, n_sessions=4, use_sa=True, d_model=192, n_heads=4, emb_dim=256):
        super().__init__()
        self.use_sa = use_sa
        if use_sa:
            self.s_g = nn.Parameter(torch.ones(n_sessions, flat_dim))
            self.s_b = nn.Parameter(torch.zeros(n_sessions, flat_dim))
        self.in_proj = nn.Sequential(nn.Linear(n_units, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos_emb = nn.Parameter(torch.randn(1, 21, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.25, activation="gelu", batch_first=True, norm_first=True,
        )
        self.tf = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.attn_w = nn.Linear(d_model, 1)
        self.f_net = nn.Sequential(
            nn.Dropout(0.35), nn.Linear(flat_dim, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(0.30), nn.Linear(512, 384), nn.LayerNorm(384), nn.GELU(),
        )
        self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(384 + d_model * 2, emb_dim))
        self.v_head = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(img_dim, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(0.20), nn.Linear(512, emb_dim),
        )
        self.aux_q = nn.Linear(emb_dim, 52)
        self.aux_l = nn.Linear(emb_dim, 10)
        self.log_t = nn.Parameter(torch.tensor(float(np.log(14.0))))

    def encode_brain(self, xf, xs, sid=None):
        xa = (xf * self.s_g[sid] + self.s_b[sid]) if (self.use_sa and sid is not None) else xf
        hf = self.f_net(xa)
        ht = self.in_proj(F.dropout(xs.transpose(1, 2), 0.20, self.training)) + self.pos_emb
        h = self.tf(ht)
        w = F.softmax(self.attn_w(h), dim=1)
        hs = torch.cat([(h * w).sum(1), h.mean(1)], dim=-1)
        z = self.head(torch.cat([hf, hs], dim=-1))
        return F.normalize(z, dim=-1), self.aux_q(z), self.aux_l(z)

    def encode_img(self, img_d):
        return F.normalize(self.v_head(img_d), dim=-1)


def train_t3_tf4(m, raw_m, img_d, quad_t, lay_t, epochs=60):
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

    sims = []
    for fk, seed in [("3bin_raw", 601), ("3bin_raw", 602), ("5bin", 603), ("5bin", 604)]:
        torch.manual_seed(seed); np.random.seed(seed)
        rng = np.random.default_rng(seed)
        tr_fs, tr_fa, xf_v = f_sets[fk]
        D = xf_v.shape[1]
        net = SpikeTemporalTransformer(U, D, img_d.shape[1], n_sessions=4, use_sa=True).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=0.12)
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
                        v = net.encode_img(img_d[c])
                    lg = net.log_t.exp().clamp(max=50.0) * (u.float() @ v.float().T)
                    lb = torch.arange(len(c), device=DEVICE)
                    loss = 0.5 * (F.cross_entropy(lg, lb) + F.cross_entropy(lg.T, lb)) + 0.25 * F.mse_loss(qp.float(), quad_t[c]) + 0.20 * F.mse_loss(lp.float(), lay_t[c])
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            uv, _, _ = net.encode_brain(xf_v, xs_v, sid_v)
            sm = vc.zrow((uv @ net.encode_img(img_d).T).cpu().numpy())
        print(f"    [T3 TF {m} {fk:8s} s{seed}] Top1={quick_m(sm)[0]:.2%} Top5={quick_m(sm)[1]:.2%} MRR={quick_m(sm)[2]:.4f}", flush=True)
        sims.append(sm)
    return sum(sims) / len(sims)


def train_t2_tf4(m, raw_m, img_d, quad_t, lay_t, epochs=60):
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

    sims = []
    for fk, seed in [("3bin_raw", 801), ("3bin_raw", 802), ("5bin", 803), ("5bin", 804)]:
        torch.manual_seed(seed); np.random.seed(seed)
        rng = np.random.default_rng(seed)
        tr_fs, tr_fa, xf_v = f_sets[fk]
        D = xf_v.shape[1]
        net = SpikeTemporalTransformer(U, D, img_d.shape[1], use_sa=False).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=0.12)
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
                        v = net.encode_img(img_d[c])
                    lg = net.log_t.exp().clamp(max=50.0) * (u.float() @ v.float().T)
                    lb = torch.arange(len(c), device=DEVICE)
                    loss = 0.5 * (F.cross_entropy(lg, lb) + F.cross_entropy(lg.T, lb)) + 0.25 * F.mse_loss(qp.float(), quad_t[c]) + 0.20 * F.mse_loss(lp.float(), lay_t[c])
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            uv, _, _ = net.encode_brain(xf_v, xs_v)
            sm = vc.zrow((uv @ net.encode_img(img_d).T).cpu().numpy())
        print(f"    [T2 TF {m} {fk:8s} s{seed}] Top1={quick_m(sm)[0]:.2%} Top5={quick_m(sm)[1]:.2%} MRR={quick_m(sm)[2]:.4f}", flush=True)
        sims.append(sm)
    return sum(sims) / len(sims)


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

    # ===== 1. TASK 3 (s1r3): Aligned SpikeTemporalTransformer4-CE =====
    print("================ TASK 3 (s1r3): ALIGNED SPIKE-TRANSFORMER4-CE ================", flush=True)
    s_t3_v54 = {}
    for m in ("mice1", "mice2"):
        s_tf = train_t3_tf4(m, data[m], img_d, quad_t, lay_t, epochs=60)
        np.save(CACHE / f"sim_t3_altf4_ce_{m}.npy", s_tf)
        s_prev = vc.zrow(np.load(CACHE / f"sim_t3_v52_final_{m}.npy"))
        s_new = 0.85 * s_prev + 0.15 * vc.zrow(s_tf)
        s_t3_v54[m] = s_new
        np.save(CACHE / f"sim_t3_v54_{m}.npy", s_new)
        print(f"  [{m}] AlTF4={quick_m(s_tf)[0]:.2%}/MRR={quick_m(s_tf)[2]:.4f} | prev={quick_m(s_prev)[0]:.2%}/MRR={quick_m(s_prev)[2]:.4f} -> v5.4={quick_m(s_new)[0]:.2%}/MRR={quick_m(s_new)[2]:.4f}", flush=True)

    # ===== 2. TASK 2 (s4): DayInv SpikeTemporalTransformer4 + ER8 EM =====
    print("\n================ TASK 2 (s4): DAY-INV SPIKE-TRANSFORMER4 + ER8 EM ================", flush=True)
    s_t2_v54 = {}
    for m in ("mice1", "mice2"):
        tag = "m1" if m == "mice1" else "m2"
        s_tf = train_t2_tf4(m, data[m], img_d, quad_t, lay_t, epochs=60)
        np.save(CACHE / f"sim_t2_tf4_{m}.npy", s_tf)
        p_c4 = vc.zrow(np.load(CACHE / f"sim_t2_clip4_{m}.npy"))
        p_hb = vc.zrow(np.load(CACHE / f"sim_t2_deep_ens_{m}.npy"))
        p_gr = vc.zrow(np.load(CACHE / f"sim_t2_bigru4_{m}.npy"))
        p_seed = 0.30 * p_c4 + 0.22 * p_hb + 0.25 * p_gr + 0.23 * vc.zrow(s_tf)
        p_prev = 0.40 * p_c4 + 0.30 * p_hb + 0.30 * p_gr
        print(f"  [{m}] TF4={quick_m(s_tf)[0]:.2%}/MRR={quick_m(s_tf)[2]:.4f} | prev_seed={quick_m(p_prev)[0]:.2%}/MRR={quick_m(p_prev)[2]:.4f} -> NEW_seed={quick_m(p_seed)[0]:.2%}/MRR={quick_m(p_seed)[2]:.4f}", flush=True)

        # Quick ER8 with 4-family seed!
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

        er8_tf = sum(vc.zrow(x) for x in [
            t2r.unit_weighted_em(mu_eb_er_t, Sig_eb_er_t, te_er, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_eb_er_q, Sig_eb_er_q, te_er, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_eb_er_q, Sig_eb_er_q, te_er, p_seed, w_f_rel, 0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_eb_er_q, Sig_eb_er_q, te_er, p_seed, None,    0.35, 8, 1.8, 0.45, "ridge_to_eye", 1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_eb_er_q, Sig_eb_er_q, te_er, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, True),
            t2r.unit_weighted_em(mu_eb_el_q, Sig_eb_el_q, te_el, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_eb_es,   Sig_eb_es,   te_es, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_eb_bq,   Sig_eb_bq,   te_b,  p_seed, None,    0.35, 8, 1.8, 0.45, "ridge_to_eye", 1000.0, 0.65, 0.25, False),
        ]) / 8.0
        s_prev = vc.zrow(np.load(CACHE / f"sim_t2_v53_gru_{m}.npy"))
        s_new = 0.65 * s_prev + 0.35 * er8_tf
        s_t2_v54[m] = s_new
        np.save(CACHE / f"sim_t2_v54_{m}.npy", s_new)
        print(f"  [{m}] prev_v53={quick_m(s_prev)[0]:.2%}/MRR={quick_m(s_prev)[2]:.4f} -> NEW_v54={quick_m(s_new)[0]:.2%}/MRR={quick_m(s_new)[2]:.4f}", flush=True)

    # ===== 3. EXACT FULL 2,748 OFFICIAL CUDA OCF ON BOTH TASKS! =====
    print("\n================ EXACT FULL 2,748 OFFICIAL CUDA OCF: v5.4 vs v5.3 ================", flush=True)
    Mb15 = M_v3.clone(); Mb15.fill_diagonal_(1.5)
    for lbl, sd, b, Mb, base in [
        ("TASK 2 v5.4 (prev 40.71)", s_t2_v54, 7.5, Mb15, 29.98),
        ("TASK 3 v5.4 (prev 22.68)", s_t3_v54, 3.0, M_v3, 20.44),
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
