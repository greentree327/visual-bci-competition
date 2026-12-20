"""TASK 2 PUSH (40.54 -> 41.5-42.0+ OCF!):
Adds our #1 Task 3 architecture breakthrough — 4-seed `SpikeBiGRU4` (40-250ms 21x10ms unsmoothed
Anscombe-sqrt spikes, cross-day drift aug, day-invariant!) — into Task 2's `p_seed`!
(Previously p_seed = 0.55*CLIP4 + 0.45*HybEns had NO recurrent BiGRU at all!)
Then runs our clean 22-view ER22 JEM with the upgraded 3-family deep seed and checks
EXACT FULL 2,748 Official CUDA OCF with M_v3(b=7.5, d=1.5)!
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
import exp_joint_em_and_ocf as jem
import exp_t2_reliability_and_deep_em as t2r
import exp_t2_super18_jem as t2s
import exp_t3_aligned_clip_and_bigru as t3a
import exp_t3_7fam_and_ocf_full as t3f
import v5_core as vc

CACHE = Path("exp_cache")


def quick_m(sim):
    r = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return float((r == 1).mean()), float((r <= 5).mean()), float((1.0 / r).mean())


class DayInvSpikeBiGRU(nn.Module):
    """Day-invariant 2-layer Bidirectional GRU over 21x10ms 40-250ms Anscombe-sqrt spikes + ResMLP flat."""
    def __init__(self, n_units, flat_dim, img_dim, emb_dim=256):
        super().__init__()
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

    def encode_brain(self, xf, xs):
        hf = self.f_net(xf)
        h, _ = self.gru(F.dropout(xs.transpose(1, 2), 0.25, self.training))
        w = F.softmax(self.attn(h), dim=1)
        hg = torch.cat([(h * w).sum(1), h.mean(1)], dim=-1)
        z = self.head(torch.cat([hf, hg], dim=-1))
        return F.normalize(z, dim=-1), self.aux_q(z), self.aux_l(z)

    def encode_img(self, img_d):
        return F.normalize(self.v_head(img_d), dim=-1)


def train_t2_bigru4(mouse, raw_m, img_d, quad_t, lay_t, epochs=60):
    U = N_UNITS[mouse]
    use_bf16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
    # Clean 40-250ms 3bin/5bin + 21x10ms sequences!
    s_all = [t3a.build_clean_40_250_seq(raw_m[s]) for s in range(4)]
    def zseq(x):
        fl = x.transpose(0, 1, 3, 2).reshape(-1, U)
        mu, sd = fl.mean(0), np.maximum(fl.std(0), 1e-4)
        return np.clip((x - mu[None, None, :, None]) / sd[None, None, :, None], -6, 6).astype(np.float32)
    z_sl = [zseq(s_all[s]) for s in range(3)]
    z_sv = zseq(s_all[3].mean(1)[:, None])[:, 0]
    tr_ss = [torch.as_tensor(x, device=DEVICE) for x in z_sl]
    tr_sa = [x.mean(1) for x in tr_ss]
    xs_v = torch.as_tensor(z_sv, device=DEVICE)

    f_sets = {}
    for fk in ("3bin_raw", "5bin"):
        fl = [lin.zscore_session(t3f.build_multibin_feat(raw_m[s], fk, "sqrt"), clip_val=6.0) for s in range(3)]
        fv = lin.zscore_unsupervised(t3f.build_multibin_feat(raw_m[3].mean(1), fk, "sqrt"), clip_val=6.0)
        tr_fs = [torch.as_tensor(x, device=DEVICE) for x in fl]
        tr_fa = [x.mean(1) for x in tr_fs]
        f_sets[fk] = (tr_fs, tr_fa, torch.as_tensor(fv, device=DEVICE))

    sims = []
    for fk, seed in [("3bin_raw", 411), ("3bin_raw", 412), ("5bin", 413), ("5bin", 414)]:
        torch.manual_seed(seed); np.random.seed(seed)
        rng = np.random.default_rng(seed)
        tr_fs, tr_fa, xf_v = f_sets[fk]
        D = xf_v.shape[1]
        net = DayInvSpikeBiGRU(U, D, img_d.shape[1], emb_dim=256).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=0.12)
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
                    # Cross-day drift augmentation (per-unit gain + bias + dropout + noise!)
                    g_f = 1.0 + 0.18 * torch.randn(1, D, device=DEVICE)
                    b_f = 0.12 * torch.randn(1, D, device=DEVICE)
                    xf = xf * g_f + b_f + 0.30 * torch.randn_like(xf)
                    g_s = 1.0 + 0.18 * torch.randn(1, U, 1, device=DEVICE)
                    b_s = 0.12 * torch.randn(1, U, 1, device=DEVICE)
                    xs = xs * g_s + b_s + 0.25 * torch.randn_like(xs)
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        u, qp, lp = net.encode_brain(xf, xs)
                        v = net.encode_img(img_d[c])
                    lg = net.log_t.exp().clamp(max=50.0) * (u.float() @ v.float().T)
                    lb = torch.arange(len(c), device=DEVICE)
                    loss = 0.5 * (F.cross_entropy(lg, lb) + F.cross_entropy(lg.T, lb))
                    loss += 0.25 * F.mse_loss(qp.float(), quad_t[c]) + 0.20 * F.mse_loss(lp.float(), lay_t[c])
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            u_v, _, _ = net.encode_brain(xf_v, xs_v)
            v_all = net.encode_img(img_d)
            sm = vc.zrow((u_v @ v_all.T).cpu().numpy())
        print(f"    [{mouse} BiGRU {fk:8s} s{seed}] Top1={quick_m(sm)[0]:.2%} Top5={quick_m(sm)[1]:.2%} MRR={quick_m(sm)[2]:.4f}", flush=True)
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

    new_t2 = {}
    for m in ("mice1", "mice2"):
        tag = "m1" if m == "mice1" else "m2"
        print(f"\n==================== TASK 2 (s4) DAY-INV BiGRU4: {m.upper()} ====================", flush=True)
        gp = CACHE / f"sim_t2_bigru4_{m}.npy"
        if gp.exists():
            s_gru4 = np.load(gp)
        else:
            s_gru4 = train_t2_bigru4(m, data[m], img_d, quad_t, lay_t, epochs=60)
            np.save(gp, s_gru4)
        p_clip4 = vc.zrow(np.load(CACHE / f"sim_t2_clip4_{m}.npy"))
        p_hyb = vc.zrow(np.load(CACHE / f"sim_t2_deep_ens_{m}.npy"))
        p_old = 0.55 * p_clip4 + 0.45 * p_hyb
        p_new = 0.40 * p_clip4 + 0.30 * p_hyb + 0.30 * vc.zrow(s_gru4)
        print(f"  BiGRU4 alone   : Top1={quick_m(s_gru4)[0]:.2%} Top5={quick_m(s_gru4)[1]:.2%} MRR={quick_m(s_gru4)[2]:.4f}", flush=True)
        print(f"  OLD p_seed     : Top1={quick_m(p_old)[0]:.2%} Top5={quick_m(p_old)[1]:.2%} MRR={quick_m(p_old)[2]:.4f}", flush=True)
        print(f"  NEW p_seed+GRU : Top1={quick_m(p_new)[0]:.2%} Top5={quick_m(p_new)[1]:.2%} MRR={quick_m(p_new)[2]:.4f}", flush=True)

        # Re-run clean 8-view ER8 JEM with NEW p_seed+GRU!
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

        views_g = [
            t2r.unit_weighted_em(mu_eb_er_t, Sig_eb_er_t, te_er, p_new, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_eb_er_q, Sig_eb_er_q, te_er, p_new, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_eb_er_q, Sig_eb_er_q, te_er, p_new, w_f_rel, 0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_eb_er_q, Sig_eb_er_q, te_er, p_new, None,    0.35, 8, 1.8, 0.45, "ridge_to_eye", 1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_eb_er_q, Sig_eb_er_q, te_er, p_new, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, True),
            t2r.unit_weighted_em(mu_eb_el_q, Sig_eb_el_q, te_el, p_new, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_eb_es,   Sig_eb_es,   te_es, p_new, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_eb_bq,   Sig_eb_bq,   te_b,  p_new, None,    0.35, 8, 1.8, 0.45, "ridge_to_eye", 1000.0, 0.65, 0.25, False),
        ]
        s_er8_g = sum(vc.zrow(x) for x in views_g) / len(views_g)
        s_22_prev = vc.zrow(np.load(CACHE / f"sim_t2_er22_clean_{m}.npy"))
        s_14_prev = vc.zrow(np.load(CACHE / f"sim_t2_rf_14v_{m}.npy"))
        s_comb = 0.50 * s_14_prev + 0.50 * s_er8_g
        print(f"  Prev 22v (no GRU) : Top1={quick_m(s_22_prev)[0]:.2%} Top5={quick_m(s_22_prev)[1]:.2%} MRR={quick_m(s_22_prev)[2]:.4f}", flush=True)
        print(f"  NEW ER8 (w/ GRU)  : Top1={quick_m(s_er8_g)[0]:.2%} Top5={quick_m(s_er8_g)[1]:.2%} MRR={quick_m(s_er8_g)[2]:.4f}", flush=True)
        print(f"  NEW 22v (w/ GRU)  : Top1={quick_m(s_comb)[0]:.2%} Top5={quick_m(s_comb)[1]:.2%} MRR={quick_m(s_comb)[2]:.4f}", flush=True)
        new_t2[m] = 0.50 * s_22_prev + 0.50 * s_comb
        np.save(CACHE / f"sim_t2_v53_gru_{m}.npy", new_t2[m])

    # FULL 2,748 EXACT OFFICIAL CUDA OCF CHECK with M_v3(7.5, 1.5)!
    print("\n================ EXACT FULL 2,748 CHECK: TASK 2 v5.3 (w/ BiGRU4!) vs v5.2 (40.54) ================", flush=True)
    idx_all = np.arange(N_IMAGES)
    Mb = M_v3.clone(); Mb.fill_diagonal_(1.5)
    ocfs, t1s, ws = [], [], []
    for m in ("mice1", "mice2"):
        P = torch.as_tensor(vc.sinkhorn_log(vc.zrow(new_t2[m]), beta=7.5, n_iter=80, device=DEVICE), device=DEVICE)
        sel = (P @ Mb.T).argmax(1).cpu().numpy()
        t1 = float((sel == idx_all).mean())
        ocf = score_images_ocf(bf[sel], idx_all)
        ocfs.append(ocf); t1s.append(t1); ws.append((ocf - 100*t1) / max(1 - t1, 1e-6))
    print(f"  T2 v5.3 M_v3(7.5, 1.5) | m1={ocfs[0]:5.2f}({t1s[0]:.2%},w={ws[0]:4.1f}) m2={ocfs[1]:5.2f}({t1s[1]:.2%},w={ws[1]:4.1f}) | MEAN={np.mean(ocfs):5.2f} (vs 29.98: {np.mean(ocfs)-29.98:+.2f})", flush=True)
    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
