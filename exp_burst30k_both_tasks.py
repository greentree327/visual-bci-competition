"""RAW 30kHz NEUROSCIENCE BREAKTHROUGH TEST ON BOTH TASK 3 (s1r3) & TASK 2 (s4)!
Extracts rich orthogonal 30kHz features from ALL 8 training sessions (mice1/2 x session1..4):
  - Multi-scale ISI burst counts in 40-250ms: ISI < 3ms, < 5ms, < 10ms, < 20ms
  - Burst-windowed counts: (40-100ms, 100-170ms, 170-250ms) x (burst<10ms, tonic>=10ms)
  - Spike latency features: mean, std, 1st-spike latency (rel. to 40ms), burst-1st latency
  - Trial-level pop_onset (global latency shift in 35-120ms) for onset-aligned PSTH
  - Also tests Burst+Timing standalone AND blended directly into v54_clean / v52_final (T3)
    and v5.4 (T2) — using exact same ALL-SESSION 4-prior aligned EB-LDA + ResCLIP!
Caches exp_cache/{mouse}_s1234_burst30k.npz for instant reuse in all future models!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import exp_eb_lda_v2 as eb
import exp_linear_lda_poisson as lin
import exp_t3_aligned_clip_and_bigru as t3a
import v5_core as vc

DATA = Path("Kaggle data/siclink_chinese_character_decoding_dataset/train")
CACHE = Path("exp_cache")


def extract_session_burst30k(mouse, sess):
    z = np.load(DATA / mouse / f"{sess}.npz", allow_pickle=False)
    gp, tp, sp, ui, tgt = z["group_ptr"], z["trial_ptr"], z["spike_samples"], z["unit_index"], z["target"]
    n_u = int(ui.max()) + 1
    cnt = np.zeros(N_IMAGES, dtype=np.int32)
    ts = np.zeros((N_IMAGES, 4), dtype=np.int64)
    te = np.zeros((N_IMAGES, 4), dtype=np.int64)
    for g in range(len(tgt)):
        c = int(tgt[g])
        r = cnt[c]
        if r < 4:
            ti = gp[g]
            ts[c, r] = tp[ti]
            te[c, r] = tp[ti + 1]
            cnt[c] += 1
    # Features per (c, r, u):
    # [0..3]: burst ISI <3, <5, <10, <20ms (in 40-250ms)
    # [4..6]: burst<10ms in (40-100, 100-170, 170-250ms)
    # [7..9]: tonic>=10ms in (40-100, 100-170, 170-250ms)
    # [10]: total burst events (start of a cluster with ISI<10ms)
    # [11]: lat_mean, [12]: lat_std, [13]: first_sp, [14]: first_burst_sp
    feat = np.zeros((N_IMAGES, 4, n_u, 15), dtype=np.float32)
    feat[..., 11] = 145.0
    feat[..., 13] = 250.0
    feat[..., 14] = 250.0
    # Also onset-aligned 5ms bins (50 bins)
    c5_al = np.zeros((N_IMAGES, 4, n_u, 50), dtype=np.float32)
    pop_onset = np.full((N_IMAGES, 4), 82.0, dtype=np.float32)

    for c in range(N_IMAGES):
        for r in range(4):
            s = sp[ts[c, r]:te[c, r]]
            u = ui[ts[c, r]:te[c, r]]
            if len(s) == 0:
                continue
            m40 = s >= 1200
            if not m40.any():
                continue
            sm = s[m40].astype(np.float32) / 30.0
            um = u[m40]
            m_on = (sm >= 35.0) & (sm <= 120.0)
            po = float(sm[m_on].mean()) if m_on.any() else 82.0
            pop_onset[c, r] = po

            # Onset-aligned 5ms bins (center around 82ms)
            sh = int(round((po - 82.0) * 30.0))
            s_sh = s - sh
            ok = (s_sh >= 0) & (s_sh < 7500)
            if ok.any():
                np.add.at(c5_al[c, r], (u[ok], s_sh[ok] // 150), 1.0)

            # Per-unit latencies
            cl = np.zeros(n_u, dtype=np.float32)
            ls = np.zeros(n_u, dtype=np.float32)
            lq = np.zeros(n_u, dtype=np.float32)
            np.add.at(cl, um, 1.0)
            np.add.at(ls, um, sm)
            np.add.at(lq, um, sm * sm)
            nz = cl > 0
            lm = np.where(nz, ls / np.maximum(cl, 1.0), 145.0)
            feat[c, r, :, 11] = lm
            feat[c, r, :, 12] = np.sqrt(np.maximum(lq / np.maximum(cl, 1.0) - lm * lm, 0.0))
            np.minimum.at(feat[c, r, :, 13], um, sm)

            # ISI bursts (sort by (u, sm))
            ord_i = np.lexsort((sm, um))
            us = um[ord_i]
            ss = sm[ord_i]
            # window id: 0 for [40,100), 1 for [100,170), 2 for [170,250]
            win = np.where(ss < 100.0, 0, np.where(ss < 170.0, 1, 2))
            if len(us) > 1:
                same_prev = us[1:] == us[:-1]
                dt_prev = np.where(same_prev, ss[1:] - ss[:-1], 999.0)
                dt_full = np.concatenate([[999.0], dt_prev])
                b3 = dt_full < 3.0
                b5 = dt_full < 5.0
                b10 = dt_full < 10.0
                b20 = dt_full < 20.0
                if b3.any(): np.add.at(feat[c, r, :, 0], us[b3], 1.0)
                if b5.any(): np.add.at(feat[c, r, :, 1], us[b5], 1.0)
                if b10.any():
                    np.add.at(feat[c, r, :, 2], us[b10], 1.0)
                    np.minimum.at(feat[c, r, :, 14], us[b10], ss[b10])
                    # burst events: b10 & prev was NOT b10
                    b_start = b10 & (~np.concatenate([[False], b10[:-1]]))
                    if b_start.any(): np.add.at(feat[c, r, :, 10], us[b_start], 1.0)
                if b20.any(): np.add.at(feat[c, r, :, 3], us[b20], 1.0)
                # windowed burst vs tonic
                for w_i in (0, 1, 2):
                    mw = win == w_i
                    mb = mw & b10
                    mt = mw & (~b10)
                    if mb.any(): np.add.at(feat[c, r, :, 4 + w_i], us[mb], 1.0)
                    if mt.any(): np.add.at(feat[c, r, :, 7 + w_i], us[mt], 1.0)
            else:
                np.add.at(feat[c, r, :, 7 + win[0]], us[0], 1.0)
    return feat, c5_al, pop_onset


def load_or_build(mouse):
    p = CACHE / f"{mouse}_s1234_burst30k.npz"
    if p.exists():
        z = np.load(p)
        return z["feat"], z["c5_al"], z["pop_onset"]
    t0 = time.time()
    feats, c5s, pos = [], [], []
    for s in ("session1", "session2", "session3", "session4"):
        f, c5, po = extract_session_burst30k(mouse, s)
        feats.append(f); c5s.append(c5); pos.append(po)
        print(f"  extracted {mouse}/{s} ({time.time()-t0:.1f}s)", flush=True)
    feat = np.stack(feats, 0)
    c5_al = np.stack(c5s, 0)
    pop_onset = np.stack(pos, 0)
    np.savez(p, feat=feat, c5_al=c5_al, pop_onset=pop_onset)
    return feat, c5_al, pop_onset


def prep_burst_feat(f):
    # Transform counts [0..10] with sqrt(x+0.375), latencies [11..14] linear scaled
    out = f.copy()
    out[..., :11] = np.sqrt(np.maximum(out[..., :11], 0.0) + 0.375)
    out[..., 11:15] = out[..., 11:15] / 100.0
    return out.reshape(*f.shape[:-2], -1).astype(np.float32)


def prep_aligned_5bin(c5):
    def fn(z): return np.sqrt(np.maximum(z, 0.0) + 0.375)
    parts = [fn(c5[..., a:b].sum(-1, keepdims=True)) for a, b in [(8,50),(8,16),(16,24),(24,34),(34,50)]]
    return np.concatenate(parts, axis=-1).reshape(*c5.shape[:-2], -1).astype(np.float32)


def metrics_and_nll(sim, name=""):
    zr = vc.zrow(sim)
    r = (zr > np.diag(zr)[:, None]).sum(1) + 1
    t1 = float((r == 1).mean())
    t5 = float((r <= 5).mean())
    t20 = float((r <= 20).mean())
    mrr = float((1.0 / r).mean())
    # Fast softmax NLL at b=2.5
    lx = torch.as_tensor(zr, device=DEVICE) * 2.5
    nll = float((torch.logsumexp(lx, dim=1) - lx[torch.arange(N_IMAGES, device=DEVICE), torch.arange(N_IMAGES, device=DEVICE)]).mean().item())
    if name:
        print(f"  {name:34s} | T1={t1:5.2%} T5={t5:5.2%} T20={t20:5.2%} MRR={mrr:.4f} NLL2.5={nll:.4f}", flush=True)
    return dict(t1=t1, t5=t5, t20=t20, mrr=mrr, nll=nll)


def train_resclip_fast(tr_fs, te_f, img_d, quad_t, lay_t, n_sess, epochs=55, seed=0, hid=512, drop_single=0.78):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    use_bf16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
    D = te_f.shape[1]
    tfs = [torch.as_tensor(x, device=DEVICE) for x in tr_fs]
    tfa = [x.mean(1) for x in tfs]
    xfv = torch.as_tensor(te_f, device=DEVICE)
    sid_v = torch.zeros(N_IMAGES, dtype=torch.long, device=DEVICE)
    dummy = torch.zeros((1, 1, 1), device=DEVICE)
    net = t3a.CleanAlignedResCLIP(1, D, img_d.shape[1], use_seq=False, emb_dim=256, n_sessions=n_sess, hid=hid).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=0.15)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(1, epochs + 1):
        net.train()
        s_ord = list(rng.permutation(n_sess))
        if n_sess == 4 and ep % 2 == 0:
            s_ord.append(0)
        for sid in s_ord:
            sid = int(sid)
            perm = torch.randperm(N_IMAGES, device=DEVICE)
            use_single = (rng.random() < drop_single)
            rc = torch.randint(0, tfs[sid].shape[1], (N_IMAGES,), device=DEVICE)
            for st in range(0, N_IMAGES, 256):
                c = perm[st:st+256]
                if len(c) < 2: continue
                xf = (tfs[sid][c, rc[c]] + 0.35 * torch.randn(len(c), D, device=DEVICE)) if use_single else (tfa[sid][c] + 0.25 * torch.randn(len(c), D, device=DEVICE))
                sid_t = torch.full((len(c),), sid, dtype=torch.long, device=DEVICE)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    u, qp, lp = net.encode_brain(xf, dummy, sid_t)
                    v = net.encode_img(img_d[c])
                lg = net.log_temp.exp().clamp(max=50.0) * (u.float() @ v.float().T)
                lb = torch.arange(len(c), device=DEVICE)
                loss = 0.5 * (F.cross_entropy(lg, lb) + F.cross_entropy(lg.T, lb))
                loss += 0.25 * F.mse_loss(qp.float(), quad_t[c]) + 0.20 * F.mse_loss(lp.float(), lay_t[c])
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sch.step()
    net.eval()
    with torch.no_grad():
        uv, _, _ = net.encode_brain(xfv, dummy, sid_v)
        va = net.encode_img(img_d)
        return vc.zrow((uv @ va.T).cpu().numpy())


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    img_desc_raw, quad_raw, _, lay_raw, _ = vc.compute_visual_targets(bf, DEVICE)
    def std_t(t):
        return ((t - t.mean(0, keepdims=True)) / (t.std(0, keepdims=True) + 1e-5)).to(DEVICE)
    img_d, quad_t, lay_t = std_t(img_desc_raw), std_t(quad_raw), std_t(lay_raw)

    for mouse in ("mice1", "mice2"):
        print(f"\n==================== {mouse.upper()} 30kHz BURST+TIMING EXTRACTION & TEST ====================", flush=True)
        feat, c5_al, pop_onset = load_or_build(mouse)
        bf_all = prep_burst_feat(feat)   # (4, N, 4, U*15)
        al_all = prep_aligned_5bin(c5_al)  # (4, N, 4, U*5)
        # Also concat burst + aligned 5bin + raw 5bin!
        raw5 = np.load(CACHE / f"{mouse}_train_5ms.npy")  # (4, N, 4, U, 50)
        raw5_f = prep_aligned_5bin(raw5)
        lam = 1500.0 if mouse == "mice1" else 2500.0

        # -------- TASK 3 (s1r0..2 + s2..4 -> s1r3) --------
        print(f"\n--- TASK 3 ({mouse}, s1r3) ---", flush=True)
        base_t3 = vc.zrow(np.load(CACHE / f"sim_t3_v54_clean_{mouse}.npy"))
        m_base3 = metrics_and_nll(base_t3, "BASE v54_clean")

        # Build aligned Burst-only ResCLIP (3-seed) & Burst+Raw5+OnsetAl ResCLIP (3-seed)
        def eval_t3_feat(f_all, label, seeds=(101, 202, 303)):
            f0 = lin.zscore_session(f_all[0, :, :3], clip_val=6.0)
            fv = lin.zscore_unsupervised(f_all[0, :, 3], clip_val=6.0)
            f_oth = [lin.zscore_session(f_all[s], clip_val=6.0) for s in range(1, 4)]
            f_list = [f0] + [t3a.align_oof_ridge_to_eye(x, f0, lam=lam) for x in f_oth]
            sims = [train_resclip_fast(f_list, fv, img_d, quad_t, lay_t, n_sess=4, epochs=55, seed=sd) for sd in seeds]
            ens = vc.zrow(np.mean(sims, axis=0))
            metrics_and_nll(ens, f"  {label} (3s)")
            # Blend sweep into v54_clean
            best = (m_base3["nll"], 0.0, m_base3["mrr"], m_base3["t1"])
            for a in (0.03, 0.06, 0.10, 0.15, 0.20, 0.25):
                bl = vc.zrow((1 - a) * base_t3 + a * ens)
                mb = metrics_and_nll(bl)
                if mb["nll"] < best[0]:
                    best = (mb["nll"], a, mb["mrr"], mb["t1"])
            print(f"    + v54_clean -> best a={best[1]:.2f}: T1={best[3]:.2%} MRR={best[2]:.4f} ({best[2]-m_base3['mrr']:+.4f}) NLL={best[0]:.4f} ({best[0]-m_base3['nll']:+.4f})", flush=True)
            return ens

        sim_b_t3 = eval_t3_feat(bf_all, "Burst30k+Lat ONLY")
        np.save(CACHE / f"sim_t3_burst30k_{mouse}.npy", sim_b_t3)
        sim_al_t3 = eval_t3_feat(al_all, "PopOnsetAl-5bin ONLY")
        np.save(CACHE / f"sim_t3_onsetal5_{mouse}.npy", sim_al_t3)
        cat_all = np.concatenate([raw5_f, bf_all], axis=-1)
        sim_cat_t3 = eval_t3_feat(cat_all, "Raw5bin + Burst30k+Lat")
        np.save(CACHE / f"sim_t3_raw5burst_{mouse}.npy", sim_cat_t3)

        # -------- TASK 2 (s1..s3 -> s4 avg) --------
        print(f"\n--- TASK 2 ({mouse}, s1..s3 -> s4) ---", flush=True)
        base_t2 = vc.zrow(np.load(CACHE / f"sim_t2_v54_{mouse}.npy"))
        m_base2 = metrics_and_nll(base_t2, "BASE v5.4")

        def eval_t2_feat(f_all, label, seeds=(101, 202, 303)):
            f_tr = [lin.zscore_session(f_all[s], clip_val=6.0) for s in range(3)]
            f_te = lin.zscore_unsupervised(f_all[3].mean(1), clip_val=6.0)
            # Align s1,s2 -> s0 (no leak!)
            f_list = [f_tr[0]] + [t3a.align_oof_ridge_to_eye(x, f_tr[0], lam=lam) for x in f_tr[1:]]
            # Note test is 4-rep avg: train with lower drop_single=0.35
            sims = [train_resclip_fast(f_list, f_te, img_d, quad_t, lay_t, n_sess=3, epochs=60, seed=sd, drop_single=0.35) for sd in seeds]
            ens = vc.zrow(np.mean(sims, axis=0))
            metrics_and_nll(ens, f"  {label} (3s)")
            best = (m_base2["mrr"], 0.0, m_base2["t1"], m_base2["nll"])
            for a in (0.03, 0.06, 0.10, 0.15, 0.20, 0.30):
                bl = vc.zrow((1 - a) * base_t2 + a * ens)
                mb = metrics_and_nll(bl)
                if mb["mrr"] > best[0]:
                    best = (mb["mrr"], a, mb["t1"], mb["nll"])
            print(f"    + v5.4 -> best a={best[1]:.2f}: T1={best[2]:.2%} ({best[2]-m_base2['t1']:+.2%}) MRR={best[0]:.4f} ({best[0]-m_base2['mrr']:+.4f}) NLL={best[3]:.4f}", flush=True)
            return ens

        sim_b_t2 = eval_t2_feat(bf_all, "Burst30k+Lat ONLY")
        np.save(CACHE / f"sim_t2_burst30k_{mouse}.npy", sim_b_t2)
        sim_cat_t2 = eval_t2_feat(cat_all, "Raw5bin + Burst30k+Lat")
        np.save(CACHE / f"sim_t2_raw5burst_{mouse}.npy", sim_cat_t2)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
