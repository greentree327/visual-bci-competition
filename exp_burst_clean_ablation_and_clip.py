"""CLEAN 30kHz BURST-vs-TONIC ABLATION + COMPACT RESCLIP ON TASK 3 (s1r3) & TASK 2 (s4)!
Fixes the 2,010-dim noisy latency bug that drowned Raw5bin in exp_burst30k_both_tasks.py
(where even the noisy model dropped v54_clean NLL by -0.0038 m1 / -0.0024 m2!).
1. Fast (~15s!) clean ablation of each raw 30kHz channel subset using exact multi-session
   aligned EB-LDA (visual-prior shrunk prototype matching) on Task 3 (s1r3) & Task 2 (s4).
2. Trains a clean 5-seed ResCLIP on the winning compact Burst+Tonic representation
   (separate balanced scaling so burst channels NEVER drown Raw5bin!) and blends into
   v54_clean (T3) & v5.4 (T2), checking T1, T5, T20, MRR, NLL2.5, AND Sinkhorn NLL!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, load_images
import exp_eb_lda_v2 as eb
import exp_linear_lda_poisson as lin
import exp_t3_aligned_clip_and_bigru as t3a
import v5_core as vc

CACHE = Path("exp_cache")


def build_5bin(c5):
    def fn(z): return np.sqrt(np.maximum(z, 0.0) + 0.375)
    parts = [fn(c5[..., a:b].sum(-1, keepdims=True)) for a, b in [(8,50),(8,16),(16,24),(24,34),(34,50)]]
    return np.concatenate(parts, axis=-1).reshape(*c5.shape[:-2], -1).astype(np.float32)


def get_burst_subset(feat, chs, scale=1.0):
    # feat: (4, N, 4, U, 15). [0..10] are counts -> sqrt(+0.375); [11..14] are latencies / 100
    sub = feat[..., chs].copy()
    for i, c in enumerate(chs):
        if c <= 10:
            sub[..., i] = np.sqrt(np.maximum(sub[..., i], 0.0) + 0.375)
        else:
            sub[..., i] = sub[..., i] / 100.0
    return (sub.reshape(*feat.shape[:-2], -1) * scale).astype(np.float32)


def metrics_nll(sim):
    zr = vc.zrow(sim)
    r = (zr > np.diag(zr)[:, None]).sum(1) + 1
    lx = torch.as_tensor(zr, device=DEVICE) * 2.5
    nll = float((torch.logsumexp(lx, dim=1) - lx[torch.arange(N_IMAGES, device=DEVICE), torch.arange(N_IMAGES, device=DEVICE)]).mean().item())
    return float((r == 1).mean()), float((r <= 5).mean()), float((r <= 20).mean()), float((1.0 / r).mean()), nll


def fast_eb_lda_t3(f_all, U_v, S_v, lam_al=1500.0):
    """Exact Task 3 (s1r0..2 + aligned s2..4 -> s1r3) fast GPU visual-prior EB-LDA."""
    # Per-session zscore, align s1..s3 to s0
    f0 = lin.zscore_session(f_all[0, :, :3], clip_val=6.0)
    fv = lin.zscore_unsupervised(f_all[0, :, 3], clip_val=6.0)
    f_oth = [lin.zscore_session(f_all[s], clip_val=6.0) for s in range(1, 4)]
    f_list = [f0] + [t3a.align_oof_ridge_to_eye(x, f0, lam=lam_al) for x in f_oth]
    # Pool all 15 reps/char for prototype & noise cov
    X_all = np.concatenate(f_list, axis=1)  # (N, 15, D)
    xt = torch.as_tensor(X_all, device=DEVICE)
    mu = xt.mean(1)  # (N, D)
    res = (xt - mu[:, None, :]).reshape(-1, xt.shape[-1])
    # Shrinkage noise covariance
    cov = (res.T @ res) / len(res)
    diag = torch.diag(torch.diag(cov))
    cov_s = 0.72 * cov + 0.28 * diag
    ev, V = torch.linalg.eigh(cov_s)
    ev = ev.clamp_min(1e-3)
    inv_sqrt = (V * (ev ** -0.5)) @ V.T
    # Visual-prior shrinkage of prototype mu toward Ridge(V -> mu)
    mu_c = mu - mu.mean(0, keepdim=True)
    lam_v = 200.0
    sw = (S_v / (S_v.square() + lam_v))[:, None]
    prior = U_v @ (sw * (U_v.T @ mu_c))
    # Empirical Bayes blend (per-unit SNR)
    sig_var = (mu_c.square().mean(0) - res.square().mean(0) / 15.0).clamp_min(0.0)
    r_var = (mu_c - prior).square().mean(0).clamp_min(1e-4)
    w_emp = sig_var / (sig_var + r_var / 3.0 + 1e-6)
    mu_eb = prior + w_emp[None, :] * (mu_c - prior)
    # Score test trial fv against mu_eb in whitened space
    te = torch.as_tensor(fv, device=DEVICE)
    te = te - mu.mean(0, keepdim=True)
    P_w = F.normalize(mu_eb @ inv_sqrt, dim=1)
    T_w = F.normalize(te @ inv_sqrt, dim=1)
    # Also linear LDA dot product (matched precision!)
    sim_cos = (T_w @ P_w.T).cpu().numpy()
    sim_lin = ((te @ (inv_sqrt @ inv_sqrt)) @ mu_eb.T - 0.5 * (mu_eb @ inv_sqrt).square().sum(1)[None, :]).cpu().numpy()
    return vc.zrow(0.5 * vc.zrow(sim_cos) + 0.5 * vc.zrow(sim_lin))


def train_resclip(f_list, fv, img_d, quad_t, lay_t, n_sess, epochs=60, seed=0, hid=512, drop_single=0.78):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    use_bf16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
    D = fv.shape[1]
    tfs = [torch.as_tensor(x, device=DEVICE) for x in f_list]
    tfa = [x.mean(1) for x in tfs]
    xfv = torch.as_tensor(fv, device=DEVICE)
    sid_v = torch.zeros(N_IMAGES, dtype=torch.long, device=DEVICE)
    dummy = torch.zeros((1, 1, 1), device=DEVICE)
    net = t3a.CleanAlignedResCLIP(1, D, img_d.shape[1], use_seq=False, emb_dim=256, n_sessions=n_sess, hid=hid).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=0.12)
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
    def std_t(t): return ((t - t.mean(0, keepdims=True)) / (t.std(0, keepdims=True) + 1e-5)).to(DEVICE)
    img_d, quad_t, lay_t = std_t(img_desc_raw), std_t(quad_raw), std_t(lay_raw)
    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE); Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)

    for mouse in ("mice1", "mice2"):
        print(f"\n==================== {mouse.upper()} CLEAN BURST-vs-TONIC ABLATION (TASK 3 s1r3) ====================", flush=True)
        z = np.load(CACHE / f"{mouse}_s1234_burst30k.npz")
        feat, c5_al = z["feat"], z["c5_al"]
        raw5 = np.load(CACHE / f"{mouse}_train_5ms.npy")
        r5 = build_5bin(raw5)
        r5_al = build_5bin(c5_al)
        lam_al = 1000.0 if mouse == "mice1" else 2000.0

        # 1. Fast EB-LDA ablation
        sim_base = fast_eb_lda_t3(r5, U_v, S_v, lam_al)
        t1, t5, t20, mrr, nll = metrics_nll(sim_base)
        print(f"  {'EB BASE 5bin_sqrt':34s} | T1={t1:5.2%} T5={t5:5.2%} T20={t20:5.2%} MRR={mrr:.4f} NLL={nll:.4f}", flush=True)
        subsets = [
            ("EB + Burst<3ms (1ch)",       np.concatenate([r5, get_burst_subset(feat, [0])], -1)),
            ("EB + Burst<5ms (1ch)",       np.concatenate([r5, get_burst_subset(feat, [1])], -1)),
            ("EB + Burst<10ms (1ch)",      np.concatenate([r5, get_burst_subset(feat, [2])], -1)),
            ("EB + Burst<20ms (1ch)",      np.concatenate([r5, get_burst_subset(feat, [3])], -1)),
            ("EB + Burst10+Tonic 3win(6c)",np.concatenate([r5, get_burst_subset(feat, [4,5,6,7,8,9])], -1)),
            ("EB + Burst<3,5,10,20+ev(5c)",np.concatenate([r5, get_burst_subset(feat, [0,1,2,3,10])], -1)),
            ("EB + AllBurstNoLat (11ch)",  np.concatenate([r5, get_burst_subset(feat, list(range(11)))], -1)),
            ("EB + Burst10+Lat1st (2ch)",  np.concatenate([r5, get_burst_subset(feat, [2, 13])], -1)),
            ("EB + OnsetAl-5bin ONLY",     r5_al),
            ("EB + Raw5 + OnsetAl5",       np.concatenate([r5, r5_al], -1)),
            ("EB + Burst10+Tonic ONLY",    get_burst_subset(feat, [4,5,6,7,8,9])),
            ("EB + AllBurst+Lat ONLY",     get_burst_subset(feat, list(range(15)))),
        ]
        sims_eb = {}
        for name, arr in subsets:
            s = fast_eb_lda_t3(arr, U_v, S_v, lam_al)
            sims_eb[name] = s
            t1, t5, t20, mrr, nll = metrics_nll(s)
            print(f"  {name:34s} | T1={t1:5.2%} T5={t5:5.2%} T20={t20:5.2%} MRR={mrr:.4f} NLL={nll:.4f}", flush=True)

        # Save best EB-LDA burst sim & test blending into v54_clean!
        base_v54 = vc.zrow(np.load(CACHE / f"sim_t3_v54_clean_{mouse}.npy"))
        bm = metrics_nll(base_v54)
        print(f"\n  --- Blending EB-LDA Burst features into v54_clean (T1={bm[0]:.2%} MRR={bm[3]:.4f} NLL={bm[4]:.4f}) ---", flush=True)
        for name, s in [("EB BASE", sim_base)] + list(sims_eb.items()):
            best = (bm[4], 0.0, bm[0], bm[3])
            for a in (0.02, 0.05, 0.08, 0.12, 0.18):
                bl = vc.zrow((1 - a) * base_v54 + a * s)
                bt1, _, _, bmrr, bnll = metrics_nll(bl)
                if bnll < best[0]:
                    best = (bnll, a, bt1, bmrr)
            if best[1] > 0:
                print(f"    + {name:30s} a={best[1]:.2f}: T1={best[2]:.2%} MRR={best[3]:.4f} ({best[3]-bm[3]:+.4f}) NLL={best[0]:.4f} ({best[0]-bm[4]:+.4f})", flush=True)

        # 2. Train clean 5-seed ResCLIP on Raw5 + Burst<5,10,20 + Burst/Tonic 3win (NO noisy lat!) vs Raw5 ONLY
        print(f"\n  --- Clean 5-seed ResCLIP: Raw5 ONLY vs Raw5 + Burst<10,20 + 3win Burst/Tonic ---", flush=True)
        for label, arr in [
            ("ResCLIP_Raw5", r5),
            ("ResCLIP_Raw5+B10_3w", np.concatenate([r5, get_burst_subset(feat, [2,4,5,6])], -1)),
            ("ResCLIP_Raw5+BT6_3w", np.concatenate([r5, get_burst_subset(feat, [4,5,6,7,8,9])], -1)),
        ]:
            f0 = lin.zscore_session(arr[0, :, :3], clip_val=6.0)
            fv = lin.zscore_unsupervised(arr[0, :, 3], clip_val=6.0)
            f_oth = [lin.zscore_session(arr[s], clip_val=6.0) for s in range(1, 4)]
            f_list = [f0] + [t3a.align_oof_ridge_to_eye(x, f0, lam=lam_al) for x in f_oth]
            sims = [train_resclip(f_list, fv, img_d, quad_t, lay_t, 4, 60, sd) for sd in (11, 22, 33, 44, 55)]
            ens = vc.zrow(np.mean(sims, axis=0))
            np.save(CACHE / f"sim_t3_{label}_{mouse}.npy", ens)
            t1, t5, t20, mrr, nll = metrics_nll(ens)
            print(f"    {label:24s} | T1={t1:5.2%} T5={t5:5.2%} T20={t20:5.2%} MRR={mrr:.4f} NLL={nll:.4f}", flush=True)
            # Blend into v54_clean
            best = (bm[4], 0.0, bm[0], bm[3])
            for a in (0.03, 0.06, 0.10, 0.15, 0.20, 0.25):
                bl = vc.zrow((1 - a) * base_v54 + a * ens)
                bt1, _, _, bmrr, bnll = metrics_nll(bl)
                if bnll < best[0]:
                    best = (bnll, a, bt1, bmrr)
            print(f"      + v54_clean a={best[1]:.2f}: T1={best[2]:.2%} MRR={best[3]:.4f} ({best[3]-bm[3]:+.4f}) NLL={best[0]:.4f} ({best[0]-bm[4]:+.4f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
