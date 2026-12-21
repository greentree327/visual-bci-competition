"""FAST CPU/NUMPY NEUROSCIENCE PROBE ON RAW 30 kHz TASK 3 (s1r3, mice1 & mice2):
Tests UNTRIED raw-spike / systems-neuroscience signals that NONE of our 5ms/10ms models use!
  1. Baseline: 40-250ms 5-bin sqrt counts (same-session s1r0..2 -> s1r3) via fast Ridge-LDA (cosine).
  2. Arousal / Gain normalization (Stringer 2019 / Niell & Stryker 2010):
       a. Per-trial divisive gain norm: r / (c + mean_u(r))
       b. Per-trial L2 norm
       c. Low-rank (k=1, 2, 3, 5 PCs) 0-40ms -> 40-250ms arousal regression (NO shot noise!)
       d. Within-trial PC1 removal (1st shared arousal mode in 40-250ms!)
  3. Fine-timing & Bursting directly from raw 30 kHz spike_samples (0..7499 = 250 ms):
       a. 1ms/2ms spike-timing precision / temporal jitter / onset latency
       b. ISI burst fraction (ISI < 5ms, < 10ms, < 20ms) & first-spike latency per unit!
       c. Population-onset-alignedPSTH (shift each trial by its global 35-95ms spike center/peak!)
  4. Temporal autocorrelation / trial-order check (are s1r3 test trials independent?)
  5. Second-order pairwise neuron co-firing (top-K unit-pair products within 10ms/40-250ms!)
"""
from pathlib import Path
import time
import numpy as np

DATA = Path("Kaggle data/siclink_chinese_character_decoding_dataset/train")
CACHE = Path("exp_cache")
N_IMG = 2748


def load_raw_session(mouse, sess="session1"):
    z = np.load(DATA / mouse / f"{sess}.npz", allow_pickle=False)
    gp = z["group_ptr"]
    tp = z["trial_ptr"]
    sp = z["spike_samples"]
    ui = z["unit_index"]
    tgt = z["target"]
    n_u = int(ui.max()) + 1
    # Build (N_IMG, 4) trial ranges
    cnt = np.zeros(N_IMG, dtype=np.int32)
    t_start = np.zeros((N_IMG, 4), dtype=np.int64)
    t_end = np.zeros((N_IMG, 4), dtype=np.int64)
    t_order = np.zeros((N_IMG, 4), dtype=np.int32)
    for g in range(len(tgt)):
        c = int(tgt[g])
        r = cnt[c]
        if r < 4:
            # group_ptr maps sample -> trial index
            ti = gp[g]
            t_start[c, r] = tp[ti]
            t_end[c, r] = tp[ti + 1]
            t_order[c, r] = g
            cnt[c] += 1
    assert np.all(cnt == 4)
    return sp, ui, t_start, t_end, t_order, n_u


def extract_features(sp, ui, t_start, t_end, n_u):
    # 5ms bins (50 bins, 150 samples/bin)
    c5 = np.zeros((N_IMG, 4, n_u, 50), dtype=np.float32)
    # 1ms bins only for 40..150ms? Better: directly compute ISI burst, first-spike latency, pop-onset time!
    burst5 = np.zeros((N_IMG, 4, n_u), dtype=np.float32)
    burst15 = np.zeros((N_IMG, 4, n_u), dtype=np.float32)
    lat_sum = np.zeros((N_IMG, 4, n_u), dtype=np.float32)
    lat_sq = np.zeros((N_IMG, 4, n_u), dtype=np.float32)
    first_sp = np.full((N_IMG, 4, n_u), 250.0, dtype=np.float32)
    cnt_lat = np.zeros((N_IMG, 4, n_u), dtype=np.float32)
    # 2ms fine bins in 40..140ms (50 bins * 60 samples)
    c2_early = np.zeros((N_IMG, 4, n_u, 50), dtype=np.float32)
    # Trial-level population onset (mean spike time in 35..120ms)
    pop_onset = np.zeros((N_IMG, 4), dtype=np.float32)
    # Synchrony: number of 2ms bins with >=2 simultaneous spikes? Better: per-trial 2ms pop count vector
    for c in range(N_IMG):
        for r in range(4):
            a, b = t_start[c, r], t_end[c, r]
            s = sp[a:b]
            u = ui[a:b]
            if len(s) == 0:
                continue
            bins = np.clip(s // 150, 0, 49)
            np.add.at(c5[c, r], (u, bins), 1.0)
            # spikes in 40..250ms (1200..7499)
            m40 = s >= 1200
            sm = s[m40].astype(np.float32) / 30.0  # ms
            um = u[m40]
            if len(sm) == 0:
                continue
            m_on = (sm >= 35.0) & (sm <= 120.0)
            if m_on.any():
                pop_onset[c, r] = float(sm[m_on].mean())
            else:
                pop_onset[c, r] = 75.0
            # mean spike latency & first spike latency
            np.add.at(lat_sum[c, r], um, sm)
            np.add.at(lat_sq[c, r], um, sm * sm)
            np.add.at(cnt_lat[c, r], um, 1.0)
            np.minimum.at(first_sp[c, r], um, sm)
            # 2ms fine bins in 40..140ms (1200..4199)
            m2 = (s >= 1200) & (s < 4200)
            if m2.any():
                b2 = (s[m2] - 1200) // 60
                np.add.at(c2_early[c, r], (u[m2], b2), 1.0)
            # ISI burst counts per unit (sort by (u, s))
            ord_i = np.lexsort((sm, um))
            us = um[ord_i]
            ss = sm[ord_i]
            if len(us) > 1:
                same = us[1:] == us[:-1]
                dt = ss[1:] - ss[:-1]
                b5_m = same & (dt < 5.0)
                b15_m = same & (dt < 15.0)
                if b5_m.any():
                    np.add.at(burst5[c, r], us[1:][b5_m], 1.0)
                if b15_m.any():
                    np.add.at(burst15[c, r], us[1:][b15_m], 1.0)

    lat_mean = np.where(cnt_lat > 0, lat_sum / np.maximum(cnt_lat, 1.0), 145.0)
    lat_std = np.sqrt(np.maximum(lat_sq / np.maximum(cnt_lat, 1.0) - lat_mean ** 2, 0.0))
    return dict(c5=c5, c2_early=c2_early, burst5=burst5, burst15=burst15,
                lat_mean=lat_mean, lat_std=lat_std, first_sp=first_sp, pop_onset=pop_onset)


def zsc_fit_apply(X_tr, X_te):
    # X_tr: (N, 3, D), X_te: (N, D)
    mu = X_tr.reshape(-1, X_tr.shape[-1]).mean(0, keepdims=True)
    sd = np.maximum(X_tr.reshape(-1, X_tr.shape[-1]).std(0, keepdims=True), 1e-5)
    return (np.clip((X_tr - mu) / sd, -6, 6)).astype(np.float32), (np.clip((X_te - mu) / sd, -6, 6)).astype(np.float32)


def eval_cosine_lda(X_tr, X_te, name, lam=0.0):
    # Whitened prototype matching (fast exact shrinkage LDA proxy on CPU via gram/cov!)
    tr, te = zsc_fit_apply(X_tr, X_te)
    proto = tr.mean(1)  # (N, D)
    res = (tr - proto[:, None, :]).reshape(-1, tr.shape[-1])
    cov = (res.T @ res) / len(res)
    diag = np.diag(np.diag(cov))
    if lam == 0.0:
        # auto shrink = 0.25
        cov_s = 0.75 * cov + 0.25 * diag
    else:
        cov_s = (1 - lam) * cov + lam * diag
    # inverse sqrt via eigendecomposition
    ev, V = np.linalg.eigh(cov_s)
    ev = np.maximum(ev, 1e-4)
    W = (V * (ev ** -0.5)) @ V.T
    P_w = proto @ W
    T_w = te @ W
    P_w /= np.maximum(np.linalg.norm(P_w, axis=1, keepdims=True), 1e-6)
    T_w /= np.maximum(np.linalg.norm(T_w, axis=1, keepdims=True), 1e-6)
    sim = T_w @ P_w.T
    diag_s = np.diag(sim)[:, None]
    ranks = (sim > diag_s).sum(1) + 1
    t1 = (ranks == 1).mean()
    t5 = (ranks <= 5).mean()
    t20 = (ranks <= 20).mean()
    mrr = (1.0 / ranks).mean()
    print(f"  {name:34s} | T1={t1:5.2%} T5={t5:5.2%} T20={t20:5.2%} MRR={mrr:.4f}", flush=True)
    return sim, dict(t1=t1, t5=t5, t20=t20, mrr=mrr)


def eval_blend(sim_base, sim_add, name, alphas=(0.05, 0.10, 0.20, 0.30, 0.50)):
    zb = (sim_base - sim_base.mean(1, keepdims=True)) / np.maximum(sim_base.std(1, keepdims=True), 1e-6)
    za = (sim_add - sim_add.mean(1, keepdims=True)) / np.maximum(sim_add.std(1, keepdims=True), 1e-6)
    best = (0.0, 0.0, 0.0)
    for a in alphas:
        s = (1 - a) * zb + a * za
        r = (s > np.diag(s)[:, None]).sum(1) + 1
        mrr = float((1.0 / r).mean())
        if mrr > best[0]:
            best = (mrr, a, float((r == 1).mean()))
    r0 = (zb > np.diag(zb)[:, None]).sum(1) + 1
    print(f"    + blend {name:26s}: base MRR={(1/r0).mean():.4f} ({(r0==1).mean():.2%}) -> best a={best[1]:.2f} MRR={best[0]:.4f} ({best[2]:.2%}) [{best[0]-(1/r0).mean():+.4f}]", flush=True)


def build_5bin(c5):
    def fn(z): return np.sqrt(np.maximum(z, 0.0) + 0.375)
    parts = [fn(c5[..., a:b].sum(-1, keepdims=True)) for a, b in [(8,50),(8,16),(16,24),(24,34),(34,50)]]
    return np.concatenate(parts, axis=-1).reshape(c5.shape[0], c5.shape[1], -1).astype(np.float32)


def main():
    t0 = time.time()
    for mouse in ("mice1", "mice2"):
        print(f"\n================ {mouse.upper()} RAW 30kHz NEUROSCIENCE PROBE (s1r0..2 -> s1r3) ================", flush=True)
        sp, ui, ts, te, to, n_u = load_raw_session(mouse, "session1")
        f = extract_features(sp, ui, ts, te, n_u)
        c5 = f["c5"]
        base = build_5bin(c5)  # (N, 4, U*5)
        Xtr, Xte = base[:, :3], base[:, 3]
        sim_b, _ = eval_cosine_lda(Xtr, Xte, "BASE 5bin_sqrt (40-250ms)", lam=0.25)

        # Test 2a: Per-trial divisive gain normalization (total trial spikes in 40-250ms)
        tot = c5[..., 8:50].sum(axis=(2, 3), keepdims=True)  # (N, 4, 1, 1)
        tot_mean = tot[:, :3].mean()
        for c_div in (0.25, 0.5, 1.0, 2.0):
            g = (tot + c_div * tot_mean) / (tot_mean + c_div * tot_mean)
            bd = build_5bin(c5 / g)
            s_d, _ = eval_cosine_lda(bd[:, :3], bd[:, 3], f"DivGainNorm c={c_div}", lam=0.25)
            if c_div in (0.5, 1.0):
                eval_blend(sim_b, s_d, f"DivGain c={c_div}")

        # Test 2b: Per-trial additive baseline subtraction (mean firing rate across units per trial)
        mu_u = base.mean(axis=2, keepdims=True)
        s_sub, _ = eval_cosine_lda(base[:, :3] - mu_u[:, :3], base[:, 3] - mu_u[:, 3], "SubTrialMean(additive)", lam=0.25)
        eval_blend(sim_b, s_sub, "SubTrialMean")

        # Test 2c: Low-rank (k=1,2,3) 0-40ms -> 40-250ms arousal regression!
        e0 = np.sqrt(np.maximum(c5[..., :8].sum(-1), 0.0) + 0.375)  # (N, 4, U)
        e_mu = e0[:, :3].reshape(-1, n_u).mean(0, keepdims=True)
        e_sd = np.maximum(e0[:, :3].reshape(-1, n_u).std(0, keepdims=True), 1e-5)
        e_tr = (e0[:, :3] - e_mu) / e_sd
        e_te = (e0[:, 3] - e_mu) / e_sd
        # SVD of 0-40ms residuals
        e_res = (e_tr - e_tr.mean(1, keepdims=True)).reshape(-1, n_u)
        _, _, Vt = np.linalg.svd(e_res, full_matrices=False)
        for k in (1, 2, 5):
            Vk = Vt[:k].T  # (U, k)
            Z_tr = (e_tr @ Vk).reshape(-1, k)
            Z_te = e_te @ Vk
            L_res = (Xtr - Xtr.mean(1, keepdims=True)).reshape(-1, Xtr.shape[-1])
            Z_res = ((e_tr - e_tr.mean(1, keepdims=True)) @ Vk).reshape(-1, k)
            W = np.linalg.solve(Z_res.T @ Z_res + 50.0 * np.eye(k), Z_res.T @ L_res)
            Xtr_c = Xtr - (e_tr @ Vk) @ W
            Xte_c = Xte - (e_te @ Vk) @ W
            s_lr, _ = eval_cosine_lda(Xtr_c, Xte_c, f"LowRank EarlyReg k={k}", lam=0.25)
            eval_blend(sim_b, s_lr, f"LowRankER k={k}")

        # Test 2d: Within-trial PC1 arousal removal on 40-250ms residuals!
        Xtr_z, Xte_z = zsc_fit_apply(Xtr, Xte)
        R_tr = (Xtr_z - Xtr_z.mean(1, keepdims=True)).reshape(-1, Xtr_z.shape[-1])
        # Use randomized/small covariance top eigenvectors via power iteration (fast!)
        rng = np.random.default_rng(0)
        Q = rng.standard_normal((R_tr.shape[1], 3)).astype(np.float32)
        for _ in range(15):
            Q, _ = np.linalg.qr(R_tr.T @ (R_tr @ Q))
        for k in (1, 2):
            Pk = Q[:, :k]
            s_pc, _ = eval_cosine_lda(Xtr - (Xtr_z @ Pk) @ Pk.T, Xte - (Xte_z @ Pk) @ Pk.T, f"RemoveNoisePC k={k}", lam=0.25)

        # Test 3a: Check spike timing / ISI bursts / first-spike latency / mean latency!
        b5 = np.sqrt(f["burst5"] + 0.375)
        b15 = np.sqrt(f["burst15"] + 0.375)
        lm = f["lat_mean"]
        ls = f["lat_std"]
        fs = f["first_sp"]
        s_bu, _ = eval_cosine_lda(np.concatenate([b5, b15], -1)[:, :3], np.concatenate([b5, b15], -1)[:, 3], "ISI Burst ONLY (5/15ms)", lam=0.25)
        eval_blend(sim_b, s_bu, "ISI Burst (5/15ms)")
        s_lt, _ = eval_cosine_lda(np.concatenate([lm, ls, fs], -1)[:, :3], np.concatenate([lm, ls, fs], -1)[:, 3], "Latency ONLY (mean/std/1st)", lam=0.25)
        eval_blend(sim_b, s_lt, "Latency (mean/std/1st)")
        # Combined raw-30k timing+burst
        tb = np.concatenate([b5, b15, lm, fs], axis=-1)
        s_tb, _ = eval_cosine_lda(tb[:, :3], tb[:, 3], "Timing+Burst ONLY", lam=0.25)
        eval_blend(sim_b, s_tb, "Timing+Burst")

        # Test 3b: Population-onset-aligned PSTH (shift 2ms fine bins by trial pop_onset!)
        po = f["pop_onset"]
        po_ref = float(po[:, :3].mean())
        print(f"  [diag] pop_onset mean={po_ref:.2f}ms, std={po[:, :3].std():.2f}ms (corr across reps: {np.corrcoef(po[:,0], po[:,1])[0,1]:.3f})", flush=True)
        # Re-bin 5ms shifted by (po - po_ref)
        c5_al = np.zeros_like(c5)
        for c in range(N_IMG):
            for r in range(4):
                sh = int(round((po[c, r] - po_ref) * 30.0))  # samples
                a, b = ts[c, r], te[c, r]
                s_sh = sp[a:b] - sh
                ok = (s_sh >= 0) & (s_sh < 7500)
                if ok.any():
                    np.add.at(c5_al[c, r], (ui[a:b][ok], s_sh[ok] // 150), 1.0)
        bal = build_5bin(c5_al)
        s_al, _ = eval_cosine_lda(bal[:, :3], bal[:, 3], "PopOnset-Aligned 5bin", lam=0.25)
        eval_blend(sim_b, s_al, "PopOnset-Aligned 5bin")

        # Test 3c: Check trial-order autocorrelation of total firing rate!
        r3_ord = np.argsort(to[:, 3])
        r3_tot = tot[r3_ord, 3, 0, 0]
        r3_ac1 = float(np.corrcoef(r3_tot[:-1], r3_tot[1:])[0, 1])
        r3_ac5 = float(np.corrcoef(r3_tot[:-5], r3_tot[5:])[0, 1])
        print(f"  [diag] s1r3 temporal autocorr of pop rate: lag1={r3_ac1:.3f}, lag5={r3_ac5:.3f}", flush=True)

        # Test 3d: First-2ms fine timing bins (40..140ms pooled to 10ms vs 4ms!)
        # 50 2ms bins -> 25 4ms bins -> concat first 20 bins (40..120ms) sqrt!
        c4 = np.sqrt(c2_early_sum(f["c2_early"]) + 0.375)
        s_c4, _ = eval_cosine_lda(c4[:, :3], c4[:, 3], "Fine 4ms bins (40-120ms) ONLY", lam=0.35)
        eval_blend(sim_b, s_c4, "Fine 4ms bins")

        # Test 3e: 1st-40ms (0..40ms) standalone check
        s_e0, _ = eval_cosine_lda(e0[:, :3], e0[:, 3], "Early 0-40ms ONLY", lam=0.25)
        eval_blend(sim_b, s_e0, "Early 0-40ms")

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


def c2_early_sum(c2):
    # (N, 4, U, 50) -> 2ms -> 4ms (25) -> first 15 bins (40-100ms)? Take 40-120ms = 20 bins -> (N, 4, U*20)
    # Wait keep dims manageable for LDA: pool 4ms over first 100ms? No, 5 bins of 20ms=already in base; take 10 bins of 10ms = 40-140ms!
    # Also test 20 bins of 4ms (40-120ms) -> cap D? Use first 10 bins of 6ms? Let's test 10ms bins (10 bins = 40-140ms)
    # Wait c2 has 50 2ms bins (40..140ms). Pool every 5 bins -> 10 bins of 10ms; actually let's take 8ms? Pool every 4 -> 12 bins of 8ms (40-136ms)
    c_8ms = c2[..., :48].reshape(*c2.shape[:3], 12, 4).sum(-1)
    return c_8ms.reshape(c2.shape[0], c2.shape[1], -1).astype(np.float32)


if __name__ == "__main__":
    main()
