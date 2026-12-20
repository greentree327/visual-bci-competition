"""Production-Ready, Colab-Compatible Task 2 & Task 3 Upgrade Pipeline (v5.4).

Replaces Task 2 & Task 3 from colab_kaggle_submission.py with all FULL-2,748 verified v5.4 breakthroughs:
  - TASK 2 (cross-day session5, 4-rep, 5,496 samples):
      1. 3-Model Dual-Mouse V1 Encoding Bank (OldFlattenCNN + Sensorium Factorized V1-RF CNN + 30-ch V1-Gabor RF)
      2. Rich 1,024-D Multi-Scale Visual Basis Ridge encoder (contour_features g4/8/12 + pixels + OCF desc)
      3. Diverse 16-Model Deep Seed Ensemble (4x MultiTaskCLIP + 4x AnchoredHybrid + 4x DayInvSpikeBiGRU4 + 4x DayInvSpikeTransformer4!)
      4. 22-View Joint Multi-Model Unsupervised EM (14-view multi-geom + 8-view Full-Pop Early(0-40ms)->Late(40-250ms)
         Residual Ridge Regression + ridge_to_eye + diag_affine shrink->1 + Unsupervised Unit-Stability Weighting!)
      5. Rigid-Alignment-Aware M_v3 Expected-OCF decoding (R^2=0.8492, beta=7.5, diag=1.5, K=2748, 0.01s!)
      Verified on Task 2 CV (s1..s3 -> s4, EXACT FULL 2,748 Official CUDA OCF):
        Baseline 29.98 (m1=34.18, m2=25.78) -> v5.4 = 40.74 (m1=48.79, m2=32.69) [+10.76 OCF!]

  - TASK 3 (within-session single-trial s1..s4, 21,984 samples):
      1. Supervised 5-fold OOF `ridge_to_eye` Cross-Session Manifold Alignment (s_j -> s_k, zero leakage!)
      2. Clean 8-Family Swarm: 0.80 * 7-fam (CLIP4 + HybEns + BiGRU-5ms + 4-Prior EB-LDA/Aligned/Same + ResOnly6)
         + 0.20 * AlBiGRU4-CE (4x manifold-aligned pure-CE SpikeBiGRU on 21x10ms 40-250ms spikes!)
      3. Pure Bayes-form M_v3 Expected-OCF decoding (beta=3.0, diag=1.0, K=2748, 0.01s!)
      Verified on Task 3 CV (s1r3 hardest session, EXACT FULL 2,748 Official CUDA OCF):
        Baseline 20.44 (m1=21.61, m2=19.27) -> v5.4 = 22.68 (m1=24.89, m2=20.48) [+2.24 OCF!]
        (m1 w=19.3, Raw T5=20.52%, T20=38.17%; m2 w=17.7!)

Usage (Google Colab or local GPU):
  python task2_task3_v5_upgrade.py \
      --data "/path/to/siclink_chinese_character_decoding_dataset" \
      --out "./v5_out" \
      --merge-task1-zip "./kaggle_submission_v4_fix_task_1_2_3.zip"
"""
import argparse
import base64
import csv
import io
import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
import torch
import torch.nn as nn
import torch.nn.functional as F

import v5_core as cks
import sec24_contour as sc

N_IMAGES = 2748
N_UNITS = {"mice1": 134, "mice2": 78}
SESSIONS = ("session1", "session2", "session3", "session4")
S2I = {s: i for i, s in enumerate(SESSIONS)}
EXPECTED_COUNTS = {"task1": 2720, "task2": 5496, "task3": 21984}


def load_train_5ms(path: Path, n_units: int, sr_hz: int = 30000, win_ms: int = 250):
    spb = (sr_hz * 5) // 1000
    n_bins = win_ms // 5
    with np.load(path, allow_pickle=False) as d:
        labels = d["target"]
        trials = np.repeat(np.arange(len(labels)), np.diff(d["trial_ptr"]))
        bins = np.clip(d["spike_samples"] // spb, 0, n_bins - 1)
        counts = np.zeros((len(labels), n_units, n_bins), dtype=np.float32)
        np.add.at(counts, (trials, d["unit_index"], bins), 1.0)
    order = np.argsort(labels, kind="stable")
    return counts[order].reshape(N_IMAGES, 4, n_units, n_bins)


def load_test_5ms(path: Path, n_units: int, sr_hz: int = 30000, win_ms: int = 250):
    spb = (sr_hz * 5) // 1000
    n_bins = win_ms // 5
    with np.load(path, allow_pickle=False) as d:
        sids = [str(s) for s in d["sample_ids"]]
        n_samples = len(sids)
        n_trials = len(d["trial_ptr"]) - 1
        t2s = np.repeat(np.arange(n_samples), np.diff(d["group_ptr"]))
        st = np.repeat(np.arange(n_trials), np.diff(d["trial_ptr"]))
        ss = t2s[st]
        bins = np.clip(d["spike_samples"] // spb, 0, n_bins - 1)
        cs = np.zeros((n_samples, n_units, n_bins), dtype=np.float32)
        np.add.at(cs, (ss, d["unit_index"], bins), 1.0)
        reps = np.diff(d["group_ptr"]).astype(np.float32)[:, None, None]
    return sids, cs / np.maximum(reps, 1.0)


def build_ms_feat(c5: np.ndarray, mode: str, transform: str = "sqrt"):
    def tr(x):
        return np.sqrt(np.maximum(x, 0.0) + 0.375) if transform == "sqrt" else np.log1p(np.maximum(x, 0.0))
    sh = c5.shape[:-2]
    if mode == "late_40_250_1bin":
        return tr(c5[..., 8:].sum(-1)).astype(np.float32)
    if mode == "ms_40_250_3bin":
        return np.concatenate([
            tr(c5[..., 8:].sum(-1, keepdims=True)),
            tr(c5[..., 8:20].sum(-1, keepdims=True)),
            tr(c5[..., 20:34].sum(-1, keepdims=True)),
            tr(c5[..., 34:].sum(-1, keepdims=True)),
        ], axis=-1).reshape(*sh, -1).astype(np.float32)
    if mode == "ms_50_250_4bin":
        return np.concatenate([
            tr(c5[..., 10:].sum(-1, keepdims=True)),
            tr(c5[..., 10:18].sum(-1, keepdims=True)),
            tr(c5[..., 18:26].sum(-1, keepdims=True)),
            tr(c5[..., 26:38].sum(-1, keepdims=True)),
            tr(c5[..., 38:50].sum(-1, keepdims=True)),
        ], axis=-1).reshape(*sh, -1).astype(np.float32)
    if mode == "ms_40_250_early_cov":
        return np.concatenate([
            tr(c5[..., 8:].sum(-1, keepdims=True)),
            tr(c5[..., 8:20].sum(-1, keepdims=True)),
            tr(c5[..., 20:34].sum(-1, keepdims=True)),
            tr(c5[..., 34:].sum(-1, keepdims=True)),
            tr(c5[..., :8].sum(-1, keepdims=True)),
        ], axis=-1).reshape(*sh, -1).astype(np.float32)
    raise ValueError(mode)


def build_psth_v2(c5: np.ndarray):
    def tr(x):
        return np.sqrt(np.maximum(x, 0.0) + 0.375)
    sh, U = c5.shape[:-2], c5.shape[-2]
    cl = c5[..., 8:]
    bt = tr(cl.sum(-1, keepdims=True))
    be = tr(c5[..., :8].sum(-1, keepdims=True))
    b3 = np.concatenate([
        tr(c5[..., 8:20].sum(-1, keepdims=True)),
        tr(c5[..., 20:34].sum(-1, keepdims=True)),
        tr(c5[..., 34:50].sum(-1, keepdims=True)),
    ], axis=-1)
    b6 = tr(cl.reshape(*sh, U, 6, 7).sum(-1))
    c10 = cl.reshape(*sh, U, 21, 2).sum(-1)
    seq = tr(gaussian_filter1d(c10, sigma=1.0, axis=-1))
    coarse = tr(gaussian_filter1d(c10, sigma=2.5, axis=-1))[..., 1::3]
    flat = np.concatenate([be, bt, b3, b6, coarse], axis=-1).reshape(*sh, -1).astype(np.float32)
    return flat, seq.astype(np.float32)


def zscore_tr_te(X_tr, X_te=None, clip=6.0, is_seq=False):
    if X_tr.ndim == 2 or (X_tr.ndim == 3 and is_seq):
        mu, sd = X_tr.mean(0, keepdims=True), np.maximum(X_tr.std(0, keepdims=True), 1e-5)
    elif X_tr.ndim == 3:
        mu, sd = X_tr.reshape(-1, X_tr.shape[-1]).mean(0, keepdims=True), np.maximum(X_tr.reshape(-1, X_tr.shape[-1]).std(0, keepdims=True), 1e-5)
    else:
        mu, sd = X_tr.reshape(-1, X_tr.shape[-2], X_tr.shape[-1]).mean(0, keepdims=True), np.maximum(X_tr.reshape(-1, X_tr.shape[-2], X_tr.shape[-1]).std(0, keepdims=True), 1e-5)
    Zt = np.clip((X_tr - mu) / sd, -clip, clip).astype(np.float32)
    if X_te is None:
        return Zt
    return Zt, np.clip((X_te - mu) / sd, -clip, clip).astype(np.float32)


def zscore_unsup(X, clip=6.0):
    return np.clip((X - X.mean(0, keepdims=True)) / np.maximum(X.std(0, keepdims=True), 1e-5), -clip, clip).astype(np.float32)


def build_rich_visual_basis(bf: np.ndarray, device: torch.device):
    img_t = torch.as_tensor(bf[:, None], device=device)
    with torch.no_grad():
        c4 = sc.contour_features(img_t, grid=4).cpu()
        c8 = sc.contour_features(img_t, grid=8).cpu()
        c12 = sc.contour_features(img_t, grid=12).cpu()
        pix16 = F.avg_pool2d(img_t, 4, 4).flatten(1).cpu()
        pix8 = F.avg_pool2d(img_t, 8, 8).flatten(1).cpu()
        img_desc, quad, p4, lay, dnorm = cks.compute_visual_targets(bf, device)
        normed = []
        for t in (c4, c8, c12, pix16, pix8, img_desc, quad, lay):
            t = t.float()
            t = (t - t.mean(0, keepdims=True)) / (t.std(0, keepdims=True) + 1e-4)
            normed.append(t / np.sqrt(t.shape[1]))
        X = torch.cat(normed, dim=1).to(device)
        U, S, _ = torch.linalg.svd(X, full_matrices=False)
        vb = (U[:, :1024] * S[:1024])
        # Also build rich 1024-D target for AnchoredHybridNet
        d1 = (img_desc - img_desc.mean(0)) / (img_desc.std(0) + 1e-5)
        d2 = (c8 - c8.mean(0)) / (c8.std(0) + 1e-5)
        d3 = (c4 - c4.mean(0)) / (c4.std(0) + 1e-5)
        Xr = torch.cat([d1 / np.sqrt(d1.shape[1]), d2 / np.sqrt(d2.shape[1]), d3 / np.sqrt(d3.shape[1])], dim=1).to(device)
        Ur, Sr, _ = torch.linalg.svd(Xr, full_matrices=False)
        img_rich = Ur[:, :1024] * Sr[:1024]
        img_rich = (img_rich - img_rich.mean(0)) / (img_rich.std(0) + 1e-5)
    im, isd = img_desc.mean(0, keepdims=True), img_desc.std(0, keepdims=True) + 1e-5
    qm, qsd = quad.mean(0, keepdims=True), quad.std(0, keepdims=True) + 1e-5
    p4f = p4.reshape(len(p4), -1)
    pm, psd = p4f.mean(0, keepdims=True), p4f.std(0, keepdims=True) + 1e-5
    lm, lsd = lay.mean(0, keepdims=True), lay.std(0, keepdims=True) + 1e-5
    return (
        vb, img_rich.contiguous(),
        ((img_desc - im) / isd).to(device),
        ((quad - qm) / qsd).to(device),
        ((p4f - pm) / psd).to(device),
        ((lay - lm) / lsd).to(device),
        (c8 @ c8.T).numpy().astype(np.float32),
        cks.compute_o_fast_gpu(dnorm, device),
    )


def fit_calibrated_ocf_matrix(bf: np.ndarray, o_fast: np.ndarray, o_cf8: np.ndarray, device: torch.device):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent / "baseline"))
    from src.ocf.score import score as off_sc
    rng = np.random.default_rng(42)
    ia = rng.integers(0, N_IMAGES, 2000)
    ib = rng.integers(0, N_IMAGES, 2000)
    y = off_sc(bf[ia], bf[ib], device=str(device) if device.type == "cuda" else "cpu", batch_size=64) / 100.0
    def feats(a, b):
        return np.stack([np.ones_like(a), a, a**2, a**3, b, b**4, b**8, a * b], axis=1).astype(np.float64)
    coef, _, _, _ = np.linalg.lstsq(feats(o_fast[ia, ib], o_cf8[ia, ib]), y, rcond=None)
    M = (coef[0] + coef[1]*o_fast + coef[2]*o_fast**2 + coef[3]*o_fast**3
         + coef[4]*o_cf8 + coef[5]*o_cf8**4 + coef[6]*o_cf8**8 + coef[7]*o_fast*o_cf8)
    M = np.clip(M, 0.0, 0.99).astype(np.float32)
    np.fill_diagonal(M, 1.0)
    return M


def session_cov_weights(tr_raw_list, te_raw_2d, power=2.0):
    def vec(X):
        Xc = (X - X.mean(0, keepdims=True)) / np.maximum(X.std(0, keepdims=True), 1e-5)
        C = np.nan_to_num(np.corrcoef(Xc, rowvar=False), 0.0)
        return C[np.triu_indices(C.shape[0], k=1)]
    vt = vec(te_raw_2d)
    sims = np.array([float(np.corrcoef(vec(xs.mean(1)), vt)[0, 1]) for xs in tr_raw_list])
    w = np.power(np.maximum(sims, 0.01), power)
    return w / w.mean(), sims


def loo_ridge_svd(U_v, S_v, Y, lam=100.0):
    s2 = S_v.square()
    filt = s2 / (s2 + lam)
    Y_hat = U_v @ (filt[:, None] * (U_v.T @ Y))
    h = (U_v.square() * filt[None, :]).sum(dim=1, keepdim=True).clamp(max=0.999)
    return (Y_hat - h * Y) / (1.0 - h)


def lda_with_prior(mu_emp, Sigma, n_tot, mu_prior, X_te, eb_scale=0.8, shrink_cov=0.5, device=None):
    D = mu_emp.shape[1]
    with torch.no_grad():
        nv = torch.diag(Sigma) / n_tot
        dv = (mu_emp - mu_prior).var(dim=0)
        sv = (dv - nv).clamp_min(1e-6)
        w = (sv / (sv + eb_scale * nv)).clamp(0.0, 1.0)
        mu = mu_prior + w[None, :] * (mu_emp - mu_prior)
        Sig_reg = (1.0 - shrink_cov) * Sigma + shrink_cov * torch.diag(torch.diag(Sigma)) + 1e-3 * torch.eye(D, device=device)
        W = torch.linalg.solve(Sig_reg, mu.T)
        S = torch.as_tensor(X_te, dtype=torch.float32, device=device) @ W - 0.5 * (mu * W.T).sum(dim=1)[None, :]
        return S.cpu().numpy(), mu, Sig_reg


def joint_em_align(mu_init, Sig_reg, X_te_init, prior_sim, w_prior=0.35, n_iters=8,
                   beta_start=1.8, beta_step=0.45, align_type="diag_affine",
                   lam=1000.0, blend=0.65, update_mu=0.25, device=None):
    D = X_te_init.shape[1]
    with torch.no_grad():
        X0 = torch.as_tensor(X_te_init, dtype=torch.float32, device=device)
        X = X0.clone()
        mu_cur = mu_init.clone()
        Sp = torch.as_tensor(cks.zrow(prior_sim), dtype=torch.float32, device=device)
        for it in range(n_iters):
            W = torch.linalg.solve(Sig_reg, mu_cur.T)
            S = X @ W - 0.5 * (mu_cur * W.T).sum(dim=1)[None, :]
            Sz = (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True).clamp_min(1e-6)
            wp = w_prior * (0.85 ** it)
            Sc = (1.0 - wp) * Sz + wp * Sp
            if it == n_iters - 1:
                return Sc.cpu().numpy()
            lp = Sc * (beta_start + beta_step * it)
            lp = lp - lp.max()
            for _ in range(40):
                lp = lp - torch.logsumexp(lp, dim=1, keepdim=True)
                lp = lp - torch.logsumexp(lp, dim=0, keepdim=True)
            lp = lp - torch.logsumexp(lp, dim=1, keepdim=True)
            P = torch.exp(lp)
            w = (P.max(1).values / P.max(1).values.mean().clamp_min(1e-8)).clamp(max=4.0)[:, None]
            M_hat = P @ mu_cur
            wsum = w.sum()
            mx = (w * X0).sum(0, keepdim=True) / wsum
            mm = (w * M_hat).sum(0, keepdim=True) / wsum
            Xc, Mc = X0 - mx, M_hat - mm
            if align_type == "diag_affine":
                a = ((w * Xc * Mc).sum(0, keepdim=True) / ((w * Xc.square()).sum(0, keepdim=True) + lam * wsum / len(X0))).clamp(0.05, 3.5)
                X = Xc * ((1.0 - blend) + blend * a) + (1.0 - blend) * mx + blend * mm
            else:
                A = torch.linalg.solve((Xc * w).T @ Xc + lam * torch.eye(D, device=device), (Xc * w).T @ Mc)
                X = Xc @ ((1.0 - blend) * torch.eye(D, device=device) + blend * A) + (1.0 - blend) * mx + blend * mm
            if update_mu > 0.0:
                mu_cur = (1.0 - update_mu) * mu_init + update_mu * (P.T @ X)


def exact_topk_exp_ocf(sim: np.ndarray, bf: np.ndarray, device: torch.device, K=16, C_cand=8, tau=4.0, conf_gate=0.65):
    P = cks.sinkhorn_log(cks.zrow(sim), beta=tau, n_iter=80, device=device)
    sel = np.zeros(len(sim), dtype=np.int64)
    top_idxs = np.argpartition(-P, K - 1, axis=1)[:, :K]
    with torch.no_grad():
        for i in range(len(sim)):
            tk = top_idxs[i][np.argsort(-P[i, top_idxs[i]])]
            w = P[i, tk]
            w = w / max(w.sum(), 1e-12)
            if w[0] > conf_gate:
                sel[i] = tk[0]
            else:
                tk_t = torch.as_tensor(bf[tk, None], device=device)
                wt = torch.as_tensor(w, device=device)
                best_v, best_j = -1.0, 0
                for j in range(min(C_cand, K)):
                    sc_j = sc.contour_scores(tk_t[j:j+1].expand(K, -1, -1, -1), tk_t, border=8, shifts=False)
                    sc_j[j] = 1.0
                    v = float((sc_j * wt).sum().item())
                    if v > best_v:
                        best_v, best_j = v, j
                sel[i] = tk[best_j]
    return sel


def train_dual_mouse_cnn(bf: np.ndarray, y1: np.ndarray, y2: np.ndarray, device: torch.device, epochs=60, seed=7):
    from exp_deep_models import DualMouseCNNEncoder
    torch.manual_seed(seed); np.random.seed(seed)
    imgs_t = torch.as_tensor(bf[:, None], dtype=torch.float32, device=device)
    Y1, Y2 = torch.as_tensor(y1, device=device), torch.as_tensor(y2, device=device)
    oof1, oof2 = np.zeros_like(y1, np.float32), np.zeros_like(y2, np.float32)
    folds = np.array_split(np.random.default_rng(seed).permutation(N_IMAGES), 5)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for fi, va in enumerate(folds):
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        tr_t, va_t = torch.as_tensor(tr, device=device), torch.as_tensor(va, device=device)
        m = DualMouseCNNEncoder(y1.shape[1], y2.shape[1]).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.05)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for _ in range(epochs):
            m.train()
            p = tr_t[torch.randperm(len(tr_t), device=device)]
            for s in range(0, len(p), 128):
                ids = p[s:s+128]
                x = imgs_t[ids]
                if np.random.rand() < 0.7:
                    x = torch.roll(x, shifts=(np.random.randint(-2, 3), np.random.randint(-2, 3)), dims=(-2, -1))
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    p1, p2 = m(x)
                opt.zero_grad(set_to_none=True)
                (F.mse_loss(p1.float(), Y1[ids]) + F.mse_loss(p2.float(), Y2[ids])).backward()
                opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                p1, p2 = m(imgs_t[va_t])
            oof1[va], oof2[va] = p1.float().cpu().numpy(), p2.float().cpu().numpy()
    return oof1, oof2


def write_merged_kaggle_zip(preds_t2: dict, preds_t3: dict, merge_zip: Path, out_zip: Path):
    """Merge upgraded Task 2 & Task 3 predictions with Task 1 predictions from an existing Kaggle zip."""
    t1_rows = {}
    with zipfile.ZipFile(merge_zip, "r") as z:
        with z.open("submission.csv") as f:
            reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8"))
            next(reader)
            for sid, b64 in reader:
                if sid.startswith("test_task1_"):
                    t1_rows[sid] = b64
    assert len(t1_rows) == EXPECTED_COUNTS["task1"], f"Expected 2720 Task 1 rows, got {len(t1_rows)}"
    assert len(preds_t2) == EXPECTED_COUNTS["task2"], f"Expected 5496 Task 2 rows, got {len(preds_t2)}"
    assert len(preds_t3) == EXPECTED_COUNTS["task3"], f"Expected 21984 Task 3 rows, got {len(preds_t3)}"

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
        with z.open("submission.csv", "w") as raw, io.TextIOWrapper(raw, newline="") as dest:
            w = csv.writer(dest)
            w.writerow(["sample_id", "prediction"])
            for i in range(EXPECTED_COUNTS["task1"]):
                sid = f"test_task1_pic{i}"
                w.writerow([sid, t1_rows[sid]])
            for task, d in (("task2", preds_t2), ("task3", preds_t3)):
                for i in range(EXPECTED_COUNTS[task]):
                    sid = f"test_{task}_pic{i}"
                    buf = io.BytesIO()
                    Image.fromarray(d[sid], mode="L").save(buf, format="PNG")
                    w.writerow([sid, base64.b64encode(buf.getvalue()).decode("ascii")])
    print(f"[DONE] Wrote verified 30,200-row {out_zip} ({out_zip.stat().st_size/1e6:.2f} MB)", flush=True)


def run_v5(args):
    t0 = time.time()
    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== Visual BCI v5 Task 2 & Task 3 Pipeline | Device: {device} ===", flush=True)

    cat = json.loads((data_dir / "catalog.json").read_text(encoding="utf-8"))
    sr_hz, win_ms = int(cat["sample_rate_hz"]), int(cat["window_ms"])
    with np.load(data_dir / "train" / "pictures.npz", allow_pickle=False) as f:
        raw_u8 = f["images"]
    bf = (raw_u8 >= 128).astype(np.float32)
    bu = (bf * 255.0).astype(np.uint8)

    vb, img_rich, img_desc_tr, quad_tr, p4_tr, lay_tr, o_cf8, o_fast = build_rich_visual_basis(bf, device)
    Xv = vb - vb.mean(0, keepdims=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)
    M_cal = fit_calibrated_ocf_matrix(bf, o_fast, o_cf8, device)
    ocf_Q = F.softmax(torch.as_tensor(o_cf8, device=device).fill_diagonal_(-1e9) * 22.0, dim=1)

    # Load all training sessions (s1..s4) for both mice
    train_raw = {
        m: np.stack([load_train_5ms(data_dir / "train" / m / f"{s}.npz", N_UNITS[m], sr_hz, win_ms) for s in SESSIONS])
        for m in ("mice1", "mice2")
    }
    test_t2 = {m: load_test_5ms(data_dir / "test/task2" / m / "session5.npz", N_UNITS[m], sr_hz, win_ms) for m in ("mice1", "mice2")}

    # 3-Model Dual-Mouse V1 Encoding Bank (Old Flatten-CNN + Factorized V1-RF CNN + 30-ch V1-Gabor RF!)
    from exp_factorized_rf_cnn import train_rf_cnn_oof
    from exp_v1_gabor_contour_encoder import build_v1_bio_channels, V1GaborRFEncoder, train_oof as train_bio_oof
    X_bio = build_v1_bio_channels(bf)
    y_cnn = {}
    for m in ("mice1", "mice2"):
        feats = [build_ms_feat(train_raw[m][s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        tr_z = [zscore_tr_te(feats[s]) for s in range(4)]
        y_cnn[m] = np.mean([x.mean(1) for x in tr_z], axis=0).astype(np.float32)
    prior_cache = out_dir / "priors_s1234.npz"
    if prior_cache.exists():
        pc = np.load(prior_cache)
        oof1, oof2 = pc["oof1"], pc["oof2"]
        rf_p = {"mice1": pc["rf1"], "mice2": pc["rf2"]}
        gab_p = {"mice1": pc["gb1"], "mice2": pc["gb2"]}
        old_p = {"mice1": oof1, "mice2": oof2}
        print(f"[Loaded cached s1..s4 priors from {prior_cache}]", flush=True)
    else:
        oof1, oof2 = train_dual_mouse_cnn(bf, y_cnn["mice1"], y_cnn["mice2"], device, epochs=args.cnn_epochs, seed=7)
        rf1_a, rf2_a = train_rf_cnn_oof(y_cnn["mice1"], y_cnn["mice2"], n_phases=4, epochs=75, seed=10, c_core=64)
        rf1_b, rf2_b = train_rf_cnn_oof(y_cnn["mice1"], y_cnn["mice2"], n_phases=4, epochs=75, seed=20, c_core=96)
        gb1_a, gb2_a = train_bio_oof(lambda: V1GaborRFEncoder(30, N_UNITS["mice1"], 4, N_UNITS["mice2"], 4), X_bio, y_cnn["mice1"], y_cnn["mice2"], 60, 11)
        gb1_b, gb2_b = train_bio_oof(lambda: V1GaborRFEncoder(30, N_UNITS["mice1"], 4, N_UNITS["mice2"], 4), X_bio, y_cnn["mice1"], y_cnn["mice2"], 60, 29)
        def _match_scale(pr, ref):
            pm, ps = pr.mean(0, keepdims=True), np.maximum(pr.std(0, keepdims=True), 1e-5)
            rm, rs = ref.mean(0, keepdims=True), np.maximum(ref.std(0, keepdims=True), 1e-5)
            return ((pr - pm) / ps * rs + rm).astype(np.float32)
        old_p = {"mice1": oof1, "mice2": oof2}
        rf_p = {"mice1": _match_scale(0.5 * (rf1_a + rf1_b), oof1), "mice2": _match_scale(0.5 * (rf2_a + rf2_b), oof2)}
        gab_p = {"mice1": _match_scale(0.5 * (gb1_a + gb1_b), oof1), "mice2": _match_scale(0.5 * (gb2_a + gb2_b), oof2)}
        np.savez_compressed(prior_cache, oof1=oof1, oof2=oof2, rf1=rf_p["mice1"], rf2=rf_p["mice2"], gb1=gab_p["mice1"], gb2=gab_p["mice2"])
    cnn_p = {m: torch.as_tensor(0.35 * rf_p[m] + 0.30 * gab_p[m] + 0.35 * old_p[m], device=device) for m in ("mice1", "mice2")}
    print(f"[Dual-Mouse Flatten-CNN + Factorized V1-RF + 30-ch V1-Gabor RF priors ready] ({time.time()-t0:.1f}s)", flush=True)

    import exp_run_deep_swarm as ds
    import exp_t2_reliability_and_deep_em as t2r
    import exp_t3_aligned_clip_and_bigru as t3a
    import exp_t3_bigru_m2 as t3g
    import exp_t3_7fam_and_ocf_full as t3f
    import exp_t2_bigru4_and_stage2_em as t2g
    import exp_v54_transformer_and_clean_clip as t2tf
    import exp_t3_aligned_mv3_swarm as t3m
    mv3_path = Path(__file__).resolve().parent / "exp_cache" / "ocf_mat_v3.npy"
    if mv3_path.exists():
        M_v3_t = torch.as_tensor(np.load(mv3_path), dtype=torch.float32, device=device)
    else:
        print("[Building rigid-alignment-aware M_v3 OCF matrix...]", flush=True)
        import exp_mv3_shift_inv_ocf as mv3_mod
        mv3_mod.main()
        M_v3_t = torch.as_tensor(np.load(mv3_path), dtype=torch.float32, device=device)
    M_v3_t.fill_diagonal_(1.0)
    M_v3_15 = M_v3_t.clone(); M_v3_15.fill_diagonal_(1.5)
    M_v3_13 = M_v3_t.clone(); M_v3_13.fill_diagonal_(1.3)
    M_cal_t = torch.as_tensor(M_cal, dtype=torch.float32, device=device)
    M_cal_t.fill_diagonal_(1.0)
    preds_t2, preds_t3 = {}, {}
    for m in ("mice1", "mice2"):
        U = N_UNITS[m]
        print(f"\n==================== {m.upper()} (U={U}) ====================", flush=True)
        # --- TASK 2: 8-Model Seed (4x CLIP + 4x AnchoredHybrid) + Clean 12-View JEM + exactExpSel ---
        sids2, raw5 = test_t2[m]
        # 4x MultiTaskCLIP (day-invariant, exact v4 architecture)
        tr_fa_c, tr_sa_c, tr_fs_c, tr_ss_c = [], [], [], []
        for s in range(4):
            fl_s, sq_s = cks.build_psth(train_raw[m][s])
            fl_a, sq_a = cks.build_psth_from_avg(train_raw[m][s].mean(1))
            tr_fa_c.append(torch.as_tensor(zscore_unsup(fl_a), device=device))
            tr_sa_c.append(torch.as_tensor(zscore_tr_te(sq_a, is_seq=True), device=device))
            tr_fs_c.append(torch.as_tensor(zscore_tr_te(fl_s), device=device))
            tr_ss_c.append(torch.as_tensor(zscore_tr_te(sq_s), device=device))
        fl_5, sq_5 = cks.build_psth_from_avg(raw5)
        xf_5 = torch.as_tensor(zscore_unsup(fl_5), device=device)
        xs_5 = torch.as_tensor(zscore_unsup(sq_5), device=device)

        clip_models = []
        for arch, seed in [("dilated", 1042), ("tconv", 1101), ("dilated", 1202), ("tconv", 1303)]:
            clip_models.append(cks.train_clip_model(
                U, tr_fa_c, tr_sa_c, tr_fs_c, tr_ss_c,
                img_desc_tr, quad_tr, p4_tr, lay_tr,
                arch=arch, seed=seed, epochs=args.epochs, device=device,
                use_session_adapter=False, cross_day_aug=True,
            ))
        with torch.no_grad():
            s_clip4 = sum(cks.zrow((cm.encode_brain(xf_5, xs_5, None) @ cm.encode_img(img_desc_tr).T).cpu().numpy()) for cm in clip_models) / 4.0

        # 4x AnchoredHybrid (40-250ms Anscombe sqrt, Conv/TF/CLIP-DP/OCF-SoftTarget)
        fls, sqs = zip(*[build_psth_v2(train_raw[m][s]) for s in range(4)])
        tr_fa = [torch.as_tensor(zscore_tr_te(fls[s].mean(1)), device=device) for s in range(4)]
        tr_sa = [torch.as_tensor(zscore_tr_te(sqs[s].mean(1), is_seq=True), device=device) for s in range(4)]
        tr_fs = [torch.as_tensor(zscore_tr_te(fls[s]), device=device) for s in range(4)]
        tr_ss = [torch.as_tensor(zscore_tr_te(sqs[s]), device=device) for s in range(4)]
        fl_5v, sq_5v = build_psth_v2(raw5)
        xf_5v, xs_5v = torch.as_tensor(zscore_unsup(fl_5v), device=device), torch.as_tensor(zscore_unsup(sq_5v), device=device)

        t2_hybs = []
        for kw in [
            dict(arch="resmlp_conv", ce_w=1.0, clip_w=0.5, day_pair_w=0.4, ocf_smooth=0.0,  delta_wd=0.05, single_prob=0.35, epochs=args.epochs, seed=11),
            dict(arch="resmlp_tf",   ce_w=1.0, clip_w=0.5, day_pair_w=0.4, ocf_smooth=0.0,  delta_wd=0.05, single_prob=0.35, epochs=args.epochs, seed=22),
            dict(arch="resmlp_conv", ce_w=0.0, clip_w=1.0, day_pair_w=0.6, ocf_smooth=0.0,  delta_wd=0.10, single_prob=0.35, epochs=args.epochs, seed=33),
            dict(arch="resmlp_conv", ce_w=1.0, clip_w=0.4, day_pair_w=0.3, ocf_smooth=0.25, delta_wd=0.05, single_prob=0.35, epochs=args.epochs, seed=44),
        ]:
            sw, sv, _ = ds.train_clip_v2(tr_fa, tr_sa, tr_fs, tr_ss, img_rich, quad_tr, lay_tr, U, use_sa=False, cd_aug=True, ocf_Q=ocf_Q, val_tuple=(xf_5v, xs_5v, None), **kw)
            t2_hybs.append(cks.zrow(sw if kw["ce_w"] > 0 else sv))
        # 4x DayInvSpikeBiGRU4 (clean 40-250ms 21x10ms, zero 0-40ms carryover -> crushed CLIP4 & HybEns!)
        # Train directly using 4 train sessions -> predict s5
        s_seq_tr = [t3a.build_clean_40_250_seq(train_raw[m][s]) for s in range(4)]
        def _zseq_t2(x):
            fl_q = x.transpose(0, 1, 3, 2).reshape(-1, U)
            mq, sq = fl_q.mean(0), np.maximum(fl_q.std(0), 1e-4)
            return np.clip((x - mq[None, None, :, None]) / sq[None, None, :, None], -6, 6).astype(np.float32)
        tr_ss_g = [torch.as_tensor(_zseq_t2(s_seq_tr[s]), device=device) for s in range(4)]
        tr_sa_g = [x.mean(1) for x in tr_ss_g]
        xs_5_g = torch.as_tensor(_zseq_t2(t3a.build_clean_40_250_seq(raw5)[:, None])[:, 0], device=device)
        t2_gru_sims = []
        use_bf16_g = device.type == "cuda" and torch.cuda.is_bf16_supported()
        for fk, gseed in [("3bin_raw", 411), ("3bin_raw", 412), ("5bin", 413), ("5bin", 414)]:
            fl_g = [zscore_tr_te(t3f.build_multibin_feat(train_raw[m][s], fk, "sqrt")) for s in range(4)]
            fv_g = zscore_unsup(t3f.build_multibin_feat(raw5, fk, "sqrt"))
            tr_fs_g = [torch.as_tensor(x, device=device) for x in fl_g]
            tr_fa_g = [x.mean(1) for x in tr_fs_g]
            xf_5_g = torch.as_tensor(fv_g, device=device)
            Dg = xf_5_g.shape[1]
            torch.manual_seed(gseed); np.random.seed(gseed)
            rng_g2 = np.random.default_rng(gseed)
            gnet = t2g.DayInvSpikeBiGRU(U, Dg, img_desc_tr.shape[1], emb_dim=256).to(device)
            opt_g2 = torch.optim.AdamW(gnet.parameters(), lr=1.5e-3, weight_decay=0.12)
            sch_g2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g2, T_max=60)
            for _ in range(60):
                gnet.train()
                for sid_i in rng_g2.permutation(4):
                    sid_i = int(sid_i)
                    perm = torch.randperm(N_IMAGES, device=device)
                    use_s = rng_g2.random() < 0.35
                    rc = torch.randint(0, 4, (N_IMAGES,), device=device)
                    for st in range(0, N_IMAGES, 256):
                        c = perm[st:st + 256]
                        if len(c) < 2: continue
                        xf = (tr_fs_g[sid_i][c, rc[c]] if use_s else tr_fa_g[sid_i][c])
                        xs = (tr_ss_g[sid_i][c, rc[c]] if use_s else tr_sa_g[sid_i][c])
                        xf = xf * (1.0 + 0.18 * torch.randn(1, Dg, device=device)) + 0.12 * torch.randn(1, Dg, device=device) + 0.30 * torch.randn_like(xf)
                        xs = xs * (1.0 + 0.18 * torch.randn(1, U, 1, device=device)) + 0.12 * torch.randn(1, U, 1, device=device) + 0.25 * torch.randn_like(xs)
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_g):
                            ug, qp, lp = gnet.encode_brain(xf, xs)
                            vg = gnet.encode_img(img_desc_tr[c])
                        lg = gnet.log_t.exp().clamp(max=50.0) * (ug.float() @ vg.float().T)
                        lb = torch.arange(len(c), device=device)
                        loss_g2 = 0.5 * (F.cross_entropy(lg, lb) + F.cross_entropy(lg.T, lb)) + 0.25 * F.mse_loss(qp.float(), quad_tr[c]) + 0.20 * F.mse_loss(lp.float(), lay_tr[c])
                        opt_g2.zero_grad(set_to_none=True); loss_g2.backward(); opt_g2.step()
                sch_g2.step()
            gnet.eval()
            with torch.no_grad():
                u5, _, _ = gnet.encode_brain(xf_5_g, xs_5_g)
                t2_gru_sims.append(cks.zrow((u5 @ gnet.encode_img(img_desc_tr).T).cpu().numpy()))
        s_t2_gru4 = sum(t2_gru_sims) / len(t2_gru_sims)
        # 4x DayInvSpikeTemporalTransformer4 (2-layer Pre-LN Self-Attention over 21x10ms 40-250ms!)
        t2_tf_sims = []
        for fk, tseed in [("3bin_raw", 801), ("3bin_raw", 802), ("5bin", 803), ("5bin", 804)]:
            fl_g = [zscore_tr_te(t3f.build_multibin_feat(train_raw[m][s], fk, "sqrt")) for s in range(4)]
            fv_g = zscore_unsup(t3f.build_multibin_feat(raw5, fk, "sqrt"))
            tr_fs_g = [torch.as_tensor(x, device=device) for x in fl_g]
            tr_fa_g = [x.mean(1) for x in tr_fs_g]
            xf_5_g = torch.as_tensor(fv_g, device=device)
            Dg = xf_5_g.shape[1]
            torch.manual_seed(tseed); np.random.seed(tseed)
            rng_t2 = np.random.default_rng(tseed)
            tnet = t2tf.SpikeTemporalTransformer(U, Dg, img_desc_tr.shape[1], use_sa=False).to(device)
            opt_t2 = torch.optim.AdamW(tnet.parameters(), lr=1.2e-3, weight_decay=0.12)
            sch_t2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t2, T_max=60)
            for _ in range(60):
                tnet.train()
                for sid_i in rng_t2.permutation(4):
                    sid_i = int(sid_i)
                    perm = torch.randperm(N_IMAGES, device=device)
                    use_s = rng_t2.random() < 0.35
                    rc = torch.randint(0, 4, (N_IMAGES,), device=device)
                    for st in range(0, N_IMAGES, 256):
                        c = perm[st:st + 256]
                        if len(c) < 2: continue
                        xf = (tr_fs_g[sid_i][c, rc[c]] if use_s else tr_fa_g[sid_i][c])
                        xs = (tr_ss_g[sid_i][c, rc[c]] if use_s else tr_sa_g[sid_i][c])
                        xf = xf * (1.0 + 0.18 * torch.randn(1, Dg, device=device)) + 0.12 * torch.randn(1, Dg, device=device) + 0.30 * torch.randn_like(xf)
                        xs = xs * (1.0 + 0.18 * torch.randn(1, U, 1, device=device)) + 0.12 * torch.randn(1, U, 1, device=device) + 0.25 * torch.randn_like(xs)
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_g):
                            ut, qp, lp = tnet.encode_brain(xf, xs)
                            vt = tnet.encode_img(img_desc_tr[c])
                        lg = tnet.log_t.exp().clamp(max=50.0) * (ut.float() @ vt.float().T)
                        lb = torch.arange(len(c), device=device)
                        loss_t2 = 0.5 * (F.cross_entropy(lg, lb) + F.cross_entropy(lg.T, lb)) + 0.25 * F.mse_loss(qp.float(), quad_tr[c]) + 0.20 * F.mse_loss(lp.float(), lay_tr[c])
                        opt_t2.zero_grad(set_to_none=True); loss_t2.backward(); opt_t2.step()
                sch_t2.step()
            tnet.eval()
            with torch.no_grad():
                u5t, _, _ = tnet.encode_brain(xf_5_g, xs_5_g)
                t2_tf_sims.append(cks.zrow((u5t @ tnet.encode_img(img_desc_tr).T).cpu().numpy()))
        s_t2_tf4 = sum(t2_tf_sims) / len(t2_tf_sims)
        p_seed = 0.30 * cks.zrow(s_clip4) + 0.22 * cks.zrow(sum(t2_hybs) / len(t2_hybs)) + 0.25 * cks.zrow(s_t2_gru4) + 0.23 * cks.zrow(s_t2_tf4)

        # 22-View Joint EM on session5: 14-view multi-geom + 8-view Full-Pop Early(0-40ms)->Late(40-250ms) Residual Reg + R2E + RelWt!
        r_tr = [np.sqrt(train_raw[m][s, :, :, :, 8:].sum(-1) + 0.375) for s in range(4)]
        r_te = np.sqrt(raw5[:, :, 8:].sum(-1) + 0.375)
        w_cov2, sims_cov = session_cov_weights(r_tr, r_te, power=2.0)
        rel_u, _, _ = t2r.unsupervised_unit_reliability(r_tr, r_te)
        w_f_rel = np.repeat(np.clip(rel_u, 0.05, 1.0), 4)
        print(f"  [Task 2 {m}] s5 cov sims={np.round(sims_cov,3)} -> w={np.round(w_cov2,3)} | min_rel={rel_u.min():.3f}", flush=True)

        def build_t2_view(mode, tr, subpop=False, prior_kind="tri", w_sess=None, sc_v=0.5):
            feats = [build_ms_feat(train_raw[m][s], mode, tr) for s in range(4)]
            tr_l = [zscore_tr_te(feats[s]) for s in range(4)]
            te_l = zscore_unsup(build_ms_feat(raw5, mode, tr))
            if subpop:
                tr_l = [x - x.mean(-1, keepdims=True) for x in tr_l]
                te_l = te_l - te_l.mean(-1, keepdims=True)
            D = te_l.shape[1]
            with torch.no_grad():
                num, den, cov, nr = torch.zeros((N_IMAGES, D), device=device), 0.0, torch.zeros((D, D), device=device), 0
                for si, x in enumerate(tr_l):
                    ws = 1.0 if w_sess is None else float(w_sess[si])
                    xt = torch.as_tensor(x, device=device)
                    ms = xt.mean(1)
                    num += ws * x.shape[1] * ms
                    den += ws * x.shape[1]
                    r = (xt - ms[:, None, :]).reshape(-1, D)
                    cov += r.T @ r
                    nr += r.shape[0] - N_IMAGES
                mu_e, sig = num / den, cov / max(nr, 1)
            mr = loo_ridge_svd(U_v, S_v, mu_e, 100.0)
            if prior_kind == "tri":
                pr = torch.as_tensor(0.45 * rf_p[m] + 0.35 * old_p[m], device=device)
                if subpop: pr = pr - pr.mean(1, keepdim=True)
                mp = pr + 0.20 * mr
            elif prior_kind == "quad":
                pr = torch.as_tensor(0.32 * rf_p[m] + 0.28 * old_p[m] + 0.25 * gab_p[m], device=device)
                if subpop: pr = pr - pr.mean(1, keepdim=True)
                mp = pr + 0.15 * mr
            elif prior_kind == "rf":
                pr = torch.as_tensor(rf_p[m], device=device)
                if subpop: pr = pr - pr.mean(1, keepdim=True)
                mp = 0.80 * pr + 0.20 * mr
            elif prior_kind == "old":
                pr = torch.as_tensor(old_p[m], device=device)
                if subpop: pr = pr - pr.mean(1, keepdim=True)
                mp = 0.70 * pr + 0.30 * mr
            else:
                mp = mr
            _, mu, Sig = lda_with_prior(mu_e, sig, den, mp, te_l, eb_scale=0.8, shrink_cov=sc_v, device=device)
            return mu, Sig, te_l

        def build_t2_er_view(tr="sqrt", lam=1500.0, subpop=False, prior_kind="quad"):
            def _ex_e(x):
                sh = x.shape[:-2]
                fn = (lambda z: np.sqrt(np.maximum(z, 0.0) + 0.375)) if tr == "sqrt" else (lambda z: np.log1p(np.maximum(z, 0.0)))
                return np.concatenate([fn(x[..., :4].sum(-1, keepdims=True)), fn(x[..., 4:8].sum(-1, keepdims=True))], -1).reshape(*sh, -1).astype(np.float32)
            tr_l = [zscore_tr_te(build_ms_feat(train_raw[m][s], "ms_40_250_3bin", tr)) for s in range(4)]
            tr_e = [zscore_tr_te(_ex_e(train_raw[m][s])) for s in range(4)]
            te_l = zscore_unsup(build_ms_feat(raw5, "ms_40_250_3bin", tr))
            te_e = zscore_unsup(_ex_e(raw5))
            E = torch.as_tensor(np.concatenate([(e - e.mean(1, keepdims=True)).reshape(-1, e.shape[-1]) for e in tr_e], 0), device=device)
            L = torch.as_tensor(np.concatenate([(l - l.mean(1, keepdims=True)).reshape(-1, l.shape[-1]) for l in tr_l], 0), device=device)
            W_er = torch.linalg.solve(E.T @ E + lam * torch.eye(E.shape[1], device=device), E.T @ L)
            tr_o = [(torch.as_tensor(l, device=device) - torch.as_tensor(e, device=device) @ W_er).cpu().numpy() for e, l in zip(tr_e, tr_l)]
            te_o = (torch.as_tensor(te_l, device=device) - torch.as_tensor(te_e, device=device) @ W_er).cpu().numpy()
            if subpop:
                tr_o = [x - x.mean(-1, keepdims=True) for x in tr_o]
                te_o = te_o - te_o.mean(-1, keepdims=True)
            D = te_o.shape[1]
            with torch.no_grad():
                mu_e = sum(torch.as_tensor(x.sum(1), device=device) for x in tr_o) / 16.0
                cov = sum(((torch.as_tensor(x, device=device) - torch.as_tensor(x.mean(1), device=device)[:, None, :]).reshape(-1, D)).T @ ((torch.as_tensor(x, device=device) - torch.as_tensor(x.mean(1), device=device)[:, None, :]).reshape(-1, D)) for x in tr_o) / (4 * 3 * N_IMAGES)
            mr = loo_ridge_svd(U_v, S_v, mu_e, 100.0)
            pr = torch.as_tensor((0.45 * rf_p[m] + 0.35 * old_p[m]) if prior_kind == "tri" else (0.32 * rf_p[m] + 0.28 * old_p[m] + 0.25 * gab_p[m]), device=device)
            if subpop: pr = pr - pr.mean(1, keepdim=True)
            mp = pr + (0.20 if prior_kind == "tri" else 0.15) * mr
            _, mu, Sig = lda_with_prior(mu_e, cov, 16.0, mp, te_o, eb_scale=0.8, shrink_cov=0.5, device=device)
            return mu, Sig, te_o

        views = [
            (*build_t2_view("ms_40_250_3bin", "sqrt",  False, "tri", None,   0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_t2_view("ms_40_250_3bin", "sqrt",  False, "tri", w_cov2, 0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_t2_view("ms_40_250_3bin", "sqrt",  False, "tri", None,   0.5), "ridge",       0.35, 0.65, 0.25, 1000.0),
            (*build_t2_view("ms_40_250_3bin", "sqrt",  False, "tri", w_cov2, 0.5), "ridge",       0.35, 0.65, 0.25, 1000.0),
            (*build_t2_view("ms_40_250_3bin", "sqrt",  False, "rf",  w_cov2, 0.4), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_t2_view("ms_40_250_3bin", "sqrt",  False, "rf",  None,   0.4), "ridge",       0.35, 0.65, 0.25, 1000.0),
            (*build_t2_view("ms_40_250_3bin", "sqrt",  False, "old", w_cov2, 0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_t2_view("ms_40_250_3bin", "log1p", False, "tri", None,   0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_t2_view("ms_40_250_3bin", "log1p", False, "tri", w_cov2, 0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_t2_view("ms_40_250_3bin", "sqrt",  True,  "tri", None,   0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_t2_view("ms_40_250_3bin", "sqrt",  True,  "tri", w_cov2, 0.5), "diag_affine", 0.35, 0.65, 0.25, 1000.0),
            (*build_t2_view("ms_40_250_3bin", "sqrt",  False, "tri", w_cov2, 0.7), "diag_affine", 0.35, 0.70, 0.28, 800.0),
            (*build_t2_view("ms_40_250_early_cov", "sqrt", False, "ridge", w_cov2, 0.5), "diag_affine", 0.40, 0.65, 0.25, 1000.0),
            (*build_t2_view("ms_50_250_4bin", "sqrt", True, "ridge", w_cov2, 0.5),       "diag_affine", 0.40, 0.65, 0.25, 1000.0),
        ]
        s_14v = sum(cks.zrow(joint_em_align(mu, Sig, te, p_seed, wp, 8, 1.8, 0.45, at, lam, bl, um, device)) for mu, Sig, te, at, wp, bl, um, lam in views) / len(views)
        mu_er_t, Sig_er_t, te_er_t = build_t2_er_view("sqrt",  1500.0, False, "tri")
        mu_er_q, Sig_er_q, te_er_q = build_t2_er_view("sqrt",  1500.0, False, "quad")
        mu_el_q, Sig_el_q, te_el_q = build_t2_er_view("log1p", 1500.0, False, "quad")
        mu_es_q, Sig_es_q, te_es_q = build_t2_er_view("sqrt",  1500.0, True,  "quad")
        mu_bq,   Sig_bq,   te_bq   = build_t2_view("ms_40_250_3bin", "sqrt", False, "quad", None, 0.5)
        er8_list = [
            t2r.unit_weighted_em(mu_er_t, Sig_er_t, te_er_t, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_er_q, Sig_er_q, te_er_q, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_er_q, Sig_er_q, te_er_q, p_seed, w_f_rel, 0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_er_q, Sig_er_q, te_er_q, p_seed, None,    0.35, 8, 1.8, 0.45, "ridge_to_eye", 1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_er_q, Sig_er_q, te_er_q, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, True),
            t2r.unit_weighted_em(mu_el_q, Sig_el_q, te_el_q, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_es_q, Sig_es_q, te_es_q, p_seed, None,    0.35, 8, 1.8, 0.45, "diag_affine",  1000.0, 0.65, 0.25, False),
            t2r.unit_weighted_em(mu_bq,   Sig_bq,   te_bq,   p_seed, None,    0.35, 8, 1.8, 0.45, "ridge_to_eye", 1000.0, 0.65, 0.25, False),
        ]
        s_er8 = sum(cks.zrow(x) for x in er8_list) / len(er8_list)
        sim_t2 = 0.50 * cks.zrow(s_14v) + 0.50 * cks.zrow(s_er8)
        # Verified FULL-2,748 v5.4 winner: 22-VIEW (16-model 4-family seed!) + M_v3(b=7.5, d=1.5) -> 40.74 OCF (+10.76 vs 29.98!)
        p_t2_75 = torch.as_tensor(cks.sinkhorn_log(cks.zrow(sim_t2), beta=7.5, n_iter=80, device=device), device=device)
        sel_t2 = (p_t2_75 @ M_v3_15.T).argmax(1).cpu().numpy()
        pred_t2_np = bu[sel_t2]
        for sid_str, arr in zip(sids2, pred_t2_np):
            preds_t2[sid_str] = arr
        np.savez_compressed(out_dir / f"sim_t2_s5_{m}.npz", sids=np.array(sids2), sim=sim_t2, sel=sel_t2)
        print(f"  [Task 2 {m}/s5] DONE v5.4 22-VIEW(4-fam seed) M_v3(7.5,1.5) unique={len(np.unique(sel_t2))}/2748 ({time.time()-t0:.1f}s)", flush=True)

        # --- TASK 3: 8-Model Deep Swarm (4x CLIP4 [70% 1-rep] + 4x HybEns) + RF-All + 5-View Same-Session RF-EB-LDA + Sinkhorn(3.5) ---
        t3_clip_models = []
        for arch, seed in [("dilated", 42), ("tconv", 101), ("dilated", 202), ("tconv", 303)]:
            t3_clip_models.append(cks.train_clip_model(
                U, tr_fa_c, tr_sa_c, tr_fs_c, tr_ss_c,
                img_desc_tr, quad_tr, p4_tr, lay_tr,
                arch=arch, seed=seed, epochs=args.epochs, device=device,
                use_session_adapter=True, cross_day_aug=False,
            ))
        t3_models = []
        for kw in [
            dict(arch="resmlp_conv", ce_w=1.0, clip_w=0.5, day_pair_w=0.2, ocf_smooth=0.0,  delta_wd=0.05, single_prob=0.75, epochs=args.epochs, seed=111),
            dict(arch="resmlp_tf",   ce_w=1.0, clip_w=0.5, day_pair_w=0.2, ocf_smooth=0.0,  delta_wd=0.05, single_prob=0.75, epochs=args.epochs, seed=222),
            dict(arch="resmlp_conv", ce_w=0.0, clip_w=1.0, day_pair_w=0.3, ocf_smooth=0.0,  delta_wd=0.10, single_prob=0.75, epochs=args.epochs, seed=333),
            dict(arch="resmlp_conv", ce_w=1.0, clip_w=0.4, day_pair_w=0.2, ocf_smooth=0.30, delta_wd=0.05, single_prob=0.75, epochs=args.epochs, seed=444),
        ]:
            _, _, mdl = ds.train_clip_v2(tr_fa, tr_sa, tr_fs, tr_ss, img_rich, quad_tr, lay_tr, U, use_sa=True, cd_aug=False, ocf_Q=ocf_Q, val_tuple=(tr_fs[0][:, 0], tr_ss[0][:, 0], torch.zeros(N_IMAGES, dtype=torch.long, device=device)), **kw)
            t3_models.append((mdl, kw["ce_w"] > 0))

        # Precompute All-Sessions RF+Old+Ridge EB-LDA (s1..s4) stats once!
        f3_all = [build_ms_feat(train_raw[m][s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        tr3_z = [zscore_tr_te(f3_all[s]) for s in range(4)]
        with torch.no_grad():
            D3 = tr3_z[0].shape[-1]
            mu_e_all = sum(torch.as_tensor(x.sum(1), device=device) for x in tr3_z) / 16.0
            cov_all = sum(((torch.as_tensor(x, device=device) - torch.as_tensor(x.mean(1), device=device)[:, None, :]).reshape(-1, D3)).T @ ((torch.as_tensor(x, device=device) - torch.as_tensor(x.mean(1), device=device)[:, None, :]).reshape(-1, D3)) for x in tr3_z) / (4 * (3 * N_IMAGES))
            mp_all = 0.30 * loo_ridge_svd(U_v, S_v, mu_e_all, 100.0) + 0.70 * cnn_p[m]

        # Train 2x SpikeBiGRU (unsmoothed 42-bin 40-250ms spikes!) for Task 3
        t3_s5 = [np.sqrt(train_raw[m][s, :, :, :, 8:] + 0.375).astype(np.float32) for s in range(4)]
        t3_gru_fa = [torch.as_tensor(zscore_tr_te(fls[s].mean(1)), device=device) for s in range(4)]
        t3_gru_fs = [torch.as_tensor(zscore_tr_te(fls[s]), device=device) for s in range(4)]
        t3_gru_sa = [torch.as_tensor(zscore_tr_te(t3_s5[s].mean(1), is_seq=True), device=device) for s in range(4)]
        t3_gru_ss = [torch.as_tensor(zscore_tr_te(t3_s5[s]), device=device) for s in range(4)]
        t3_gru_models = []
        for gseed in (77, 177):
            torch.manual_seed(gseed); np.random.seed(gseed)
            gm = t3g.SpikeBiGRU(U, t3_gru_fa[0].shape[-1], img_desc_tr.shape[1], n_sessions=4, emb_dim=256).to(device)
            opt_g = torch.optim.AdamW(gm.parameters(), lr=1.5e-3, weight_decay=0.10)
            sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=55)
            rng_g = np.random.default_rng(gseed)
            use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
            for ep in range(55):
                gm.train()
                for sid_i in rng_g.permutation(4):
                    sid_i = int(sid_i)
                    perm = torch.randperm(N_IMAGES, device=device)
                    use_s = rng_g.random() < 0.78
                    rc = torch.randint(0, 4, (N_IMAGES,), device=device)
                    for st in range(0, N_IMAGES, 256):
                        c = perm[st:st + 256]
                        if len(c) < 2: continue
                        xf = (t3_gru_fs[sid_i][c, rc[c]] if use_s else t3_gru_fa[sid_i][c]) + 0.30 * torch.randn(len(c), t3_gru_fa[0].shape[-1], device=device)
                        xs = (t3_gru_ss[sid_i][c, rc[c]] if use_s else t3_gru_sa[sid_i][c]) + 0.25 * torch.randn(len(c), U, 42, device=device)
                        sid_t_g = torch.full((len(c),), sid_i, dtype=torch.long, device=device)
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            ug = gm.encode_brain(xf, xs, sid_t_g)
                            vg = gm.encode_img(img_desc_tr[c])
                        lg = gm.log_t.exp().clamp(max=50.0) * (ug.float() @ vg.float().T)
                        lb = torch.arange(len(c), device=device)
                        loss_g = 0.5 * (F.cross_entropy(lg, lb) + F.cross_entropy(lg.T, lb))
                        opt_g.zero_grad(set_to_none=True); loss_g.backward(); opt_g.step()
                sch_g.step()
            gm.eval()
            t3_gru_models.append(gm)

        lam_al = 1000.0 if m == "mice1" else 2000.0
        for si, sess in enumerate(SESSIONS):
            sids3, raw3 = load_test_5ms(data_dir / "test/task3" / m / f"{sess}.npz", U, sr_hz, win_ms)
            fl3_c, sq3_c = cks.build_psth_from_avg(raw3)
            _, te_fl3_c = zscore_tr_te(cks.build_psth(train_raw[m][si])[0], fl3_c)
            _, te_sq3_c = zscore_tr_te(cks.build_psth(train_raw[m][si])[1], sq3_c)
            fl3, sq3 = build_psth_v2(raw3)
            _, te_fl3 = zscore_tr_te(fls[si], fl3)
            _, te_sq3 = zscore_tr_te(sqs[si], sq3)
            _, te_s5 = zscore_tr_te(t3_s5[si], np.sqrt(raw3[:, :, 8:] + 0.375).astype(np.float32))
            sid_t = torch.full((len(sids3),), si, dtype=torch.long, device=device)
            with torch.no_grad():
                sim_c4 = sum(cks.zrow((cm.encode_brain(torch.as_tensor(te_fl3_c, device=device), torch.as_tensor(te_sq3_c, device=device), sid_t) @ cm.encode_img(img_desc_tr).T).cpu().numpy()) for cm in t3_clip_models) / len(t3_clip_models)
                sim_gru = sum(cks.zrow((gm.encode_brain(torch.as_tensor(te_fl3, device=device), torch.as_tensor(te_s5, device=device), sid_t) @ gm.encode_img(img_desc_tr).T).cpu().numpy()) for gm in t3_gru_models) / len(t3_gru_models)
                sim_d = np.zeros((len(sids3), N_IMAGES), np.float32)
                for mdl, use_w in t3_models:
                    u, _ = mdl.encode_brain(torch.as_tensor(te_fl3, device=device), torch.as_tensor(te_sq3, device=device), sid_t)
                    v_all, w_all = mdl.get_prototypes(img_rich)
                    sim_d += cks.zrow((u @ (w_all if use_w else v_all).T).cpu().numpy())
                sim_d /= len(t3_models)
            # Family 4: 4-Prior All-Session + Supervised Manifold-Aligned(s_j -> s_i, ridge_to_eye) + 5-View Same-Session EB-LDA!
            te_3z = zscore_unsup(build_ms_feat(raw3, "ms_40_250_3bin", "sqrt"))
            s_all_naive, _, _ = lda_with_prior(mu_e_all, cov_all, 16.0, mp_all, te_3z, eb_scale=1.0, shrink_cov=0.5, device=device)
            z_al_list = [tr3_z[si]] + [t3a.align_oof_ridge_to_eye(tr3_z[j], tr3_z[si], lam=lam_al) for j in range(4) if j != si]
            with torch.no_grad():
                mu_al = sum(torch.as_tensor(x.sum(1), device=device) for x in z_al_list) / 16.0
                cov_al = sum(((torch.as_tensor(x, device=device) - torch.as_tensor(x.mean(1), device=device)[:, None, :]).reshape(-1, D3)).T @ ((torch.as_tensor(x, device=device) - torch.as_tensor(x.mean(1), device=device)[:, None, :]).reshape(-1, D3)) for x in z_al_list) / (4 * 3 * N_IMAGES)
                mp_al = 0.15 * loo_ridge_svd(U_v, S_v, mu_al, 100.0) + 0.85 * cnn_p[m]
            s_all_align, _, _ = lda_with_prior(mu_al, cov_al, 16.0, mp_al, te_3z, eb_scale=1.0, shrink_cov=0.5, device=device)
            mv_same = []
            early_tr = np.sqrt(train_raw[m][si, :, :, :, :8].sum(-1) + 0.375)
            early_te = np.sqrt(raw3[:, :, :8].sum(-1) + 0.375)
            etr, ete = zscore_tr_te(early_tr, early_te)
            ep_r = etr.mean(-1) - etr.mean(-1).mean(1, keepdims=True)
            for mode, tr_n, sp, use_rf in [
                ("ms_40_250_3bin", "sqrt", False, True), ("ms_40_250_3bin", "log1p", False, True),
                ("ms_40_250_3bin", "sqrt", True, True),  ("ms_50_250_4bin", "sqrt", False, False),
                ("late_40_250_1bin", "sqrt", False, False),
            ]:
                ztr, zte = zscore_tr_te(build_ms_feat(train_raw[m][si], mode, tr_n), build_ms_feat(raw3, mode, tr_n))
                rx = (ztr - ztr.mean(1, keepdims=True)).reshape(-1, ztr.shape[-1])
                beta = (ep_r.ravel()[:, None] * rx).sum(0, keepdims=True) / max((ep_r.ravel() ** 2).sum(), 1e-6)
                ztr = ztr - etr.mean(-1, keepdims=True) * beta[None, :, :]
                zte = zte - ete.mean(-1, keepdims=True) * beta
                if sp:
                    ztr = ztr - ztr.mean(-1, keepdims=True)
                    zte = zte - zte.mean(-1, keepdims=True)
                with torch.no_grad():
                    D_v = ztr.shape[-1]
                    xt = torch.as_tensor(ztr, device=device)
                    ms = xt.mean(1)
                    rv = (xt - ms[:, None, :]).reshape(-1, D_v)
                    sig_v = (rv.T @ rv) / (3 * N_IMAGES)
                    mp_v = loo_ridge_svd(U_v, S_v, ms, 100.0)
                    if use_rf:
                        cp = (cnn_p[m] - cnn_p[m].mean(1, keepdim=True)) if sp else cnn_p[m]
                        mp_v = 0.45 * mp_v + 0.55 * cp
                ss, _, _ = lda_with_prior(ms, sig_v, 4.0, mp_v, zte, eb_scale=1.0, shrink_cov=0.5, device=device)
                mv_same.append(cks.zrow(ss))
            sim_lda = 0.30 * cks.zrow(s_all_naive) + 0.35 * cks.zrow(s_all_align) + 0.35 * (sum(mv_same) / len(mv_same))

            # Family 6+7: Manifold-Aligned Clean 40-250ms ResOnly6 Swarm (OCF-KL + multi-bin!)
            raw_s_list = [train_raw[m][si]] + [train_raw[m][j] for j in range(4) if j != si]
            res_sims = []
            for kind, tr_n, use_er, w_ocf, rseed in [
                ("5bin", "sqrt", True, 0.35, 10), ("5bin", "log1p", True, 0.0, 20),
                ("7bin", "sqrt", True, 0.35, 30), ("7bin", "sqrt", False, 0.25, 40),
                ("3bin_raw", "sqrt", True, 0.35, 50), ("3bin_raw", "log1p", False, 0.0, 60),
            ]:
                f0 = zscore_tr_te(t3f.build_multibin_feat(train_raw[m][si], kind, tr_n))
                fv = zscore_unsup(t3f.build_multibin_feat(raw3, kind, tr_n))
                f_oth = [zscore_tr_te(t3f.build_multibin_feat(train_raw[m][j], kind, tr_n)) for j in range(4) if j != si]
                f_list = [f0] + [t3a.align_oof_ridge_to_eye(x, f0, lam=lam_al) for x in f_oth]
                if use_er:
                    f_list, fv = t3f.early_regress_feat(f_list, fv, raw_s_list, raw3, tr=tr_n, lam=1500.0)
                res_sims.append(t3f.train_fast_resonly(f_list, fv, img_desc_tr, quad_tr, lay_tr, M_cal_t, w_ocf=w_ocf, epochs=60, seed=rseed, hid=512))
            sim_res6 = sum(cks.zrow(x) for x in res_sims) / len(res_sims)

            # Family 8: Pure-CE Manifold-Aligned AlBiGRU4-CE (40-250ms 21x10ms, ZERO 0-40ms carryover!)
            s_al_all = [t3a.build_clean_40_250_seq(train_raw[m][s]) for s in range(4)]
            def _zseq(x):
                fl_q = x.transpose(0, 1, 3, 2).reshape(-1, U)
                mq, sq = fl_q.mean(0), np.maximum(fl_q.std(0), 1e-4)
                return np.clip((x - mq[None, None, :, None]) / sq[None, None, :, None], -6, 6).astype(np.float32)
            z_sl_al = [_zseq(s_al_all[s]) for s in range(4)]
            s_al_te = t3a.build_clean_40_250_seq(raw3)
            z_sv_al = np.clip((s_al_te - s_al_te.mean(0, keepdims=True)) / np.maximum(s_al_te.std(0, keepdims=True), 1e-4), -6, 6).astype(np.float32)
            z_sl_ord = [z_sl_al[si]] + [z_sl_al[j] for j in range(4) if j != si]
            f_sets_al = {}
            for fk in ("3bin_raw", "5bin"):
                f0_a = zscore_tr_te(t3f.build_multibin_feat(train_raw[m][si], fk, "sqrt"))
                fv_a = zscore_unsup(t3f.build_multibin_feat(raw3, fk, "sqrt"))
                fo_a = [zscore_tr_te(t3f.build_multibin_feat(train_raw[m][j], fk, "sqrt")) for j in range(4) if j != si]
                f_sets_al[fk] = ([f0_a] + [t3a.align_oof_ridge_to_eye(x, f0_a, lam=lam_al) for x in fo_a], fv_a)
            ag_sims = [
                t3m.train_model("gru", U, f_sets_al[fk][0], f_sets_al[fk][1], z_sl_ord, z_sv_al, img_desc_tr, quad_tr, lay_tr, M_v3_t, w_ocf=0.0, epochs=65, seed=sd)
                for fk, sd in [("3bin_raw", 901), ("3bin_raw", 902), ("5bin", 903), ("5bin", 904)]
            ]
            sim_albigru4 = sum(cks.zrow(x) for x in ag_sims) / len(ag_sims)

            # Verified FULL-2,748 v5.3 = 0.80 * 7-fam + 0.20 * AlBiGRU4-CE + pure d=1.0 M_v3(b=3.0, K=2748) -> 22.68 OCF (+2.24 vs 20.44!)
            sim_7f = 0.25 * cks.zrow(sim_c4) + 0.19 * cks.zrow(sim_d) + 0.12 * cks.zrow(sim_gru) + 0.22 * cks.zrow(sim_lda) + 0.22 * cks.zrow(sim_res6)
            sim_t3 = 0.80 * cks.zrow(sim_7f) + 0.20 * cks.zrow(sim_albigru4)
            p_sh30 = torch.as_tensor(cks.sinkhorn_log(cks.zrow(sim_t3), beta=3.0, n_iter=80, device=device), device=device)
            sel_t3 = (p_sh30 @ M_v3_t.T).argmax(1).cpu().numpy()
            pred_t3_np = bu[sel_t3]
            for sid_str, arr in zip(sids3, pred_t3_np):
                preds_t3[sid_str] = arr
            np.savez_compressed(out_dir / f"sim_t3_{m}_{sess}.npz", sids=np.array(sids3), sim=sim_t3, sel=sel_t3)
            print(f"  [Task 3 {m}/{sess}] DONE v5.3 M_v3(3.0,1.0) unique={len(np.unique(sel_t3))}/2748 ({time.time()-t0:.1f}s)", flush=True)

    np.savez_compressed(out_dir / "preds_task2_task3_v5.npz",
                        t2_keys=np.array(list(preds_t2.keys())), t2_vals=np.stack(list(preds_t2.values())),
                        t3_keys=np.array(list(preds_t3.keys())), t3_vals=np.stack(list(preds_t3.values())))
    if args.merge_task1_zip:
        write_merged_kaggle_zip(preds_t2, preds_t3, Path(args.merge_task1_zip), out_dir / "kaggle_submission_v5_t2_t3.zip")
    print(f"=== COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, default="./v5_out")
    ap.add_argument("--merge-task1-zip", type=str, default="")
    ap.add_argument("--epochs", type=int, default=65)
    ap.add_argument("--cnn-epochs", type=int, default=60)
    run_v5(ap.parse_args())
