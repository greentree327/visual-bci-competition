"""Build M_v3: Rigid-Alignment-Aware (Centroid + Scale + Max-Shift-Correlation + Global Orientation)
2,748 x 2,748 Calibrated Official-OCF Matrix!
Why: Official OCF applies rigid + non-rigid alignment BEFORE contour overlap, so M_v1 (R^2=0.544)
and M_v2 (R^2=0.571) were both missing translation/scale invariance — yet JUST +0.026 R^2 jumped
FULL 2,748 Task 3 OCF by +0.39 (22.09 -> 22.48, m1=24.51, m2=20.45)!
Also saves M_v3 to exp_cache/ocf_mat_v3.npy and checks EXACT FULL 2,748 OCF on Task 3 [7-FAM]!
"""
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import sec24_contour as sc
import v5_core as vc

CACHE = Path("exp_cache")


def centroid_align_images(bf: np.ndarray, size: int = 32) -> torch.Tensor:
    """Center each character by its center-of-mass AND normalize bounding box to canonical square!
    Mimics OCF's rigid translation + isotropic scale alignment across ALL 2,748 chars in <1s!
    """
    out = np.zeros((len(bf), size, size), dtype=np.float32)
    coords = np.arange(64, dtype=np.float32)
    for i in range(len(bf)):
        im = bf[i]
        ys, xs = np.nonzero(im > 0.5)
        if len(xs) == 0:
            continue
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = im[y0:y1, x0:x1]
        # Pad crop to square preserving aspect ratio
        h, w = crop.shape
        side = max(h, w)
        sq = np.zeros((side, side), dtype=np.float32)
        sy, sx = (side - h) // 2, (side - w) // 2
        sq[sy:sy+h, sx:sx+w] = crop
        t = torch.from_numpy(sq)[None, None]
        out[i] = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()
    return torch.as_tensor(out, device=DEVICE)


def ruzicka_mat(Z: torch.Tensor) -> torch.Tensor:
    s = Z.sum(1, keepdim=True)
    l1 = torch.cdist(Z, Z, p=1.0)
    return (0.5 * (s + s.T - l1)) / (0.5 * (s + s.T + l1)).clamp_min(1e-8)


def iou_pos_mat(Z: torch.Tensor) -> torch.Tensor:
    n2 = Z.square().sum(1, keepdim=True)
    dot = (Z @ Z.T).clamp_min(0.0)
    return dot / (n2 + n2.T - dot).clamp_min(1e-8)


def cos_mat(Z: torch.Tensor) -> torch.Tensor:
    Zn = F.normalize(Z, dim=1)
    return Zn @ Zn.T


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    x = torch.as_tensor(bf[:, None], dtype=torch.float32, device=DEVICE)

    print("1. Computing centroid+scale canonicalized 2,748 chars (mimics OCF rigid align!)...", flush=True)
    xa = centroid_align_images(bf, size=32)  # (N, 32, 32)
    xa16 = F.avg_pool2d(xa[:, None], 2, 2).reshape(N_IMAGES, -1)
    # Canonicalized multi-scale contour fields!
    xa64 = F.interpolate(xa[:, None], size=(64, 64), mode="bilinear", align_corners=False)
    with torch.no_grad():
        fa_c4 = sc.contour_features(xa64, grid=4)
        fa_c8 = sc.contour_features(xa64, grid=8)
        fa_d1 = vc.directional_fields(xa64[:, 0], 1.5)
        fa_d2 = vc.directional_fields(xa64[:, 0], 3.0)
        fa_s1 = F.avg_pool2d(fa_d1, 4, 4).reshape(N_IMAGES, -1)
        fa_s2 = F.avg_pool2d(fa_d2, 4, 4).reshape(N_IMAGES, -1)
        fa_e1 = F.avg_pool2d(fa_d1.abs(), 4, 4).reshape(N_IMAGES, -1)
        fa_e2 = F.avg_pool2d(fa_d2.abs(), 4, 4).reshape(N_IMAGES, -1)

        # Raw (unaligned) contour_features g=4, 8, 12 + global orientation histogram
        r_c4 = sc.contour_features(x, grid=4)
        r_c8 = sc.contour_features(x, grid=8)
        r_c12 = sc.contour_features(x, grid=12)
        d1 = vc.directional_fields(x[:, 0], 1.0)
        d2 = vc.directional_fields(x[:, 0], 2.0)
        d4 = vc.directional_fields(x[:, 0], 4.0)
        # Shift-invariant global orientation + scale histogram (12-D!)
        oh = torch.cat([
            d1.abs().mean((2, 3)), d2.abs().mean((2, 3)), d4.abs().mean((2, 3)),
            d1.square().mean((2, 3)).sqrt(), d2.square().mean((2, 3)).sqrt(), d4.square().mean((2, 3)).sqrt(),
        ], dim=1)
        # Stroke density / mass ratio!
        mass = x.mean((1, 2, 3))  # (N,)
        mass_ratio = torch.minimum(mass[:, None], mass[None, :]) / torch.maximum(mass[:, None], mass[None, :]).clamp_min(1e-6)
        # Aspect ratio similarity
        ars = []
        for i in range(N_IMAGES):
            ys, xs = np.nonzero(bf[i] > 0.5)
            h, w = (ys.max() - ys.min() + 1), (xs.max() - xs.min() + 1)
            ars.append([h / 64.0, w / 64.0, np.log((h + 1.0) / (w + 1.0))])
        ar_t = torch.as_tensor(ars, dtype=torch.float32, device=DEVICE)
        ar_diff = torch.cdist(ar_t, ar_t, p=2.0)

        # Multi-shift max pixel IoU (shifts +/- 4 px at 32x32 resolution!)
        x32 = F.avg_pool2d(x, 2, 2)[:, 0]  # (N, 32, 32)
        x32_pad = F.pad(x32, (3, 3, 3, 3))
        n2_x = x32.square().sum((1, 2))
        x_flat = x32.reshape(N_IMAGES, -1)
        max_px_iou = torch.zeros((N_IMAGES, N_IMAGES), device=DEVICE)
        for dy in (-2, 0, 2):
            for dx in (-2, 0, 2):
                xs_sh = x32_pad[:, 3+dy:3+dy+32, 3+dx:3+dx+32].reshape(N_IMAGES, -1)
                dot = (x_flat @ xs_sh.T).clamp_min(0.0)
                iou = dot / (n2_x[:, None] + n2_x[None, :] - dot).clamp_min(1e-8)
                max_px_iou = torch.maximum(max_px_iou, iou)
        max_px_iou = torch.maximum(max_px_iou, max_px_iou.T)

        # Multi-shift max contour IoU (at 16x16 resolution, shifts +/- 1 cell = +/- 4px!)
        d2_16 = F.avg_pool2d(d2.abs(), 4, 4)  # (N, 4, 16, 16)
        d2_pad = F.pad(d2_16, (1, 1, 1, 1))
        n2_d = d2_16.square().sum((1, 2, 3))
        d2_f = d2_16.reshape(N_IMAGES, -1)
        max_d2_iou = torch.zeros((N_IMAGES, N_IMAGES), device=DEVICE)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ds_sh = d2_pad[:, :, 1+dy:1+dy+16, 1+dx:1+dx+16].reshape(N_IMAGES, -1)
                dot = (d2_f @ ds_sh.T).clamp_min(0.0)
                iou = dot / (n2_d[:, None] + n2_d[None, :] - dot).clamp_min(1e-8)
                max_d2_iou = torch.maximum(max_d2_iou, iou)
        max_d2_iou = torch.maximum(max_d2_iou, max_d2_iou.T)

    # Load previous M_v1 & M_v2
    M_v1 = torch.as_tensor(np.load(CACHE / "ocf_mat_calibrated.npy"), device=DEVICE)
    M_v2 = torch.as_tensor(np.load(CACHE / "ocf_mat_exact_ns.npy"), device=DEVICE)

    mats = {
        "M_v1": M_v1, "M_v2": M_v2,
        "al_px_r": ruzicka_mat(xa16), "al_px_i": iou_pos_mat(xa16),
        "al_c4": r_c4 @ r_c4.T * 0 + (fa_c4 @ fa_c4.T),
        "al_c8": fa_c8 @ fa_c8.T,
        "al_s1": iou_pos_mat(fa_s1), "al_s2": iou_pos_mat(fa_s2),
        "al_e1": ruzicka_mat(fa_e1), "al_e2": ruzicka_mat(fa_e2),
        "r_c4": r_c4 @ r_c4.T, "r_c8": r_c8 @ r_c8.T, "r_c12": r_c12 @ r_c12.T,
        "oh_cos": cos_mat(oh), "mass_r": mass_ratio, "ar_diff": ar_diff,
        "max_px": max_px_iou, "max_d2": max_d2_iou,
    }
    print(f"2. Built {len(mats)} alignment-aware 2748x2748 matrices in {time.time()-t0:.1f}s!", flush=True)

    # Score 4,000 exact official CUDA OCF pairs (3,000 train / 1,000 held-out val)!
    sys.path.insert(0, str(Path(__file__).resolve().parent / "baseline"))
    from src.ocf.score import score as off_sc
    rng = np.random.default_rng(777)
    ia = rng.integers(0, N_IMAGES, 4000)
    ib = rng.integers(0, N_IMAGES, 4000)
    # Include 400 harder near-neighbor pairs (top-20 by M_v2!) so calibration is ULTRA sharp on real candidate pairs!
    mv2_np = M_v2.cpu().numpy()
    np.fill_diagonal(mv2_np, -1.0)
    nn_a = rng.integers(0, N_IMAGES, 800)
    nn_b = np.array([rng.choice(np.argpartition(-mv2_np[a], 25)[:25]) for a in nn_a])
    ia = np.concatenate([ia, nn_a])
    ib = np.concatenate([ib, nn_b])
    perm = rng.permutation(len(ia))
    ia, ib = ia[perm], ib[perm]
    y = off_sc(bf[ia], bf[ib], device=str(DEVICE), batch_size=64) / 100.0
    print(f"3. Scored {len(y)} exact official CUDA OCF pairs (incl 800 hard NN pairs) in {time.time()-t0:.1f}s!", flush=True)

    # Print individual correlations!
    print("  Individual corr vs TRUE official OCF (4,800 pairs):", flush=True)
    keys = list(mats.keys())
    for k in keys:
        v = mats[k][ia, ib].cpu().numpy()
        c = float(np.corrcoef(v, y)[0, 1])
        print(f"    {k:10s}: corr={c:+.4f}  R2={c**2:.4f}", flush=True)

    # Fit polynomial Ridge (linear + squared + key interactions!) on 3,600 train / 1,200 held-out val!
    def build_X(pa, pb):
        cols = [mats[k][pa, pb].cpu().numpy() for k in keys]
        # Squared terms for top alignment-aware predictors
        sq = [
            mats["al_c8"][pa, pb].cpu().numpy() ** 2,
            mats["al_e2"][pa, pb].cpu().numpy() ** 2,
            mats["al_px_r"][pa, pb].cpu().numpy() ** 2,
            mats["max_px"][pa, pb].cpu().numpy() ** 2,
            mats["max_d2"][pa, pb].cpu().numpy() ** 2,
            mats["r_c12"][pa, pb].cpu().numpy() ** 2,
            mats["M_v2"][pa, pb].cpu().numpy() ** 2,
            (mats["al_c8"][pa, pb] * mats["max_px"][pa, pb]).cpu().numpy(),
            (mats["al_e2"][pa, pb] * mats["mass_r"][pa, pb]).cpu().numpy(),
            (mats["max_d2"][pa, pb] * mats["al_s2"][pa, pb]).cpu().numpy(),
        ]
        return np.stack([np.ones(len(pa))] + cols + sq, axis=1).astype(np.float64)

    X_all = build_X(ia, ib)
    X_tr, X_va = X_all[:3600], X_all[3600:]
    y_tr, y_va = y[:3600], y[3600:]
    w = np.linalg.solve(X_tr.T @ X_tr + 1e-2 * np.eye(X_tr.shape[1]), X_tr.T @ y_tr)
    p_va = X_va @ w
    r2_va = 1.0 - ((y_va - p_va) ** 2).sum() / ((y_va - y_va.mean()) ** 2).sum()
    c_va = float(np.corrcoef(y_va, p_va)[0, 1])
    # Compare apples-to-apples against M_v1 & M_v2 on the EXACT SAME 1,200 held-out pairs!
    c_v1 = float(np.corrcoef(y_va, mats["M_v1"][ia[3600:], ib[3600:]].cpu().numpy())[0, 1])
    c_v2 = float(np.corrcoef(y_va, mats["M_v2"][ia[3600:], ib[3600:]].cpu().numpy())[0, 1])
    print(f"\n  >>> HELD-OUT 1,200 PAIRS (incl hard NNs!):", flush=True)
    print(f"      M_v1: corr={c_v1:.4f} R2={c_v1**2:.4f} | M_v2: corr={c_v2:.4f} R2={c_v2**2:.4f} | M_v3: corr={c_va:.4f} R2={r2_va:.4f}!!", flush=True)

    # Assemble full (2748, 2748) M_v3 on GPU!
    M_v3 = torch.full((N_IMAGES, N_IMAGES), float(w[0]), device=DEVICE, dtype=torch.float32)
    for wi, k in enumerate(keys, 1):
        M_v3 += float(w[wi]) * mats[k]
    b0 = 1 + len(keys)
    M_v3 += float(w[b0 + 0]) * mats["al_c8"].square()
    M_v3 += float(w[b0 + 1]) * mats["al_e2"].square()
    M_v3 += float(w[b0 + 2]) * mats["al_px_r"].square()
    M_v3 += float(w[b0 + 3]) * mats["max_px"].square()
    M_v3 += float(w[b0 + 4]) * mats["max_d2"].square()
    M_v3 += float(w[b0 + 5]) * mats["r_c12"].square()
    M_v3 += float(w[b0 + 6]) * mats["M_v2"].square()
    M_v3 += float(w[b0 + 7]) * (mats["al_c8"] * mats["max_px"])
    M_v3 += float(w[b0 + 8]) * (mats["al_e2"] * mats["mass_r"])
    M_v3 += float(w[b0 + 9]) * (mats["max_d2"] * mats["al_s2"])
    M_v3 = M_v3.clamp(0.0, 0.99)
    M_v3.fill_diagonal_(1.0)
    np.save(CACHE / "ocf_mat_v3.npy", M_v3.cpu().numpy().astype(np.float32))
    print(f"  Saved exp_cache/ocf_mat_v3.npy!", flush=True)

    # 4. EXACT FULL 2,748 OFFICIAL CUDA OCF CHECK on Task 3 [7-FAM] vs M_v2 (22.48)!
    print("\n=== FULL 2,748 OFFICIAL CUDA OCF: TASK 3 s1r3 [7-FAM] M_v3 vs M_v2 (22.48) ===", flush=True)
    s_t3 = {m: np.load(CACHE / f"sim_t3_7fam_ens_{m}.npy") for m in ("mice1", "mice2")}
    P25 = {m: vc.sinkhorn_log(vc.zrow(s_t3[m]), beta=2.5, n_iter=80, device=DEVICE) for m in ("mice1", "mice2")}
    P20 = {m: vc.sinkhorn_log(vc.zrow(s_t3[m]), beta=2.0, n_iter=80, device=DEVICE) for m in ("mice1", "mice2")}
    idx_all = np.arange(N_IMAGES)
    for nm, P_d, db in [
        ("M_v3(b=2.5, d=1.0)", P25, 1.0),
        ("M_v3(b=2.5, d=1.3)", P25, 1.3),
        ("M_v3(b=2.0, d=1.6)", P20, 1.6),
    ]:
        ocfs, t1s, ws = [], [], []
        for m in ("mice1", "mice2"):
            Mb = M_v3.clone(); Mb.fill_diagonal_(db)
            sel = (torch.as_tensor(P_d[m], device=DEVICE) @ Mb.T).argmax(1).cpu().numpy()
            t1 = float((sel == idx_all).mean())
            ocf = score_images_ocf(bf[sel], idx_all)
            ocfs.append(ocf); t1s.append(t1); ws.append((ocf - 100*t1) / max(1 - t1, 1e-6))
        print(f"  {nm:20s} | m1={ocfs[0]:5.2f}({t1s[0]:.2%},w={ws[0]:4.1f}) m2={ocfs[1]:5.2f}({t1s[1]:.2%},w={ws[1]:4.1f}) | MEAN={np.mean(ocfs):5.2f} (vs 20.44: {np.mean(ocfs)-20.44:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
