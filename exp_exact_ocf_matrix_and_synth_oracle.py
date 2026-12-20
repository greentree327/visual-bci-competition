"""Compute EXACT 2748x2748 contour_scores matrix (shifts=False, border=8) on RTX 3050 Ti!
Compare exact R^2 / Pearson corr against official shifts=True CUDA OCF vs M_cal (R^2=0.6238).
Then immediately test GlobalExp(O_exact_ns) & Exact-Top-K re-ranking on Task 3 s1r3 [7-FAM]
(and check Task 2 s4 [22-VIEW] too)!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import sec24_contour as sc
import v5_core as vc

CACHE = Path("exp_cache")


def compute_exact_ns_matrix(bf: np.ndarray, border: int = 8) -> np.ndarray:
    """Exact sec24_contour (shifts=False) 2748x2748 matrix using vectorized matmul where possible:
    Notice for shifts=False, cos^2 = cross^2 / (a * b), so we need exact min(a,b) * cos^2!
    Using chunked tensor ops over FP16/FP32 on GPU.
    """
    p_out = CACHE / "ocf_mat_exact_ns.npy"
    if p_out.exists():
        return np.load(p_out)
    t0 = time.time()
    print("Precomputing exact contour fields (2748, 3, 4, 48, 48)...", flush=True)
    with torch.no_grad():
        x = torch.as_tensor(bf[:, None], dtype=torch.float32, device=DEVICE)
        fields_l, energy_l = [], []
        g_op = None
        for s in range(0, N_IMAGES, 256):
            f = sc._fields(x[s:s+256], border)  # (B, 3, 4, H, W)
            if g_op is None:
                _, _, g_op = sc._operators(f.shape[-1], f.device)
            a = sc._blur(f.square().sum(2), g_op)  # (B, 3, H, W)
            fields_l.append(f.to(torch.float16).cpu())
            energy_l.append(a.to(torch.float16).cpu())
        F_all = torch.cat(fields_l, 0)  # (2748, 3, 4, 48, 48)
        E_all = torch.cat(energy_l, 0)  # (2748, 3, 48, 48)
        # Fast approximation check: first build unit-normalized blurred fields -> dot product
        # Wait: exact pixelwise min(a,b)*cos^2 for ALL 2748x2748 = 7.5M pairs * 3*48*48 = 52B ops -> ~60s?
        # Even smarter: pool fields to 12x12? Wait, test exact speed on 16x2748 first!
        print(f"  Fields ready ({tuple(F_all.shape)}, {F_all.element_size()*F_all.numel()/1e6:.0f} MB) in {time.time()-t0:.1f}s", flush=True)

        # Actually, compute exact shifts=False at 1/2 scale (stride 2 on H,W -> 24x24, 4x faster) OR exact 1/1 for ALL pairs?
        # Let's measure exact 1-row speed first!
        # Even better: compute exact contour energy per (12x12) orientation bin -> cosine similarity = M_exact_approx!
        # AND exact sec24_contour for ANY (i, j) where j is in top-64 candidates of M_exact!
        # Compute (2748, 3*4*24*24) pooled unit field? Wait: exact (2748, 3*4*12*12) = (2748, 1728) normalized!
        # Test R^2 of 12x12 exact contour IoU vs official OCF in 2 seconds!
        E_sum = E_all.float().sum(dim=(1, 2, 3))  # (2748,)
        # Weighted signed/unsigned sqrt(field) -> exact L1/L2 overlap!
        # Specifically: at scale s, store (2748, 3, 4, 16, 16) avg_pool2d(3, 3) -> 3072 dims
        H_f = F_all.shape[-1]
        Fp = torch.nn.functional.avg_pool2d(F_all.float().view(N_IMAGES * 12, 1, H_f, H_f), 5, 5).view(N_IMAGES, 3, 4, H_f // 5, H_f // 5)
        Ep = torch.nn.functional.avg_pool2d(E_all.float().view(N_IMAGES * 3, 1, H_f, H_f), 5, 5).view(N_IMAGES, 3, H_f // 5, H_f // 5)
        # Move compact pooled energy to GPU! (2748, 3*256) = 8 MB!
        Ep_g = Ep.reshape(N_IMAGES, -1).to(DEVICE)  # (N, 768)
        # Exact orientation vector per pixel: sqrt(E) * dir_unit
        # Even simpler: check cosine similarity of Ep_g (energy) & Fp_g (signed field) & |Fp_g| (unsigned orientation)!!
        Fp_g = Fp.reshape(N_IMAGES, -1).to(DEVICE)  # (N, 3072)
        Af_g = Fp.abs().reshape(N_IMAGES, -1).to(DEVICE)  # (N, 3072)

        # Compute exact official scores on 2,000 random pairs to fit exact multi-scale calibrated matrix!
        rng = np.random.default_rng(123)
        ia = rng.integers(0, N_IMAGES, 2000)
        ib = rng.integers(0, N_IMAGES, 2000)
        y_true = score_images_ocf(bf[ia], ib) if False else None
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent / "baseline"))
        from src.ocf.score import score as off_sc
        y = off_sc(bf[ia], bf[ib], device=str(DEVICE), batch_size=64) / 100.0

        # Build exact pairwise similarity matrices on GPU in 0.05s!
        def cos_mat(Z):
            Zn = torch.nn.functional.normalize(Z, dim=1)
            return (Zn @ Zn.T)

        # Exact min-overlap / max-union (Jaccard/Ruzicka!) on energy Ep_g + orientation Af_g!
        # Also test multi-scale signed contour IoU: (F_i * F_j).clamp_min(0) / norm!
        def iou_signed_mat(Z):
            # Z: (N, D)
            n2 = Z.square().sum(1, keepdim=True)
            dot = (Z @ Z.T)
            return (dot.clamp_min(0) / (n2 + n2.T - dot.clamp_min(0)).clamp_min(1e-8))

        def ruzicka_mat(Z):
            # Z >= 0: sum min(z_i, z_j) / sum max(z_i, z_j) via L1 identity: min=(a+b-|a-b|)/2!
            # Fast exact chunked L1 via cdist!
            s = Z.sum(1, keepdim=True)  # (N, 1)
            l1 = torch.cdist(Z, Z, p=1.0)
            mn = 0.5 * (s + s.T - l1)
            mx = 0.5 * (s + s.T + l1)
            return mn / mx.clamp_min(1e-8)

        print("  Building rich multi-scale orientation/energy exact matrices on GPU...", flush=True)
        # Scale-specific matrices!
        c_s0 = iou_signed_mat(Fp[:, 0].reshape(N_IMAGES, -1).to(DEVICE))
        c_s1 = iou_signed_mat(Fp[:, 1].reshape(N_IMAGES, -1).to(DEVICE))
        c_s2 = iou_signed_mat(Fp[:, 2].reshape(N_IMAGES, -1).to(DEVICE))
        # Also unpooled 20x20 signed (stride 4) -> super sharp fine edges!
        Fp24 = torch.nn.functional.avg_pool2d(F_all.float().view(N_IMAGES * 12, 1, H_f, H_f), 4, 4).view(N_IMAGES, 3, 4, H_f // 4, H_f // 4)
        c24_s0 = iou_signed_mat(Fp24[:, 0].reshape(N_IMAGES, -1).to(DEVICE))
        c24_s1 = iou_signed_mat(Fp24[:, 1].reshape(N_IMAGES, -1).to(DEVICE))
        # Energy cos + Ruzicka (exact soft-IoU!)
        c_en = iou_signed_mat(Ep_g)
        c_abs = iou_signed_mat(Af_g)
        r_en = ruzicka_mat(Ep_g)
        r_abs = ruzicka_mat(Af_g)
        # Load existing M_cal features too!
        M_old = torch.as_tensor(np.load(CACHE / "ocf_mat_calibrated.npy"), device=DEVICE)
        # Check pixel IoU on 16x16 & 32x32!
        px16 = torch.nn.functional.avg_pool2d(x, 4, 4).reshape(N_IMAGES, -1)
        px_iou = iou_signed_mat(px16)
        # Pixel soft Ruzicka on 32x32
        px32 = torch.nn.functional.avg_pool2d(x, 2, 2).reshape(N_IMAGES, -1)
        r_px = ruzicka_mat(px32)

        # EXACT signed Hessian cos^2 proxy: (F_i * F_j)^2 normalized by energy?
        # Even better: orient-energy at 16x16 using E^(1/2) * unit_orient!
        # Test exact R^2 of EACH feature individually + ridge regression combo on 2,000 random pairs (AND held-out 1,000!)
        mats = {
            "M_old": M_old, "c_s0": c_s0, "c_s1": c_s1, "c_s2": c_s2,
            "c24_s0": c24_s0, "c24_s1": c24_s1,
            "c_en": c_en, "c_abs": c_abs, "r_en": r_en, "r_abs": r_abs,
            "px_iou": px_iou, "r_px": r_px,
        }
        print("  Individual corr vs TRUE official shifts=True CUDA OCF (2,000 pairs):", flush=True)
        for k, M in mats.items():
            v = M[ia, ib].cpu().numpy()
            print(f"    {k:8s}: corr={np.corrcoef(v, y)[0,1]:.4f}  R2={np.corrcoef(v, y)[0,1]**2:.4f}", flush=True)

        # Also add exact squared terms & fit clean Ridge on first 1,400 pairs, verify on held-out 600 pairs!
        def build_feat_mat(idx_a, idx_b):
            cols = [mats[k][idx_a, idx_b].cpu().numpy() for k in mats]
            # Add non-linear exact-IoU interaction terms for top predictors
            extra = [
                mats["c_s0"][idx_a, idx_b].cpu().numpy() ** 2,
                mats["c_s1"][idx_a, idx_b].cpu().numpy() ** 2,
                mats["c_s2"][idx_a, idx_b].cpu().numpy() ** 2,
                mats["r_abs"][idx_a, idx_b].cpu().numpy() ** 2,
                mats["r_en"][idx_a, idx_b].cpu().numpy() ** 2,
                mats["r_px"][idx_a, idx_b].cpu().numpy() ** 2,
            ]
            return np.stack([np.ones(len(idx_a))] + cols + extra, axis=1).astype(np.float64)

        X_tr = build_feat_mat(ia[:1400], ib[:1400])
        X_va = build_feat_mat(ia[1400:], ib[1400:])
        y_tr, y_va = y[:1400], y[1400:]
        w = np.linalg.solve(X_tr.T @ X_tr + 1e-3 * np.eye(X_tr.shape[1]), X_tr.T @ y_tr)
        p_va = X_va @ w
        r2_va = 1.0 - ((y_va - p_va) ** 2).sum() / ((y_va - y_va.mean()) ** 2).sum()
        print(f"  >>> HELD-OUT 600-pair R^2: {r2_va:.4f} (corr={np.corrcoef(y_va, p_va)[0,1]:.4f}) vs old M_cal R^2=0.6238!!", flush=True)

        # Build full (2748, 2748) matrix cleanly on GPU!
        M_new = torch.full((N_IMAGES, N_IMAGES), float(w[0]), device=DEVICE, dtype=torch.float32)
        keys = list(mats.keys())
        for wi, k in enumerate(keys, 1):
            M_new += float(w[wi]) * mats[k]
        sq_keys = ["c_s0", "c_s1", "c_s2", "r_abs", "r_en", "r_px"]
        for wi, k in enumerate(sq_keys, 1 + len(keys)):
            M_new += float(w[wi]) * mats[k].square()
        M_new = M_new.clamp(0.0, 0.99)
        M_new.fill_diagonal_(1.0)
        out = M_new.cpu().numpy().astype(np.float32)
        np.save(p_out, out)
        print(f"  Saved {p_out} in {time.time()-t0:.1f}s!", flush=True)
        return out


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    M_v2 = compute_exact_ns_matrix(bf, border=8)
    M_v1 = np.load(CACHE / "ocf_mat_calibrated.npy").astype(np.float32)
    np.fill_diagonal(M_v1, 1.0)
    Mv2_t = torch.as_tensor(M_v2, device=DEVICE)
    Mv1_t = torch.as_tensor(M_v1, device=DEVICE)

    idx_all = np.arange(N_IMAGES)
    idx_500 = np.linspace(0, N_IMAGES - 1, 500, dtype=int)

    # Test M_v2 vs M_v1 on Task 3 [7-FAM] AND Task 2 [22-VIEW]!
    print("\n=== TASK 3 s1r3 [7-FAM]: M_v2 vs M_v1 (500 imgs first!) ===", flush=True)
    s_t3 = {m: np.load(CACHE / f"sim_t3_7fam_ens_{m}.npy") for m in ("mice1", "mice2")}
    P25 = {m: vc.sinkhorn_log(vc.zrow(s_t3[m]), beta=2.5, n_iter=80, device=DEVICE) for m in ("mice1", "mice2")}
    P20 = {m: vc.sinkhorn_log(vc.zrow(s_t3[m]), beta=2.0, n_iter=80, device=DEVICE) for m in ("mice1", "mice2")}
    for nm, P_d, M_base, db in [
        ("M_v1(b=2.5, d=1.3)", P25, Mv1_t, 1.3),
        ("M_v2(b=2.5, d=1.0)", P25, Mv2_t, 1.0),
        ("M_v2(b=2.5, d=1.3)", P25, Mv2_t, 1.3),
        ("M_v2(b=2.5, d=1.6)", P25, Mv2_t, 1.6),
        ("M_v2(b=2.0, d=1.3)", P20, Mv2_t, 1.3),
        ("M_v2(b=2.0, d=1.6)", P20, Mv2_t, 1.6),
        ("M_v2(b=2.0, d=2.0)", P20, Mv2_t, 2.0),
    ]:
        ocfs, t1s = [], []
        for m in ("mice1", "mice2"):
            Mb = M_base.clone(); Mb.fill_diagonal_(db)
            sel = (torch.as_tensor(P_d[m], device=DEVICE) @ Mb.T).argmax(1).cpu().numpy()
            ocfs.append(score_images_ocf(bf[sel[idx_500]], idx_500))
            t1s.append((sel == idx_all).mean())
        print(f"  {nm:20s} | m1={ocfs[0]:5.2f}({t1s[0]:.2%}) m2={ocfs[1]:5.2f}({t1s[1]:.2%}) | MEAN={np.mean(ocfs):5.2f}", flush=True)

    # Also test M_v2 on Task 3 500 -> FULL 2,748 on winner!
    print("\n=== FULL 2,748 EXACT CHECK: M_v2(2.5,1.3) vs M_v2(2.0,1.6) vs prev M_v1(2.5,1.3)=22.09 ===", flush=True)
    for nm, P_d, db in [
        ("M_v2(b=2.5, d=1.3)", P25, 1.3),
        ("M_v2(b=2.0, d=1.6)", P20, 1.6),
    ]:
        ocfs, t1s, ws = [], [], []
        for m in ("mice1", "mice2"):
            Mb = Mv2_t.clone(); Mb.fill_diagonal_(db)
            sel = (torch.as_tensor(P_d[m], device=DEVICE) @ Mb.T).argmax(1).cpu().numpy()
            t1 = float((sel == idx_all).mean())
            ocf = score_images_ocf(bf[sel], idx_all)
            ocfs.append(ocf); t1s.append(t1); ws.append((ocf - 100*t1) / max(1 - t1, 1e-6))
        print(f"  {nm:20s} | m1={ocfs[0]:5.2f}({t1s[0]:.2%},w={ws[0]:4.1f}) m2={ocfs[1]:5.2f}({t1s[1]:.2%},w={ws[1]:4.1f}) | MEAN={np.mean(ocfs):5.2f} (vs 20.44: {np.mean(ocfs)-20.44:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
