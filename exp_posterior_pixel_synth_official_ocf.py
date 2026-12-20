"""ZERO-RETRAINING BREAKTHROUGH CHECK:
Test exact neural posterior-weighted pixel map `p_pix = P_b @ bf` (over TOP-K or ALL 2,748 chars!)
with peak normalization + crisp binary thresholding + contrast-sharpened grayscale + confidence gating
(keep exact crisp char c* from M_v3 whenever p_max >= gate!)
Scored directly with EXACT OFFICIAL RIGID+NONRIGID `baseline/src/ocf/score.py` on Task 3 s1r3 [v5.3]!
(Fast: n=400 screen -> FULL 2,748 if ANY config beats 22.68!)
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import v5_core as vc

CACHE = Path("exp_cache")


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    bf_t = torch.as_tensor(bf.reshape(N_IMAGES, -1), dtype=torch.float32, device=DEVICE)  # (2748, 4096)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)
    idx_all = np.arange(N_IMAGES)
    idx_400 = np.linspace(0, N_IMAGES - 1, 400, dtype=int)

    # Load Task 3 v5.3 BEST (22.68 full 2,748!)
    s_t3 = {m: np.load(CACHE / f"sim_t3_v52_final_{m}.npy") for m in ("mice1", "mice2")}
    P30 = {m: torch.as_tensor(vc.sinkhorn_log(vc.zrow(s_t3[m]), beta=3.0, n_iter=80, device=DEVICE), device=DEVICE) for m in ("mice1", "mice2")}
    P20 = {m: torch.as_tensor(vc.sinkhorn_log(vc.zrow(s_t3[m]), beta=2.0, n_iter=80, device=DEVICE), device=DEVICE) for m in ("mice1", "mice2")}

    # Base crisp M_v3(3.0, 1.0)
    base_sel = {m: (P30[m] @ M_v3.T).argmax(1).cpu().numpy() for m in ("mice1", "mice2")}
    base_ocf = [score_images_ocf(bf[base_sel[m][idx_400]], idx_400) for m in ("mice1", "mice2")]
    print(f"BASE M_v3(3.0, 1.0) crisp (n=400): m1={base_ocf[0]:.2f} m2={base_ocf[1]:.2f} | MEAN={np.mean(base_ocf):.2f}", flush=True)

    # Precompute peak-normalized posterior pixel maps for K in (16, 48, 2748) at beta=3.0 & 2.0!
    def make_ppix(P_t, K):
        if K < N_IMAGES:
            v, i = torch.topk(P_t, K, dim=1)
            v = v / v.sum(1, keepdim=True).clamp_min(1e-12)
            Pk = torch.zeros_like(P_t); Pk.scatter_(1, i, v)
        else:
            Pk = P_t
        pix = (Pk @ bf_t).reshape(N_IMAGES, 64, 64)
        mx = pix.amax(dim=(1, 2), keepdim=True).clamp_min(1e-5)
        return (pix / mx).cpu().numpy()

    def make_blend_ppix(P_t, sel, alpha=0.5, K=32):
        """Blend winner crisp glyph c* (weight alpha) with peak-norm top-K posterior mean (1-alpha)!"""
        pp = make_ppix(P_t, K)
        return alpha * bf[sel] + (1.0 - alpha) * pp

    print("\n--- [1] PURE POSTERIOR PIXEL-CONSENSUS (ungated, beta=3.0) ---", flush=True)
    for K in (12, 32, 2748):
        pp = {m: make_ppix(P30[m], K) for m in ("mice1", "mice2")}
        for kind, fn in [
            ("cont g=1.0", lambda x: x),
            ("cont g=1.6", lambda x: x ** 1.6),
            ("cont g=2.5", lambda x: x ** 2.5),
            ("bin 0.35",   lambda x: (x >= 0.35).astype(np.float32)),
            ("bin 0.45",   lambda x: (x >= 0.45).astype(np.float32)),
            ("bin 0.55",   lambda x: (x >= 0.55).astype(np.float32)),
        ]:
            ocfs = [score_images_ocf(fn(pp[m][idx_400]), idx_400) for m in ("mice1", "mice2")]
            print(f"  K={K:4d} {kind:10s} | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN={np.mean(ocfs):5.2f} (d={np.mean(ocfs)-np.mean(base_ocf):+.2f})", flush=True)

    print("\n--- [2] CONF-GATED POSTERIOR PIXEL-CONSENSUS (keep c* if p_max >= gate!) ---", flush=True)
    pp32 = {m: make_ppix(P30[m], 32) for m in ("mice1", "mice2")}
    p1 = {m: P30[m].max(1).values.cpu().numpy() for m in ("mice1", "mice2")}
    for gate in (0.10, 0.20, 0.35):
        for kind, fn in [
            ("bin 0.40",   lambda x: (x >= 0.40).astype(np.float32)),
            ("bin 0.50",   lambda x: (x >= 0.50).astype(np.float32)),
            ("cont g=2.0", lambda x: x ** 2.0),
        ]:
            ocfs = []
            for m in ("mice1", "mice2"):
                pred = bf[base_sel[m][idx_400]].copy()
                u = p1[m][idx_400] < gate
                pred[u] = fn(pp32[m][idx_400][u])
                ocfs.append(score_images_ocf(pred, idx_400))
            print(f"  gate<{gate:.2f} {kind:10s} | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN={np.mean(ocfs):5.2f} (d={np.mean(ocfs)-np.mean(base_ocf):+.2f})", flush=True)

    print("\n--- [3] HYBRID: alpha*c* + (1-alpha)*P32@bf (sharp stroke reinforcement!) ---", flush=True)
    for al in (0.50, 0.65, 0.80):
        bl = {m: make_blend_ppix(P30[m], base_sel[m], alpha=al, K=32) for m in ("mice1", "mice2")}
        for kind, fn in [("cont g=1.0", lambda x: x), ("cont g=1.5", lambda x: x ** 1.5), ("bin 0.45", lambda x: (x >= 0.45).astype(np.float32))]:
            ocfs = [score_images_ocf(fn(bl[m][idx_400]), idx_400) for m in ("mice1", "mice2")]
            print(f"  a={al:.2f} {kind:10s} | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN={np.mean(ocfs):5.2f} (d={np.mean(ocfs)-np.mean(base_ocf):+.2f})", flush=True)

    print("\n--- [4] UNGATED POSTERIOR PIXEL-CONSENSUS AT beta=2.0 (K=2748, pure soft avg!) ---", flush=True)
    pp2 = {m: make_ppix(P20[m], 2748) for m in ("mice1", "mice2")}
    for thr in (0.25, 0.35, 0.45, 0.55):
        ocfs = [score_images_ocf((pp2[m][idx_400] >= thr).astype(np.float32), idx_400) for m in ("mice1", "mice2")]
        print(f"  b=2.0 bin>={thr:.2f} | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN={np.mean(ocfs):5.2f} (d={np.mean(ocfs)-np.mean(base_ocf):+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
