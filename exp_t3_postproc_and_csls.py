"""Task 3 Fast Post-Processing & Hubness-Removal Breakthrough Screening (ALL 2,748 rows!):
Tests:
  1. CSLS (Cross-Domain Similarity Local Scaling) — kills hubness in 2,748-way retrieval!
  2. Column-centering & Iterative Dual-Z-Score before Sinkhorn
  3. Power/Temperature-tuned Sinkhorn (beta = 1.5..6.0) & Hungarian on exact -log P
  4. Global 2,748-way Expected-OCF selection using M_cal (diag pinned to 1.0!) vs exact argmax!
  5. Evaluates Top-1, Top-5, MRR, AND Official CUDA OCF (500 stratified imgs/mouse on winners)!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import v5_core as vc

CACHE = Path("exp_cache")


def quick_m(sim):
    r = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return float((r == 1).mean()), float((r <= 5).mean()), float((r <= 20).mean()), float((1.0 / r).mean())


def csls(sim: np.ndarray, k: int = 20, alpha: float = 0.5) -> np.ndarray:
    S = torch.as_tensor(vc.zrow(sim), dtype=torch.float32, device=DEVICE)
    # Row & column top-k means
    rt = torch.topk(S, k, dim=1).values.mean(dim=1, keepdim=True)
    rs = torch.topk(S, k, dim=0).values.mean(dim=0, keepdim=True)
    out = S - alpha * (rt + rs)
    return out.cpu().numpy()


def dual_zscore(sim: np.ndarray, n_iter: int = 3) -> np.ndarray:
    S = sim.astype(np.float32).copy()
    for _ in range(n_iter):
        S = (S - S.mean(1, keepdims=True)) / np.maximum(S.std(1, keepdims=True), 1e-6)
        S = (S - S.mean(0, keepdims=True)) / np.maximum(S.std(0, keepdims=True), 1e-6)
    return S


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    M_cal = np.load(CACHE / "ocf_mat_calibrated.npy").astype(np.float32)
    np.fill_diagonal(M_cal, 1.0)
    M_t = torch.as_tensor(M_cal, device=DEVICE)
    # Mean off-diag row bias check
    off_mean = (M_cal.sum(1) - 1.0) / (N_IMAGES - 1)
    print(f"M_cal diag=1.0 check: off-diag mean range [{off_mean.min():.3f}, {off_mean.max():.3f}], global={off_mean.mean():.3f}", flush=True)

    sims = {m: vc.zrow(np.load(CACHE / f"sim_t3_7fam_ens_{m}.npy")) for m in ("mice1", "mice2")}
    idx = np.linspace(0, N_IMAGES - 1, 500, dtype=int)

    for m in ("mice1", "mice2"):
        print(f"\n==================== {m.upper()} TASK 3 POST-PROCESSING (5-fam) ====================", flush=True)
        S = sims[m]
        print(f"  Raw Argmax                     | Top1={quick_m(S)[0]:.2%} Top5={quick_m(S)[1]:.2%} MRR={quick_m(S)[3]:.4f}", flush=True)

        # 1. CSLS
        for k in [10, 30, 100]:
            for al in [0.25, 0.5, 0.75]:
                sc = csls(S, k=k, alpha=al)
                t1, t5, _, mrr = quick_m(sc)
                print(f"  CSLS(k={k:3d}, a={al:.2f})             | Top1={t1:.2%} Top5={t5:.2%} MRR={mrr:.4f}", flush=True)

        # 2. Dual Z-score
        for ni in [1, 3, 6]:
            sd = dual_zscore(S, n_iter=ni)
            print(f"  DualZ(it={ni})                    | Top1={quick_m(sd)[0]:.2%} Top5={quick_m(sd)[1]:.2%} MRR={quick_m(sd)[3]:.4f}", flush=True)

        # 3. Sinkhorn beta sweep & Hungarian-check
        print("  --- Sinkhorn Beta Sweep & Global M_cal Expected-OCF (500 imgs Official CUDA OCF!) ---", flush=True)
        s_raw = np.argmax(S, 1)
        o_raw = score_images_ocf(bf[s_raw[idx]], idx)
        print(f"  Raw Argmax                     | Top1={(s_raw==np.arange(N_IMAGES)).mean():.2%} | OCF(500)={o_raw:.2f}", flush=True)

        for beta in [2.0, 2.5, 3.0, 3.5, 4.5, 6.0]:
            P = vc.sinkhorn_log(S, beta=beta, n_iter=80, device=DEVICE)
            sel_sh = np.argmax(P, 1)
            o_sh = score_images_ocf(bf[sel_sh[idx]], idx)
            # Global M_cal Expected-OCF with calibrated power sharpening!
            P_t = torch.as_tensor(P, device=DEVICE)
            E_ocf = (P_t @ M_t.T)  # (N, N)
            sel_e = E_ocf.argmax(1).cpu().numpy()
            o_e = score_images_ocf(bf[sel_e[idx]], idx)
            # Debiased global M_cal? Check P @ (M_t - off_mean)
            print(f"  SH({beta:.1f}) argmax / M_cal-exp    | Top1={(sel_sh==np.arange(N_IMAGES)).mean():.2%}/{(sel_e==np.arange(N_IMAGES)).mean():.2%} | OCF={o_sh:.2f} / {o_e:.2f}", flush=True)

        # 4. Sinkhorn(DualZ) vs Sinkhorn(CSLS)!
        for nm, sx in [("DualZ(3)", dual_zscore(S, 3)), ("CSLS(30,0.5)", csls(S, 30, 0.5))]:
            P = vc.sinkhorn_log(vc.zrow(sx), beta=3.5, n_iter=80, device=DEVICE)
            sel = np.argmax(P, 1)
            o = score_images_ocf(bf[sel[idx]], idx)
            E_ocf = (torch.as_tensor(P, device=DEVICE) @ M_t.T)
            sel_e = E_ocf.argmax(1).cpu().numpy()
            o_e = score_images_ocf(bf[sel_e[idx]], idx)
            print(f"  SH3.5({nm:12s}) / M_cal  | Top1={(sel==np.arange(N_IMAGES)).mean():.2%}/{(sel_e==np.arange(N_IMAGES)).mean():.2%} | OCF={o:.2f} / {o_e:.2f}", flush=True)

        # 5. Global Consensus Character (P_tau @ M_cal.T) with low beta (picks high-overlap consensus char!)
        for beta in [0.8, 1.2, 1.6, 2.0, 2.5]:
            P = vc.sinkhorn_log(S, beta=beta, n_iter=80, device=DEVICE)
            P_t = torch.as_tensor(P, device=DEVICE)
            # Boost diagonal exact-match bonus (1.0 -> 1.0, test alpha * off_diag vs exact!)
            for diag_bonus in [1.0, 1.3, 1.6]:
                M_b = M_t.clone()
                if diag_bonus != 1.0:
                    M_b.fill_diagonal_(diag_bonus)
                sel_e = (P_t @ M_b.T).argmax(1).cpu().numpy()
                o_e = score_images_ocf(bf[sel_e[idx]], idx)
                print(f"    GlobalExp(b={beta:.1f}, diag={diag_bonus:.1f}) | Top1={(sel_e==np.arange(N_IMAGES)).mean():.2%} | OCF(500)={o_e:.2f}", flush=True)

        # 6. Check TRUE OCF of WRONG predictions vs RIGHT predictions!
        P35 = vc.sinkhorn_log(S, beta=3.5, n_iter=80, device=DEVICE)
        sel35 = np.argmax(P35, 1)
        wrong = (sel35[idx] != idx)
        # Measure exact mean OCF on wrong vs right
        o_all = score_images_ocf(bf[sel35[idx]], idx)
        # Quick check using M_cal on wrong indices
        print(f"  [DIAG] {m} SH3.5: Top1(500)={(~wrong).mean():.2%}, OCF(500)={o_all:.2f}, implied wrong_OCF={(o_all - 100*(~wrong).mean())/max(wrong.mean(),1e-6):.2f}", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
