"""FAST ZERO-RETRAINING FUSION TEST across ALL cached Task 2 & Task 3 model families!
Tests fusion paradigms we NEVER tried before (we only ever did linear zrow average!):
  1. Per-model CSLS hubness removal BEFORE ensembling
  2. Product-of-Experts (mean log-softmax / log-Sinkhorn) vs Mixture-of-Experts (mean Sinkhorn P!)
  3. Reciprocal-Rank / Power-zrow fusion (emphasizes confident top hits!)
  4. Clean nested/equal weighting including AncSeq4-V (6.00% m1!) & AlTF4 (5.79% m1 / 2.69% m2!)
Evaluates ALL 2,748 ranks/MRR in ~10s, then EXACT FULL 2,748 Official CUDA OCF on winning fusion!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import v5_core as vc

CACHE = Path("exp_cache")


def quick_m(sim):
    r = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return float((r == 1).mean()), float((r <= 5).mean()), float((r <= 20).mean()), float((1.0 / r).mean())


def csls_t(sim: np.ndarray, k: int = 30, alpha: float = 0.35) -> np.ndarray:
    S = torch.as_tensor(vc.zrow(sim), dtype=torch.float32, device=DEVICE)
    rt = torch.topk(S, k, dim=1).values.mean(1, keepdim=True)
    rs = torch.topk(S, k, dim=0).values.mean(0, keepdim=True)
    return (S - alpha * (rt + rs)).cpu().numpy()


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    idx_all = np.arange(N_IMAGES)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)

    # ===== 1. TASK 3: ALL 9 DIVERSE FAMILIES =====
    print("================ TASK 3 (s1r3): FUSION PARADIGMS ACROSS ALL 9 FAMILIES ================", flush=True)
    t3_names = ["clip4", "deep_ens", "bigru2", "rf_eblda", "aligned_rf", "eblda_s1only", "resonly6", "albigru4_ce", "altf4_ce", "ancseq4_V"]
    t3_w     = [0.16,    0.13,       0.06,     0.07,       0.08,         0.06,           0.07,       0.11,          0.13,       0.13]
    t3_raw = {m: {k: np.load(CACHE / f"sim_t3_{k}_{m}.npy") for k in t3_names} for m in ("mice1", "mice2")}

    # Precompute variants per family
    t3_z, t3_c, t3_sm, t3_sh = {}, {}, {}, {}
    for m in ("mice1", "mice2"):
        t3_z[m]  = {k: vc.zrow(t3_raw[m][k]) for k in t3_names}
        t3_c[m]  = {k: vc.zrow(csls_t(t3_raw[m][k], 30, 0.35)) for k in t3_names}
        t3_sm[m] = {k: torch.softmax(torch.as_tensor(t3_z[m][k], device=DEVICE) * 2.5, dim=1).cpu().numpy() for k in t3_names}
        t3_sh[m] = {k: vc.sinkhorn_log(t3_z[m][k], beta=2.5, n_iter=50, device=DEVICE) for k in t3_names}

    def score_fusion(label, fn_m):
        rs = [quick_m(fn_m(m)) for m in ("mice1", "mice2")]
        mt1, mt5, mt20, mmrr = [np.mean([x[i] for x in rs]) for i in range(4)]
        print(f"  {label:24s} | m1={rs[0][0]:.2%}/{rs[0][3]:.4f} m2={rs[1][0]:.2%}/{rs[1][3]:.4f} | MEAN T1={mt1:.2%} T5={mt5:.2%} T20={mt20:.2%} MRR={mmrr:.4f}", flush=True)
        return mmrr

    score_fusion("prev_v5.3 (22.68)",      lambda m: np.load(CACHE / f"sim_t3_v52_final_{m}.npy"))
    score_fusion("10f Linear Z-avg",       lambda m: sum(w * t3_z[m][k] for w, k in zip(t3_w, t3_names)))
    score_fusion("10f Per-Model CSLS",     lambda m: sum(w * t3_c[m][k] for w, k in zip(t3_w, t3_names)))
    score_fusion("10f MoE (mean SH2.5)",   lambda m: sum(w * t3_sh[m][k] for w, k in zip(t3_w, t3_names)))
    score_fusion("10f MoE (mean SM2.5)",   lambda m: sum(w * t3_sm[m][k] for w, k in zip(t3_w, t3_names)))
    score_fusion("10f PoE (mean log SH)",  lambda m: sum(w * np.log(np.clip(t3_sh[m][k], 1e-12, 1.0)) for w, k in zip(t3_w, t3_names)))
    score_fusion("10f PoE (mean log SM)",  lambda m: sum(w * np.log(np.clip(t3_sm[m][k], 1e-12, 1.0)) for w, k in zip(t3_w, t3_names)))
    score_fusion("10f 0.6*Z + 0.4*CSLS",   lambda m: sum(w * (0.6*t3_z[m][k] + 0.4*t3_c[m][k]) for w, k in zip(t3_w, t3_names)))
    score_fusion("10f 0.5*PoE + 0.5*MoE",  lambda m: 0.5*vc.zrow(sum(w * np.log(np.clip(t3_sh[m][k], 1e-12, 1.0)) for w, k in zip(t3_w, t3_names))) + 0.5*vc.zrow(sum(w * t3_sh[m][k] for w, k in zip(t3_w, t3_names))))
    # Also test exact **Direct MoE @ M_v3.T** (no post-ensemble Sinkhorn!) and **Per-model CSLS on prev_v5.3**!
    print("\n--- EXACT FULL 2,748 OFFICIAL CUDA OCF: BEST TASK 3 FUSIONS (prev = 22.68) ---", flush=True)
    for lbl, fn_sel in [
        ("10f Per-Model CSLS",  lambda m: (torch.as_tensor(vc.sinkhorn_log(vc.zrow(sum(w * t3_c[m][k] for w, k in zip(t3_w, t3_names))), beta=3.0, n_iter=80, device=DEVICE), device=DEVICE) @ M_v3.T).argmax(1).cpu().numpy()),
        ("10f PoE(logSH) SH3",  lambda m: (torch.as_tensor(vc.sinkhorn_log(vc.zrow(sum(w * np.log(np.clip(t3_sh[m][k], 1e-12, 1.0)) for w, k in zip(t3_w, t3_names))), beta=3.0, n_iter=80, device=DEVICE), device=DEVICE) @ M_v3.T).argmax(1).cpu().numpy()),
        ("10f Direct MoE SH2.5",lambda m: (torch.as_tensor(sum(w * t3_sh[m][k] for w, k in zip(t3_w, t3_names)), device=DEVICE) @ M_v3.T).argmax(1).cpu().numpy()),
        ("10f MoE(SH) -> SH3",  lambda m: (torch.as_tensor(vc.sinkhorn_log(vc.zrow(sum(w * t3_sh[m][k] for w, k in zip(t3_w, t3_names))), beta=3.0, n_iter=80, device=DEVICE), device=DEVICE) @ M_v3.T).argmax(1).cpu().numpy()),
    ]:
        ocfs, t1s, ws = [], [], []
        for m in ("mice1", "mice2"):
            sel = fn_sel(m)
            t1 = float((sel == idx_all).mean())
            ocf = score_images_ocf(bf[sel], idx_all)
            ocfs.append(ocf); t1s.append(t1); ws.append((ocf - 100*t1) / max(1 - t1, 1e-6))
        print(f"  {lbl:22s} | m1={ocfs[0]:5.2f}({t1s[0]:.2%},w={ws[0]:4.1f}) m2={ocfs[1]:5.2f}({t1s[1]:.2%},w={ws[1]:4.1f}) | MEAN={np.mean(ocfs):5.2f} (vs 20.44: {np.mean(ocfs)-20.44:+.2f})", flush=True)

    # ===== 2. TASK 2: CLEAN FUSION OF v5.4 (40.74) + v5.6 (m2=32.72!) =====
    print("\n================ TASK 2 (s4): FUSION OF ALL VERIFIED EM + DEEP FAMILIES (prev = 40.74) ================", flush=True)
    Mb15 = M_v3.clone(); Mb15.fill_diagonal_(1.5)
    t2_14 = {m: vc.zrow(np.load(CACHE / f"sim_t2_rf_14v_{m}.npy")) for m in ("mice1", "mice2")}
    t2_22 = {m: vc.zrow(np.load(CACHE / f"sim_t2_er22_clean_{m}.npy")) for m in ("mice1", "mice2")}
    t2_53 = {m: vc.zrow(np.load(CACHE / f"sim_t2_v53_gru_{m}.npy")) for m in ("mice1", "mice2")}
    t2_54 = {m: vc.zrow(np.load(CACHE / f"sim_t2_v54_{m}.npy")) for m in ("mice1", "mice2")}
    t2_56 = {m: vc.zrow(np.load(CACHE / f"sim_t2_v56_V_{m}.npy")) for m in ("mice1", "mice2")}
    t2_csl = {m: vc.zrow(csls_t(t2_54[m], 30, 0.30)) for m in ("mice1", "mice2")}

    score_fusion("T2 v5.4 (40.74)",   lambda m: t2_54[m])
    score_fusion("T2 0.5*v54+0.5*v56",lambda m: 0.5 * t2_54[m] + 0.5 * t2_56[m])
    score_fusion("T2 v5.4 + CSLS",    lambda m: t2_csl[m])
    for lbl, sd in [
        ("T2 v5.4+CSLS (7.5,1.5)", t2_csl),
        ("T2 50/50 v54+v56",       {m: 0.5 * t2_54[m] + 0.5 * t2_56[m] for m in ("mice1", "mice2")}),
    ]:
        ocfs, t1s, ws = [], [], []
        for m in ("mice1", "mice2"):
            P = torch.as_tensor(vc.sinkhorn_log(vc.zrow(sd[m]), beta=7.5, n_iter=80, device=DEVICE), device=DEVICE)
            sel = (P @ Mb15.T).argmax(1).cpu().numpy()
            t1 = float((sel == idx_all).mean())
            ocf = score_images_ocf(bf[sel], idx_all)
            ocfs.append(ocf); t1s.append(t1); ws.append((ocf - 100*t1) / max(1 - t1, 1e-6))
        print(f"  {lbl:24s} | m1={ocfs[0]:5.2f}({t1s[0]:.2%},w={ws[0]:4.1f}) m2={ocfs[1]:5.2f}({t1s[1]:.2%},w={ws[1]:4.1f}) | MEAN={np.mean(ocfs):5.2f} (vs 29.98: {np.mean(ocfs)-29.98:+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
