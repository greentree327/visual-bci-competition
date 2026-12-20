"""DIRECT (NO DOUBLE-SINKHORN!) MoE(SH(beta)) & PoE(logSH) @ M_v3.T on FULL 2,748 Official CUDA OCF!
In task-1215, `10f 0.5*PoE+0.5*MoE` shattered ALL-TIME Task 3 retrieval records:
  m1: 7.35%/0.1443 -> 7.97%/0.1492 (+0.62% Top-1, +0.0049 MRR!)
  m2: 3.24%/0.0819 -> 3.89%/0.0867 (+0.65% Top-1, +0.0048 MRR!)
AND `10f Direct MoE SH2.5` hit ALL-TIME wrong_OCF (m1=19.6, m2=17.9) — it only lost Top-1
because beta=2.5 was too flat and PoE ran a redundant 2nd Sinkhorn!
Sweeps exact beta = 3.0, 3.5, 4.0, 4.5 for BOTH:
  - Direct MoE(mean SH(beta)) @ M_v3.T
  - Normalized PoE(exp(mean log SH(beta))) @ M_v3.T (single Sinkhorn per family, ZERO double-norm!)
  - ALSO checks Task 3 `v5.3` (1-step SH) vs `10f MoE(SH)` vs `v5.4+10f` blend on EXACT FULL 2,748!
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
    idx_all = np.arange(N_IMAGES)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)

    t3_names = ["clip4", "deep_ens", "bigru2", "rf_eblda", "aligned_rf", "eblda_s1only", "resonly6", "albigru4_ce", "altf4_ce", "ancseq4_V"]
    t3_w     = [0.16,    0.13,       0.06,     0.07,       0.08,         0.06,           0.07,       0.11,          0.13,       0.13]
    t3_z = {m: {k: vc.zrow(np.load(CACHE / f"sim_t3_{k}_{m}.npy")) for k in t3_names} for m in ("mice1", "mice2")}

    def eval_full(label, P_dict, M_mat):
        ocfs, t1s, ws = [], [], []
        for m in ("mice1", "mice2"):
            sel = (P_dict[m] @ M_mat.T).argmax(1).cpu().numpy()
            t1 = float((sel == idx_all).mean())
            ocf = score_images_ocf(bf[sel], idx_all)
            ocfs.append(ocf); t1s.append(t1); ws.append((ocf - 100*t1) / max(1 - t1, 1e-6))
        print(f"  {label:28s} | m1={ocfs[0]:5.2f}({t1s[0]:.2%},w={ws[0]:4.1f}) m2={ocfs[1]:5.2f}({t1s[1]:.2%},w={ws[1]:4.1f}) | MEAN={np.mean(ocfs):5.2f} (vs 20.44: {np.mean(ocfs)-20.44:+.2f})", flush=True)
        return float(np.mean(ocfs))

    print("================ TASK 3 (s1r3): DIRECT MoE / PoE (NO DOUBLE-SINKHORN!) FULL 2,748 (prev=22.68) ================", flush=True)
    for b in (3.0, 3.5, 4.0, 4.5):
        P_moe, P_poe = {}, {}
        for m in ("mice1", "mice2"):
            shs = {k: vc.sinkhorn_log(t3_z[m][k], beta=b, n_iter=60, device=DEVICE) for k in t3_names}
            moe = sum(w * shs[k] for w, k in zip(t3_w, t3_names))
            moe = moe / np.maximum(moe.sum(1, keepdims=True), 1e-12)
            lpoe = sum(w * np.log(np.clip(shs[k], 1e-12, 1.0)) for w, k in zip(t3_w, t3_names))
            poe = torch.softmax(torch.as_tensor(lpoe, device=DEVICE), dim=1)
            P_moe[m] = torch.as_tensor(moe, dtype=torch.float32, device=DEVICE)
            P_poe[m] = poe
        eval_full(f"Direct MoE SH({b:.1f}) d=1.0", P_moe, M_v3)
        eval_full(f"Direct PoE SH({b:.1f}) d=1.0", P_poe, M_v3)
        # Also test 0.5*MoE + 0.5*SH(3.0, prev_v5.3)!!
        if b in (3.5, 4.0):
            P_mix = {}
            for m in ("mice1", "mice2"):
                P_v53 = torch.as_tensor(vc.sinkhorn_log(vc.zrow(np.load(CACHE / f"sim_t3_v52_final_{m}.npy")), beta=3.0, n_iter=80, device=DEVICE), device=DEVICE)
                P_mix[m] = 0.5 * P_moe[m] + 0.5 * P_v53
            eval_full(f"0.5*MoE({b:.1f})+0.5*v53SH3", P_mix, M_v3)

    # Quick check sharper d=1.2 on best PoE/MoE (3.5, 4.0)
    Mb12 = M_v3.clone(); Mb12.fill_diagonal_(1.2)
    P_poe35 = {}
    for m in ("mice1", "mice2"):
        shs = {k: vc.sinkhorn_log(t3_z[m][k], beta=3.5, n_iter=60, device=DEVICE) for k in t3_names}
        lpoe = sum(w * np.log(np.clip(shs[k], 1e-12, 1.0)) for w, k in zip(t3_w, t3_names))
        P_poe35[m] = torch.softmax(torch.as_tensor(lpoe, device=DEVICE), dim=1)
    eval_full("Direct PoE SH(3.5) d=1.2", P_poe35, Mb12)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
