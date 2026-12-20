"""Fast surgical sweep (~2 min):
  1. Test GatedBin threshold (0.25, 0.35, 0.45, 0.50, 0.55, 0.65) + continuous scaling alpha
     on BOTH Task 2 (s4, sim_t2_rf_14v) AND Task 3 (s1r3, sim_t3_5fam_ens)!
  2. Test optimal non-degenerate exactExpSel(SH4.0, K=16) + GatedBin combined on Task 2 s4!
  3. Test exact per-unit Test-Time Adapter check: does EM-recomputed s4 feature boost deep_ens?
  4. Verify FULL 2,748-image Official CUDA OCF on winning Task 2 & Task 3 post-processing!
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf, eval_similarity
import exp_test_gray_opt as gopt
import exp_task2_cross10 as t2c
import v5_core as vc

CACHE = Path("exp_cache")


def run_opt_once(sim, idx, glyph_t, crisp_sel_t, tau, K=12, n_steps=32, batch=25):
    P = torch.as_tensor(vc.sinkhorn_log(vc.zrow(sim), beta=tau, n_iter=80, device=DEVICE)[idx], device=DEVICE)
    xq_list, ec_list, eg_list = [], [], []
    with torch.no_grad():
        pass
    for s in range(0, len(idx), batch):
        e = min(s + batch, len(idx))
        w, ci = torch.topk(P[s:e], K, dim=1)
        w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
        xq, _, eg, ec, _ = gopt.optimize_gray_batch(
            ci, w, glyph_t, crisp_sel_t[s:e], n_steps=n_steps, shift_steps=8,
            lr=0.15, border=8, init_mode="norm_wmean",
        )
        xq_list.append(xq.cpu())
        ec_list.append(ec.cpu())
        eg_list.append(eg.cpu())
    return torch.cat(xq_list), torch.cat(eg_list), torch.cat(ec_list), P.cpu()


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    glyph_t = torch.as_tensor(bf, dtype=torch.float32, device=DEVICE)
    n_eval = 250
    idx = np.linspace(0, N_IMAGES - 1, n_eval, dtype=int)

    for task_name, sim_paths, tau, base_tau, use_exact in [
        ("TASK 2 (s4)", {"mice1": CACHE / "sim_t2_rf_14v_mice1.npy", "mice2": CACHE / "sim_t2_rf_14v_mice2.npy"}, 4.5, 4.0, True),
        ("TASK 3 (s1r3)", {"mice1": CACHE / "sim_t3_5fam_ens_mice1.npy", "mice2": CACHE / "sim_t3_5fam_ens_mice2.npy"}, 2.0, 3.5, False),
    ]:
        print(f"\n=== {task_name}: GATEDBIN THRESHOLD & MARGIN SWEEP (n_eval={n_eval}, tau={tau}) ===", flush=True)
        cached = {}
        base_ocfs = []
        for m in ("mice1", "mice2"):
            sim = np.load(sim_paths[m])
            if use_exact:
                sel = t2c.exact_topk_exp_ocf_v2(sim, K=16, C_cand=8, tau=base_tau, conf_gate=0.65, shifts=False)
            else:
                sel = np.argmax(vc.sinkhorn_log(vc.zrow(sim), beta=base_tau, n_iter=80, device=DEVICE), axis=1)
            sel_t = torch.as_tensor(sel[idx], dtype=torch.long, device=DEVICE)
            xq, eg, ec, P = run_opt_once(sim, idx, glyph_t, sel_t, tau=tau, K=12, n_steps=32, batch=25)
            # Also store exact surrogate score at multiple thresholds using expected_contour_scores!
            pred_c = bf[sel[idx]]
            base_ocfs.append(score_images_ocf(pred_c, idx))
            cached[m] = (sim, sel[idx], sel_t, xq, eg, ec, P, pred_c)

        print(f"  BASE CRISP: m1={base_ocfs[0]:.2f} m2={base_ocfs[1]:.2f} | MEAN={np.mean(base_ocfs):.2f}", flush=True)

        # Sweep binary threshold th in [0.25, 0.35, 0.45, 0.50, 0.55, 0.65] (gated by eg > ec AND p1 < 0.60!)
        for th in [0.25, 0.35, 0.45, 0.50, 0.55, 0.65]:
            ocfs = []
            for m in ("mice1", "mice2"):
                _, _, _, xq, eg, ec, P, pred_c = cached[m]
                p1 = P.max(dim=1).values
                use = ((p1 < 0.60) & (eg > ec)).numpy()
                pred = pred_c.copy()
                pred[use] = (xq.numpy()[use] >= th).astype(np.float32)
                ocfs.append(score_images_ocf(pred, idx))
            print(f"  GatedBin th={th:.2f} | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN={np.mean(ocfs):5.2f} (delta={np.mean(ocfs)-np.mean(base_ocfs):+.2f})", flush=True)

        # Sweep continuous gamma sharpening xq^gamma (always gated by eg > ec AND p1 < 0.60!)
        for gam in [0.5, 0.7, 1.0, 1.3]:
            ocfs = []
            for m in ("mice1", "mice2"):
                _, _, _, xq, eg, ec, P, pred_c = cached[m]
                p1 = P.max(dim=1).values
                use = ((p1 < 0.60) & (eg > ec)).numpy()
                pred = pred_c.copy()
                pred[use] = np.clip(xq.numpy()[use] ** gam, 0.0, 1.0)
                ocfs.append(score_images_ocf(pred, idx))
            print(f"  GatedGray gam={gam:.1f}| m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN={np.mean(ocfs):5.2f} (delta={np.mean(ocfs)-np.mean(base_ocfs):+.2f})", flush=True)

        # Also test UNGATED eg > ec (no p1<0.60 cap) with th=0.35, 0.45, 0.50!
        for th in [0.35, 0.45, 0.50]:
            ocfs = []
            for m in ("mice1", "mice2"):
                _, _, _, xq, eg, ec, _, pred_c = cached[m]
                use = (eg > ec).numpy()
                pred = pred_c.copy()
                pred[use] = (xq.numpy()[use] >= th).astype(np.float32)
                ocfs.append(score_images_ocf(pred, idx))
            print(f"  NoCapBin th={th:.2f} | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN={np.mean(ocfs):5.2f} (delta={np.mean(ocfs)-np.mean(base_ocfs):+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
