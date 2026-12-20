"""Find exact global optimum of GatedGray gamma sharpening (1.3 peaked at top of grid!)
AND test re-normalizing peak after gamma + margin gate on BOTH Task 2 (s4) & Task 3 (s1r3).
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import exp_test_gray_opt as gopt
import exp_task2_cross10 as t2c
import v5_core as vc

CACHE = Path("exp_cache")


def exact_select_subset(sim: np.ndarray, idx: np.ndarray, K: int = 16, C_cand: int = 8, tau: float = 4.0, conf_gate: float = 0.65):
    _, bf, _ = load_images()
    P = vc.sinkhorn_log(vc.zrow(sim), beta=tau, n_iter=80, device=DEVICE)[idx]
    sel = np.zeros(len(idx), dtype=np.int64)
    top_idxs = np.argpartition(-P, K - 1, axis=1)[:, :K]
    with torch.no_grad():
        for i in range(len(idx)):
            tk = top_idxs[i]
            tk = tk[np.argsort(-P[i, tk])]
            w = P[i, tk]
            w = w / max(w.sum(), 1e-12)
            if w[0] > conf_gate:
                sel[i] = tk[0]
            else:
                tk_t = torch.as_tensor(bf[tk, None], device=DEVICE)
                wt = torch.as_tensor(w, device=DEVICE)
                best_v, best_j = -1.0, 0
                for j in range(min(C_cand, K)):
                    sc_j = t2c.sc.contour_scores(tk_t[j:j+1].expand(K, -1, -1, -1), tk_t, border=8, shifts=False)
                    sc_j[j] = 1.0
                    v = float((sc_j * wt).sum().item())
                    if v > best_v:
                        best_v = v
                        best_j = j
                sel[i] = tk[best_j]
    return sel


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
        print(f"\n=== {task_name}: GAMMA PEAK SWEEP (n_eval={n_eval}, tau={tau}) ===", flush=True)
        cached, base_ocfs = {}, []
        for m in ("mice1", "mice2"):
            tm = time.time()
            sim = np.load(sim_paths[m])
            sel_sub = (
                exact_select_subset(sim, idx, K=16, C_cand=8, tau=base_tau, conf_gate=0.65)
                if use_exact
                else np.argmax(vc.sinkhorn_log(vc.zrow(sim), beta=base_tau, n_iter=80, device=DEVICE), axis=1)[idx]
            )
            sel_t = torch.as_tensor(sel_sub, dtype=torch.long, device=DEVICE)
            P = torch.as_tensor(vc.sinkhorn_log(vc.zrow(sim), beta=tau, n_iter=80, device=DEVICE)[idx], device=DEVICE)
            xq_list, eg_list, ec_list = [], [], []
            for s in range(0, n_eval, 10):
                e = min(s + 10, n_eval)
                w, ci = torch.topk(P[s:e], 12, dim=1)
                w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
                xq, _, eg, ec, _ = gopt.optimize_gray_batch(ci, w, glyph_t, sel_t[s:e], n_steps=32, shift_steps=8, lr=0.15, border=8, init_mode="norm_wmean")
                xq_list.append(xq.cpu()); eg_list.append(eg.cpu()); ec_list.append(ec.cpu())
            xq, eg, ec = torch.cat(xq_list).numpy(), torch.cat(eg_list).numpy(), torch.cat(ec_list).numpy()
            p1 = P.max(dim=1).values.cpu().numpy()
            pred_c = bf[sel_sub]
            base_ocfs.append(score_images_ocf(pred_c, idx))
            cached[m] = (xq, eg, ec, p1, pred_c)
            print(f"  [{m}] prepared in {time.time()-tm:.1f}s (base={base_ocfs[-1]:.2f})", flush=True)
            torch.cuda.empty_cache()

        print(f"  BASE CRISP: m1={base_ocfs[0]:.2f} m2={base_ocfs[1]:.2f} | MEAN={np.mean(base_ocfs):.2f}", flush=True)
        for gam in [1.3, 1.6, 2.0, 2.5, 3.0, 4.0]:
            ocfs = []
            for m in ("mice1", "mice2"):
                xq, eg, ec, p1, pred_c = cached[m]
                use = (p1 < 0.60) & (eg > ec)
                pred = pred_c.copy()
                pred[use] = np.clip(xq[use] ** gam, 0.0, 1.0)
                ocfs.append(score_images_ocf(pred, idx))
            print(f"  gamma={gam:.1f}          | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN={np.mean(ocfs):5.2f} (delta={np.mean(ocfs)-np.mean(base_ocfs):+.2f})", flush=True)
        # Also test peak-renorm after contrast stretch: clip((xq - 0.15) / 0.85, 0, 1) ** gam
        for lo, gam in [(0.15, 1.0), (0.15, 1.5), (0.25, 1.0), (0.25, 1.5)]:
            ocfs = []
            for m in ("mice1", "mice2"):
                xq, eg, ec, p1, pred_c = cached[m]
                use = (p1 < 0.60) & (eg > ec)
                pred = pred_c.copy()
                pred[use] = np.clip((xq[use] - lo) / (1.0 - lo), 0.0, 1.0) ** gam
                ocfs.append(score_images_ocf(pred, idx))
            print(f"  clip({lo:.2f}) g={gam:.1f} | m1={ocfs[0]:5.2f} m2={ocfs[1]:5.2f} | MEAN={np.mean(ocfs):5.2f} (delta={np.mean(ocfs)-np.mean(base_ocfs):+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
