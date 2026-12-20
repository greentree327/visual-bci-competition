"""EXACT LOCAL BENCHMARK OF merge_v5_gray_submission.py's Stage 2 Gray Expected-OCF
against pure crisp v5.4 M_v3 (Task 2 = 40.74, Task 3 = 22.68)!
Calls merge_v5_gray_submission's EXACT unmodified DEFAULT_BLOCK_CFGS, sinkhorn_posteriors,
and optimize_gray_images — ZERO discrepancy with colab_v54_full_pipeline.ipynb!
Also tests gamma=1.3/1.6 and crisp bin>=0.5 on the exact same Stage 2 outputs.
"""
from pathlib import Path
import time
import numpy as np
import torch
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import merge_v5_gray_submission as mg
import v5_core as vc

CACHE = Path("exp_cache")


def main():
    t0 = time.time()
    _, bf, _ = load_images()
    glyph_t = torch.as_tensor(bf, dtype=torch.float32, device=DEVICE)
    glyph_u8 = (bf * 255.0).round().astype(np.uint8)
    M_v3 = torch.as_tensor(np.load(CACHE / "ocf_mat_v3.npy"), device=DEVICE)
    M_v3.fill_diagonal_(1.0)
    Mb15 = M_v3.clone(); Mb15.fill_diagonal_(1.5)

    n_eval = 400
    idx = np.linspace(0, N_IMAGES - 1, n_eval, dtype=int)
    print("Precomputing target bank on CPU (fp16)...", flush=True)
    tcache = mg.precompute_target_bank(bf, border=8, device=DEVICE, store_device="cpu", store_dtype=torch.float16, batch=256)
    print(f"  target_bank ready in {time.time()-t0:.1f}s", flush=True)

    for task_name, sim_pat, beta, Mb, cfg_keys in [
        ("TASK 2 s4 [v5.4]", "sim_t2_v54_{m}.npy",       7.5, Mb15, {"mice1": "task2_mice1", "mice2": "task2_mice2"}),
        ("TASK 3 s1r3 [v5.4]", "sim_t3_v52_final_{m}.npy", 3.0, M_v3, {"mice1": "task3",       "mice2": "task3"}),
    ]:
        print(f"\n================ {task_name} — EXACT merge_v5_gray_submission.py STAGE 2 (n={n_eval}) ================", flush=True)
        ocf_crisp, ocf_mg, ocf_g13, ocf_g16, ocf_bin, pcts = [], [], [], [], [], []
        for m in ("mice1", "mice2"):
            sim = np.load(CACHE / sim_pat.format(m=m))
            cfg = mg.DEFAULT_BLOCK_CFGS[cfg_keys[m]]
            P_full = mg.sinkhorn_posteriors(mg.zrow(sim), temperature=1.0 / float(cfg["beta"]),
                                            n_iter=int(cfg["sinkhorn_iters"]), device=DEVICE)
            sel_full = (P_full @ Mb.T).argmax(1).cpu().numpy()
            P = P_full[idx]
            sel = sel_full[idx]
            sel_t = torch.as_tensor(sel, dtype=torch.long, device=DEVICE)
            p1 = P.max(dim=1).values
            pred_c = bf[sel]
            pred_mg = pred_c.copy()
            pred_13 = pred_c.copy()
            pred_16 = pred_c.copy()
            pred_bn = pred_c.copy()

            opt_rows = torch.nonzero(p1 < float(cfg["conf_thresh"])).flatten()
            n_used = 0
            bs = 16
            for s in range(0, len(opt_rows), bs):
                rows = opt_rows[s:s + bs]
                w, ci = torch.topk(P[rows], int(cfg["top_k"]), dim=1)
                w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
                g_u8, eg, ec = mg.optimize_gray_images(ci, w, glyph_t, sel_t[rows], cfg, target_cache=tcache)
                use = (eg > ec + float(cfg["gate_margin"])).cpu().numpy()
                if use.any():
                    rn = rows.cpu().numpy()[use]
                    gf = (g_u8.cpu().numpy()[use].astype(np.float32) / 255.0)
                    pred_mg[rn] = gf
                    pred_13[rn] = np.clip(gf ** 1.3, 0.0, 1.0)
                    pred_16[rn] = np.clip(gf ** 1.6, 0.0, 1.0)
                    pred_bn[rn] = (gf >= 0.5).astype(np.float32)
                    n_used += int(use.sum())

            oc_c = score_images_ocf(pred_c, idx)
            oc_m = score_images_ocf(pred_mg, idx)
            oc_13 = score_images_ocf(pred_13, idx)
            oc_16 = score_images_ocf(pred_16, idx)
            oc_bn = score_images_ocf(pred_bn, idx)
            ocf_crisp.append(oc_c); ocf_mg.append(oc_m); ocf_g13.append(oc_13); ocf_g16.append(oc_16); ocf_bin.append(oc_bn)
            pcts.append(n_used / n_eval)
            print(f"  [{m}] used={n_used}/{n_eval} ({n_used/n_eval:.0%}, opt_cand={len(opt_rows)}) | Crisp={oc_c:5.2f} | Stage2Gray(g=1.0)={oc_m:5.2f} ({oc_m-oc_c:+.2f}) | g=1.3={oc_13:5.2f} ({oc_13-oc_c:+.2f}) | g=1.6={oc_16:5.2f} ({oc_16-oc_c:+.2f}) | bin0.5={oc_bn:5.2f} ({oc_bn-oc_c:+.2f})", flush=True)
            torch.cuda.empty_cache()

        print(f"  >>> MEAN | Crisp={np.mean(ocf_crisp):5.2f} | Stage2Gray(g=1.0)={np.mean(ocf_mg):5.2f} ({np.mean(ocf_mg)-np.mean(ocf_crisp):+.2f}) | g=1.3={np.mean(ocf_g13):5.2f} ({np.mean(ocf_g13)-np.mean(ocf_crisp):+.2f}) | g=1.6={np.mean(ocf_g16):5.2f} ({np.mean(ocf_g16)-np.mean(ocf_crisp):+.2f}) | bin0.5={np.mean(ocf_bin):5.2f} ({np.mean(ocf_bin)-np.mean(ocf_crisp):+.2f})", flush=True)

    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
