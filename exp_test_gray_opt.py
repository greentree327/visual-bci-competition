"""EXACT test of peak-normalized, margin-gated GRAY expected-OCF optimization
on our BEST saved similarity matrices:
  - Task 2 (s4): sim_t2_rf_14v_{mice1,mice2}.npy (already 40.14 OCF crisp!)
  - Task 3 (s1r3): sim_t3_final_ens_{mice1,mice2}.npy (already 25.17 / 22.17 OCF crisp!)
Evaluated on EXACT OFFICIAL CUDA OCF (500 stratified images/mouse first, then full 2,748 on winner!).
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import sec24_contour as sc
import v5_core as vc

CACHE = Path("exp_cache")


def target_bank(images, border=8):
    with torch.autocast(device_type=images.device.type, enabled=False):
        t = sc._fields((images[:, None] >= 0.5).float(), border)
        _, _, g = sc._operators(t.shape[-1], t.device)
        b = sc._blur(t.square().sum(2), g)
    return t, b


def expected_contour_scores(pred, t_fields, t_energy, border=8, shifts=True):
    """pred: (B, 64, 64), t_fields: (B, K, 3, 4, H, W), t_energy: (B, K, 3, H, W) -> (B, K)."""
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p = sc._fields(pred[:, None].float(), border)  # (B, 3, 4, H, W)
        h = p.shape[-1]
        _, _, g = sc._operators(h, p.device)
        a = sc._blur(p.square().sum(2), g)  # (B, 3, H, W)
        B, K = t_fields.shape[:2]
        out = torch.empty((B, K), device=pred.device, dtype=torch.float32)
        offsets = [(i, j) for i in range(3) for j in range(3)] if shifts else [(0, 0)]
        for k in range(K):
            tk = t_fields[:, k]
            bk = t_energy[:, k]
            if shifts:
                wt, wb = F.pad(tk, (1,)*4), F.pad(wb_in := bk, (1,)*4)
            else:
                wt, wb = tk, bk
            agr = torch.zeros_like(a)
            for i, j in offsets:
                sh_t = wt[..., i:i+h, j:j+h]
                sh_b = wb[..., i:i+h, j:j+h]
                cross = sc._blur((p * sh_t).sum(2), g)
                cos2 = cross.relu().square() / (a * sh_b).clamp_min(1e-18)
                agr = torch.maximum(agr, cos2.clamp_max(1.0))
            shared = (torch.minimum(a, bk) * agr).sum((1, 2, 3))
            union = (a + bk).sum((1, 2, 3)) - shared
            out[:, k] = torch.where(union > 0, shared / union.clamp_min(1e-12), torch.ones_like(union))
        return out


def optimize_gray_batch(cand_idx, cand_w, glyph_t, crisp_idx, n_steps=32, shift_steps=8, lr=0.15, border=8, init_mode="norm_wmean"):
    B, K = cand_idx.shape
    with torch.no_grad():
        t_imgs = glyph_t[cand_idx.reshape(-1)]
        tf, te = target_bank(t_imgs, border)
        tf = tf.reshape(B, K, *tf.shape[1:])
        te = te.reshape(B, K, *te.shape[1:])
        wmean = (cand_w[:, :, None, None] * t_imgs.reshape(B, K, 64, 64)).sum(1)
        norm_wmean = wmean / wmean.amax(dim=(1, 2), keepdim=True).clamp_min(1e-3)
        init = (0.5 * glyph_t[crisp_idx] + 0.5 * norm_wmean) if init_mode == "top1_blend" else norm_wmean
        logits = torch.logit(init.clamp(0.03, 0.97))
    logits = logits.detach().requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=lr)
    shift_from = n_steps - shift_steps
    for step in range(n_steps):
        x = torch.sigmoid(logits)
        s = expected_contour_scores(x, tf, te, border, step >= shift_from)
        loss = -(cand_w * s).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        g = torch.sigmoid(logits)
        # Quantize to exact uint8 [0..255] matching PNG submission!
        g_u8 = (g * 255.0).round().clamp(0, 255).to(torch.uint8)
        xq = g_u8.float() / 255.0
        eg = (cand_w * expected_contour_scores(xq, tf, te, border, True)).sum(1)
        ec = (cand_w * expected_contour_scores(glyph_t[crisp_idx], tf, te, border, True)).sum(1)
        # Also test crisp thresholded version of optimized gray!
        xb = (xq >= 0.5).float()
        eb_s = (cand_w * expected_contour_scores(xb, tf, te, border, True)).sum(1)
    return xq, xb, eg, ec, eb_s


def eval_task(task_name, sim_paths, tau_list, K=12, n_eval=250, batch=25):
    _, bf, _ = load_images()
    glyph_t = torch.as_tensor(bf, dtype=torch.float32, device=DEVICE)
    idx = np.linspace(0, N_IMAGES - 1, n_eval, dtype=int)
    print(f"\n================ PEAK-NORM GATED GRAY OPT: {task_name} (n_eval={n_eval}, K={K}) ================", flush=True)

    for tau in tau_list:
        for init_mode in ("norm_wmean", "top1_blend"):
            crisp_ocfs, gated_g_ocfs, all_g_ocfs, gated_b_ocfs, n_used_list = [], [], [], [], []
            for m in ("mice1", "mice2"):
                sim = np.load(sim_paths[m])
                P = vc.sinkhorn_log(vc.zrow(sim), beta=tau, n_iter=80, device=DEVICE)
                P_t = torch.as_tensor(P[idx], device=DEVICE)
                p1, amax = P_t.max(dim=1)
                pred_crisp = glyph_t[amax].cpu().numpy()
                pred_gated_g = pred_crisp.copy()
                pred_all_g = pred_crisp.copy()
                pred_gated_b = pred_crisp.copy()
                n_used = 0
                for s in range(0, n_eval, batch):
                    e = min(s + batch, n_eval)
                    w, ci = torch.topk(P_t[s:e], K, dim=1)
                    w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
                    xq, xb, eg, ec, eb_s = optimize_gray_batch(
                        ci, w, glyph_t, amax[s:e], n_steps=32, shift_steps=8, lr=0.15, border=8, init_mode=init_mode
                    )
                    # Only apply where p1 < 0.60 and e_gray > e_crisp!
                    use_g = ((p1[s:e] < 0.60) & (eg > ec)).cpu().numpy()
                    use_b = ((p1[s:e] < 0.60) & (eb_s > ec)).cpu().numpy()
                    xq_np, xb_np = xq.cpu().numpy(), xb.cpu().numpy()
                    pred_all_g[s:e] = xq_np
                    pred_gated_g[s:e][use_g] = xq_np[use_g]
                    pred_gated_b[s:e][use_b] = xb_np[use_b]
                    n_used += int(use_g.sum())
                crisp_ocfs.append(score_images_ocf(pred_crisp, idx))
                gated_g_ocfs.append(score_images_ocf(pred_gated_g, idx))
                all_g_ocfs.append(score_images_ocf(pred_all_g, idx))
                gated_b_ocfs.append(score_images_ocf(pred_gated_b, idx))
                n_used_list.append(n_used)
            print(
                f"  tau={tau:.1f} {init_mode:10s} | Crisp={np.mean(crisp_ocfs):5.2f} | "
                f"GatedGray={np.mean(gated_g_ocfs):5.2f} (m1={gated_g_ocfs[0]:.2f} m2={gated_g_ocfs[1]:.2f}, used={n_used_list}) | "
                f"AllGray={np.mean(all_g_ocfs):5.2f} | GatedBin={np.mean(gated_b_ocfs):5.2f}",
                flush=True,
            )


def main():
    t0 = time.time()
    eval_task("TASK 2 (s4, 40.14 base)", {"mice1": CACHE / "sim_t2_rf_14v_mice1.npy", "mice2": CACHE / "sim_t2_rf_14v_mice2.npy"}, [2.5, 3.5, 4.5], K=12, n_eval=250, batch=25)
    eval_task("TASK 3 (s1r3, 22.17 base)", {"mice1": CACHE / "sim_t3_final_ens_mice1.npy", "mice2": CACHE / "sim_t3_final_ens_mice2.npy"}, [2.0, 3.0, 4.0], K=12, n_eval=250, batch=25)
    print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
