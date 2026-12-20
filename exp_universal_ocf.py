"""Quickly test the theoretical floor & consensus OCF of Chinese characters in pictures.npz:
1. Best single character in the 2,748 bank (maximizing mean OCF across all 2,748 targets)
2. Synthesized image directly optimized via differentiable contour_scores (sec24_contour.py)
   evaluated on the EXACT official CUDA OCF scorer!
"""
import numpy as np
import torch
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, load_images, score_images_ocf
import sec24_contour as sc


def main():
    _, bf, _ = load_images()
    idx_eval = np.linspace(0, N_IMAGES - 1, 200, dtype=int)
    targets_eval = torch.as_tensor(bf[idx_eval, None], device=DEVICE)

    # 1. Compute pairwise exact contour_scores (unregistered) on 200x2748 using fast feat approx first
    feats = sc.contour_features(torch.as_tensor(bf[:, None], device=DEVICE), grid=8)  # (2748, D)
    sim_all = (feats @ feats.T).cpu().numpy()
    mean_sim = sim_all.mean(axis=1)
    top5_bank = np.argsort(-mean_sim)[:5]
    print("Top-5 bank chars by mean contour_features similarity:")
    for k in top5_bank:
        p = np.broadcast_to(bf[k:k+1], (len(idx_eval), 64, 64)).copy()
        ocf = score_images_ocf(p, idx_eval)
        print(f"  char {k:4d}: mean_feat_sim={mean_sim[k]:.4f} | OFFICIAL CUDA OCF={ocf:.2f}")

    # 2. Directly optimize a 64x64 image (continuous logits -> sigmoid) to maximize mean contour_scores!
    # Also test sharper binary-like temperatures and TV/entropy penalties
    idx_opt = np.linspace(0, N_IMAGES - 1, 400, dtype=int)
    t_opt = torch.as_tensor(bf[idx_opt, None], device=DEVICE)
    torch.manual_seed(0)
    # Start from best bank char logits
    init = torch.tensor(bf[top5_bank[0]:top5_bank[0]+1, None], device=DEVICE)
    logits = ((init * 2.0 - 1.0) * 3.0 + 0.1 * torch.randn_like(init)).clone().requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.15)
    for step in range(250):
        # Mini-batch of 40 targets
        bi = torch.randint(0, len(idx_opt), (32,), device=DEVICE)
        temp = 1.0 + 4.0 * (step / 250.0)
        p = torch.sigmoid(logits * temp).expand(32, 1, 64, 64)
        loss = 1.0 - sc.contour_scores(p, t_opt[bi], border=8, shifts=False).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        p_cont = torch.sigmoid(logits * 5.0).cpu().numpy()[0, 0]
        p_bin = (p_cont >= 0.5).astype(np.float32)
        p_hi = (p_cont >= 0.35).astype(np.float32)
        p_lo = (p_cont >= 0.65).astype(np.float32)
    for name, arr in [("synth_cont", p_cont), ("synth_bin0.5", p_bin), ("synth_bin0.35", p_hi), ("synth_bin0.65", p_lo)]:
        ocf = score_images_ocf(np.broadcast_to(arr[None], (len(idx_eval), 64, 64)).copy(), idx_eval)
        print(f"  {name:14s}: ink={arr.mean():.3f} | OFFICIAL CUDA OCF={ocf:.2f}")


if __name__ == "__main__":
    main()
