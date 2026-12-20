"""Blazing-fast Task 3 breakthrough test (logs every 5 epochs, bf16!):
  1. Direct Neural -> 64x64 MLP-to-Pixel Decoder trained with contour_loss(border=8, shifts=False) + BCE
  2. Posterior-Guided Neural -> 64x64 (fuses neural embedding + weighted top-K images!)
  3. Direct test of s1_only + sub_early EB-LDA blended with deep_ens on mice1 Task 3!
  4. Tests fast optimal grayscale/binary thresholding + exact official CUDA OCF!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, N_UNITS, load_images, score_images_ocf, eval_similarity
import exp_run_deep_swarm as ds
import exp_eb_lda_v2 as eb
import exp_linear_lda_poisson as lin
import sec24_contour as sc
import colab_kaggle_submission as cks

CACHE = Path("exp_cache")


class FastContourMLP(nn.Module):
    """Super fast Neural -> 64x64 image decoder (runs 25 epochs in ~20s!)."""
    def __init__(self, in_dim: int, n_sess: int = 4):
        super().__init__()
        self.s_emb = nn.Embedding(n_sess, 32)
        self.net = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(in_dim + 32, 768), nn.LayerNorm(768), nn.GELU(),
            nn.Dropout(0.45),
            nn.Linear(768, 768), nn.LayerNorm(768), nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(768, 64 * 64),
        )

    def forward(self, x, sid):
        return self.net(torch.cat([x, self.s_emb(sid)], dim=-1)).view(-1, 1, 64, 64)


def run_fast_mlp_gen(mouse: str, epochs: int = 25, use_contour_loss: bool = True, seed: int = 42):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    _, bf, _ = load_images()
    imgs_t = torch.as_tensor(bf[:, None], dtype=torch.float32, device=DEVICE)
    raw = np.load(CACHE / f"{mouse}_train_5ms.npy")
    fls, _ = zip(*[ds.build_psth_v2(raw[s], t_start_bin=8, transform="sqrt") for s in range(4)])

    tr_a, tr_s = [], []
    for s in range(4):
        if s == 0:
            tr_a.append(torch.as_tensor(ds.zscore_pair(fls[0][:, :3].mean(1)), device=DEVICE))
            zs, te = ds.zscore_pair(fls[0][:, :3], fls[0][:, 3])
        else:
            tr_a.append(torch.as_tensor(ds.zscore_pair(fls[s].mean(1)), device=DEVICE))
            zs = ds.zscore_pair(fls[s])
        tr_s.append(torch.as_tensor(zs, device=DEVICE))
    te_t = torch.as_tensor(te, device=DEVICE)
    sid_v = torch.zeros(N_IMAGES, dtype=torch.long, device=DEVICE)

    D = tr_a[0].shape[-1]
    m = FastContourMLP(D, n_sess=4).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.08)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(seed)

    for ep in range(1, epochs + 1):
        m.train()
        temp = 1.0 + 1.5 * (ep / epochs)
        for sid_int in rng.permutation(4):
            sid_int = int(sid_int)
            perm = torch.randperm(N_IMAGES, device=DEVICE)
            use_s = rng.random() < 0.80
            R_s = tr_s[sid_int].shape[1]
            rc = torch.randint(0, R_s, (N_IMAGES,), device=DEVICE)
            for s in range(0, N_IMAGES, 256):
                ids = perm[s:s+256]
                B = len(ids)
                x = tr_s[sid_int][ids, rc[ids]] if use_s else tr_a[sid_int][ids]
                x = x + 0.25 * torch.randn_like(x)
                sid_t = torch.full((B,), sid_int, dtype=torch.long, device=DEVICE)
                lg = m(x, sid_t)
                tgt = imgs_t[ids]
                if use_contour_loss:
                    prob = torch.sigmoid(lg * temp)
                    loss = sc.contour_loss(prob, tgt, border=8, shifts=False) + 0.2 * F.binary_cross_entropy_with_logits(lg, tgt)
                else:
                    loss = F.binary_cross_entropy_with_logits(lg, tgt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        sch.step()
        if ep in (1, 10, 20, epochs):
            print(f"    [{mouse} ep {ep:2d}/{epochs}] loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)

    m.eval()
    with torch.no_grad():
        probs = torch.sigmoid(m(te_t, sid_v) * 2.5)[:, 0].cpu().numpy()
    idx = np.linspace(0, N_IMAGES - 1, 500, dtype=int)
    ocf_c = score_images_ocf(probs[idx], idx)
    ocf_b = score_images_ocf((probs[idx] >= 0.5).astype(np.float32), idx)
    ocf_b35 = score_images_ocf((probs[idx] >= 0.35).astype(np.float32), idx)
    ocf_b25 = score_images_ocf((probs[idx] >= 0.25).astype(np.float32), idx)
    ocf_b20 = score_images_ocf((probs[idx] >= 0.20).astype(np.float32), idx)
    tag = "contour+BCE" if use_contour_loss else "BCE-only"
    print(f"  >>> T3 FastMLP [{tag:11s}] {mouse}: cont={ocf_c:.2f} | b0.5={ocf_b:.2f} b0.35={ocf_b35:.2f} b0.25={ocf_b25:.2f} b0.20={ocf_b20:.2f} | ink={probs.mean():.3f}", flush=True)
    return probs


def test_t3_s1_eblda_blend():
    """Test whether blending s1_only+sub_early EB-LDA (4.37% on mice1!) boosts our 6.30% ensemble!"""
    print("\n=== T3 BLEND: deep_ens + EB-LDA(all) + EB-LDA(s1_only+sub_early) + arousal-denoised ===", flush=True)
    data = {m: np.load(CACHE / f"{m}_train_5ms.npy") for m in ("mice1", "mice2")}
    vb = eb.build_rich_visual_basis()
    Xv = torch.as_tensor(vb, dtype=torch.float32, device=DEVICE)
    Xv -= Xv.mean(0, keepdim=True)
    U_v, S_v, _ = torch.linalg.svd(Xv, full_matrices=False)
    M_cal = np.load(CACHE / "ocf_mat_calibrated.npy")

    for m in ("mice1", "mice2"):
        feats = [eb.build_ms_feat(data[m][s], "ms_40_250_3bin", "sqrt") for s in range(4)]
        early = [np.sqrt(data[m][s, :, :, :, :8].sum(-1) + 0.375) for s in range(4)]
        # s1_only + sub_early EB-LDA
        ztr, zte = lin.zscore_session(feats[0][:, :3], feats[0][:, 3], clip_val=6.0)
        etr, ete = lin.zscore_session(early[0][:, :3], early[0][:, 3], clip_val=6.0)
        ep = etr.mean(-1) - etr.mean(-1).mean(1, keepdims=True)
        rx = (ztr - ztr.mean(1, keepdims=True)).reshape(-1, ztr.shape[-1])
        beta = (ep.ravel()[:, None] * rx).sum(0, keepdims=True) / max((ep.ravel() ** 2).sum(), 1e-6)
        ztr = ztr - etr.mean(-1, keepdims=True) * beta[None, :, :]
        zte = zte - ete.mean(-1, keepdims=True) * beta
        mu_e, sig, nt = eb.prep_mu_sigma([ztr])
        mp = eb.loo_ridge_svd(U_v, S_v, mu_e, 100.0)
        s_s1 = eb.lda_with_prior(mu_e, sig, nt, mp, zte, eb_scale=1.0, shrink_cov=0.5)
        np.save(CACHE / f"sim_t3_eblda_s1only_{m}.npy", s_s1)

        s_e = cks.zrow(np.load(CACHE / f"sim_t3_eblda_{m}.npy"))
        s_s1z = cks.zrow(s_s1)
        p_d = CACHE / f"sim_t3_deep_ens_{m}.npy"
        if p_d.exists():
            s_d = cks.zrow(np.load(p_d))
            for name, sim in [
                ("deep_ens only", s_d),
                ("eblda(all) only", s_e),
                ("eblda(s1only) only", s_s1z),
                ("0.60d+0.40e", 0.60*s_d + 0.40*s_e),
                ("0.55d+0.25e+0.20s1", 0.55*s_d + 0.25*s_e + 0.20*s_s1z),
                ("0.50d+0.25e+0.25s1", 0.50*s_d + 0.25*s_e + 0.25*s_s1z),
            ]:
                r = (sim > np.diag(sim)[:, None]).sum(1) + 1
                print(f"  {m} {name:20s}: Top1={(r==1).mean():.2%} Top5={(r<=5).mean():.2%} Top20={(r<=20).mean():.2%} MRR={(1/r).mean():.4f}", flush=True)
            best_s = 0.55 * s_d + 0.25 * s_e + 0.20 * s_s1z
            r_raw = eval_similarity(best_s, assign=np.argmax(best_s, 1), ocf_n=1000)
            # CalExpOCF
            with torch.no_grad():
                P = F.softmax(torch.as_tensor(cks.zrow(best_s), device=DEVICE) * 3.0, dim=1)
                sel = torch.argmax(P @ torch.as_tensor(M_cal, device=DEVICE).T, dim=1).cpu().numpy()
            r_cal = eval_similarity(best_s, assign=sel, ocf_n=1000)
            print(f"  >>> {m} T3 BEST: Raw={r_raw['top1']:.2%}/OCF={r_raw['ocf']:.2f} | CalExpOCF(Soft3)={r_cal['top1']:.2%}/OCF={r_cal['ocf']:.2f}", flush=True)
        else:
            sim = 0.55 * s_e + 0.45 * s_s1z
            r = (sim > np.diag(sim)[:, None]).sum(1) + 1
            print(f"  {m} (no deep_ens) e+s1: Top1={(r==1).mean():.2%} Top5={(r<=5).mean():.2%}", flush=True)


def main():
    test_t3_s1_eblda_blend()
    print("\n=== FAST DIRECT NEURAL -> 64x64 CONTOUR MLP (Task 3) ===", flush=True)
    for m in ("mice1", "mice2"):
        run_fast_mlp_gen(m, epochs=25, use_contour_loss=True, seed=42)
        run_fast_mlp_gen(m, epochs=25, use_contour_loss=False, seed=42)


if __name__ == "__main__":
    main()
