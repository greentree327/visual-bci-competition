"""Direct Neural -> 64x64 Image Generator trained directly with Official-OCF-aligned
differentiable contour_loss(border=8, shifts=True) from sec24_contour.py!
Tests whether direct crisp contour synthesis beats retrieval on noisy single-trial Task 3
(and whether a Confidence-Gated Hybrid beats BOTH)!
"""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench import DEVICE, N_IMAGES, N_UNITS, load_images, score_images_ocf
import exp_run_deep_swarm as ds
import sec24_contour as sc

CACHE = Path(__file__).resolve().parent / "exp_cache"


class NeuralToContourUNet(nn.Module):
    """Maps neural PSTH vector (flat + temporal seq) -> crisp 64x64 character image in [0, 1].
    Directly optimizes differentiable multi-scale oriented contour overlap (sec24_contour.py)!
    """
    def __init__(self, flat_dim: int, n_units: int, n_tbins: int, n_sessions: int = 4, use_sa: bool = True):
        super().__init__()
        self.use_sa = use_sa
        if use_sa:
            self.sa_g = nn.Parameter(torch.ones(n_sessions, flat_dim))
            self.sa_b = nn.Parameter(torch.zeros(n_sessions, flat_dim))
            self.s_emb = nn.Embedding(n_sessions, 32)
            in_d = flat_dim + 32
        else:
            in_d = flat_dim

        self.mlp = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(in_d, 768), nn.LayerNorm(768), nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(768, 512), nn.LayerNorm(512), nn.GELU(),
        )
        self.tconv = nn.Sequential(
            nn.Dropout(0.25),
            nn.Conv1d(n_units, 128, 5, padding=2), nn.GroupNorm(8, 128), nn.GELU(),
            nn.Conv1d(128, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
        )
        # Project to 8x8 spatial latent -> decode to 64x64!
        self.to_8 = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(512 + 256, 128 * 8 * 8),
            nn.GELU(),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 96, 4, stride=2, padding=1), nn.GroupNorm(8, 96), nn.GELU(),  # 16x16
            nn.Conv2d(96, 96, 3, padding=1), nn.GroupNorm(8, 96), nn.GELU(),
            nn.ConvTranspose2d(96, 64, 4, stride=2, padding=1), nn.GroupNorm(8, 64), nn.GELU(),   # 32x32
            nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.GroupNorm(8, 32), nn.GELU(),   # 64x64
            nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, xf, xs, sid=None):
        if self.use_sa:
            xf = xf * self.sa_g[sid] + self.sa_b[sid]
            hf = self.mlp(torch.cat([xf, self.s_emb(sid)], dim=-1))
        else:
            hf = self.mlp(xf)
        ht = self.tconv(xs)
        ht = torch.cat([ht.mean(-1), ht.amax(-1)], dim=-1)
        z = self.to_8(torch.cat([hf, ht], dim=-1)).view(-1, 128, 8, 8)
        return self.dec(z)


def train_and_eval_gen(mouse: str, task: str = "t3", epochs: int = 55, seed: int = 77):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    _, bf, _ = load_images()
    imgs_t = torch.as_tensor(bf[:, None], dtype=torch.float32, device=DEVICE)
    raw = np.load(CACHE / f"{mouse}_train_5ms.npy")
    U = N_UNITS[mouse]
    fls, sqs = zip(*[ds.build_psth_v2(raw[s], t_start_bin=8, transform="sqrt") for s in range(4)])

    if task == "t3":
        use_sa = True
        tr_fa, tr_sa, tr_fs, tr_ss = [], [], [], []
        for s in range(4):
            if s == 0:
                tr_fa.append(torch.as_tensor(ds.zscore_pair(fls[0][:, :3].mean(1)), device=DEVICE))
                tr_sa.append(torch.as_tensor(ds.zscore_pair(sqs[0][:, :3].mean(1), is_seq=True), device=DEVICE))
                zf_s, te_f = ds.zscore_pair(fls[0][:, :3], fls[0][:, 3])
                zq_s, te_q = ds.zscore_pair(sqs[0][:, :3], sqs[0][:, 3])
            else:
                tr_fa.append(torch.as_tensor(ds.zscore_pair(fls[s].mean(1)), device=DEVICE))
                tr_sa.append(torch.as_tensor(ds.zscore_pair(sqs[s].mean(1), is_seq=True), device=DEVICE))
                zf_s = ds.zscore_pair(fls[s])
                zq_s = ds.zscore_pair(sqs[s])
            tr_fs.append(torch.as_tensor(zf_s, device=DEVICE))
            tr_ss.append(torch.as_tensor(zq_s, device=DEVICE))
        te_f_t = torch.as_tensor(te_f, device=DEVICE)
        te_q_t = torch.as_tensor(te_q, device=DEVICE)
        sid_v = torch.zeros(N_IMAGES, dtype=torch.long, device=DEVICE)
        single_p = 0.80
    else:
        use_sa = False
        tr_fa, tr_sa, tr_fs, tr_ss = [], [], [], []
        for s in range(3):
            tr_fa.append(torch.as_tensor(ds.zscore_pair(fls[s].mean(1)), device=DEVICE))
            tr_sa.append(torch.as_tensor(ds.zscore_pair(sqs[s].mean(1), is_seq=True), device=DEVICE))
            tr_fs.append(torch.as_tensor(ds.zscore_pair(fls[s]), device=DEVICE))
            tr_ss.append(torch.as_tensor(ds.zscore_pair(sqs[s]), device=DEVICE))
        te_f_t = torch.as_tensor(ds.zscore_unsup(fls[3].mean(1)), device=DEVICE)
        te_q_t = torch.as_tensor(ds.zscore_unsup(sqs[3].mean(1)), device=DEVICE)
        sid_v = None
        single_p = 0.35

    n_sess = len(tr_fa)
    flat_dim = tr_fa[0].shape[-1]
    n_tbins = tr_sa[0].shape[-1]
    m = NeuralToContourUNet(flat_dim, U, n_tbins, n_sessions=n_sess, use_sa=use_sa).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=1.2e-3, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    rng = np.random.default_rng(seed)

    for ep in range(1, epochs + 1):
        m.train()
        # Anneal sharpness!
        temp = 1.0 + 1.5 * (ep / epochs)
        for sid_int in rng.permutation(n_sess):
            sid_int = int(sid_int)
            perm = torch.randperm(N_IMAGES, device=DEVICE)
            use_s = rng.random() < single_p
            R_s = tr_fs[sid_int].shape[1]
            rc = torch.randint(0, R_s, (N_IMAGES,), device=DEVICE)
            for s in range(0, N_IMAGES, 128):
                c_ids = perm[s:s + 128]
                B = len(c_ids)
                if use_s:
                    r_ids = rc[c_ids]
                    xf = tr_fs[sid_int][c_ids, r_ids] + 0.25 * torch.randn(B, flat_dim, device=DEVICE)
                    xs = tr_ss[sid_int][c_ids, r_ids] + 0.25 * torch.randn(B, U, n_tbins, device=DEVICE)
                else:
                    xf = tr_fa[sid_int][c_ids] + 0.20 * torch.randn(B, flat_dim, device=DEVICE)
                    xs = tr_sa[sid_int][c_ids] + 0.20 * torch.randn(B, U, n_tbins, device=DEVICE)
                sid_t = torch.full((B,), sid_int, dtype=torch.long, device=DEVICE) if use_sa else None
                logits = m(xf, xs, sid_t)
                prob = torch.sigmoid(logits * temp)
                tgt = imgs_t[c_ids]
                # DIRECT DIFFERENTIABLE OCF LOSS (fast shifts=False for screening!) + light BCE!
                loss_c = sc.contour_loss(prob, tgt, border=8, shifts=False)
                loss_b = F.binary_cross_entropy_with_logits(logits, tgt)
                loss = loss_c + 0.25 * loss_b
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        sch.step()

    m.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, N_IMAGES, 128):
            sl = sid_v[s:s+128] if sid_v is not None else None
            lg = m(te_f_t[s:s+128], te_q_t[s:s+128], sl)
            preds.append(torch.sigmoid(lg * 2.5)[:, 0].cpu().numpy())
    preds = np.concatenate(preds, axis=0)
    np.save(CACHE / f"gen_{task}_{mouse}.npy", preds.astype(np.float32))

    # Score continuous + binary thresholds on exact official CUDA OCF (500 stratified images)!
    idx = np.linspace(0, N_IMAGES - 1, 500, dtype=int)
    ocf_c = score_images_ocf(preds[idx], idx)
    ocf_b = score_images_ocf((preds[idx] >= 0.5).astype(np.float32), idx)
    ocf_b35 = score_images_ocf((preds[idx] >= 0.35).astype(np.float32), idx)
    ocf_b25 = score_images_ocf((preds[idx] >= 0.25).astype(np.float32), idx)
    print(f"  [GEN {task} {mouse}] cont={ocf_c:.2f} | bin0.5={ocf_b:.2f} | bin0.35={ocf_b35:.2f} | bin0.25={ocf_b25:.2f} | ink={preds.mean():.3f} ({time.time()-t0:.0f}s)", flush=True)


def main():
    for task in ("t3",):
        for m in ("mice1", "mice2"):
            train_and_eval_gen(m, task=task, epochs=25, seed=77)


if __name__ == "__main__":
    main()
