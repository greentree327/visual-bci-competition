"""Encoder, part 2: small CNN glyph -> response encoder (CPU-sized variant of the publicly described recipe).

  python enc_cnn.py --fold F --seed S --epochs E        (F = 0..4 cross-fitting fold; requires enc_krr.py caches)

One shared core for both mice: conv9x9 stride 2 (CH/3) - conv5x5 (2CH/3) - avgpool - conv5x5 (CH) - conv3x3 (CH) -
1 residual block, BatchNorm + ELU, CH=48 channels at 16x16. Per-unit readout: 16x16 spatial mask (L1 1e-3) x rank-4
channel weights (+ per-session deltas tied by L2, weight 3) x per-unit mixing to all 19 outputs (w4 + b5 + b10 heads
trained jointly), per-session gain/bias. Loss: MSE whitened by (0.4 S + 0.6 diag S)^-1/2, S = within-char noise
covariance of the training-fold chars. AdamW 3e-3, wd 1e-4, one-cycle, batch 64 chars, +-1 px shift augmentation,
9-shift test-time average.
Output WORK/enc/cnn_f{F}_s{S}.npz: te (held-out char indices), te_{m}_{fs} [4,n_te,D], cand_{m}_{fs} [4,340,D].
Submitted run: seeds 0 (50 epochs) and 1 (30 epochs) for each of the 5 folds (~10-20 min per model on one core).
--limit N trains on the first N training chars only (smoke test).
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfg
import numpy as np


def main(a):
    import torch, torch.nn as nn, torch.nn.functional as F
    import common as C
    from enc_krr import load_z, fold_covs
    MICE, NB = C.MICE, C.NB
    fold, seed, EP = a.fold, a.seed, a.epochs
    CH, K, WHITE, DW = a.ch, a.rank, a.white, a.dw
    HEADS = a.heads.split(","); TT = sum(NB[h] for h in HEADS); U = sum(MICE.values()); S = 4
    IMG = C.glyphs().astype(np.float32); CAND = C.cands()[0].astype(np.float32)
    tr = np.flatnonzero(C.FOLDS != fold); te = np.flatnonzero(C.FOLDS == fold)
    if a.limit: tr = tr[:a.limit]
    torch.manual_seed(seed); np.random.seed(seed)
    Y = {}; Wh = {}
    for m in MICE:
        for h in HEADS:
            Z, _, _ = load_z(m, h); Y[m, h] = torch.tensor(Z.mean(2).transpose(1, 0, 2).copy()); del Z
            CC = np.asarray(fold_covs(m, h)[fold], dtype=np.float64); ws = []
            for s in range(S):
                Cs = CC[s]; d = np.diag(np.diag(Cs))
                ev, V = torch.linalg.eigh(torch.tensor(WHITE * Cs + (1 - WHITE) * d)); ws.append(((V / ev.sqrt()) @ V.T).numpy())
            Wh[m, h] = torch.tensor(np.stack(ws), dtype=torch.float32)

    def bn(c): return nn.BatchNorm2d(c)

    class Res(nn.Module):
        def __init__(s, c):
            super().__init__(); s.a = nn.Conv2d(c, c, 3, 1, 1); s.b = nn.Conv2d(c, c, 3, 1, 1); s.n1 = bn(c); s.n2 = bn(c)
        def forward(s, x): return F.elu(x + s.n2(s.b(F.elu(s.n1(s.a(x))))))

    class Enc(nn.Module):
        def __init__(s):
            super().__init__()
            c1 = CH // 3; c2 = 2 * CH // 3
            s.core = nn.Sequential(nn.Conv2d(1, c1, 9, 2, 4), bn(c1), nn.ELU(), nn.Conv2d(c1, c2, 5, 1, 2), bn(c2), nn.ELU(), nn.AvgPool2d(2),
                                   nn.Conv2d(c2, CH, 5, 1, 2), bn(CH), nn.ELU(), nn.Conv2d(CH, CH, 3, 1, 1), bn(CH), nn.ELU(), Res(CH))
            s.mask = nn.Parameter(torch.randn(U, 256) * 0.03)
            s.W = nn.Parameter(torch.randn(U, K, CH) * 0.1); s.dW = nn.Parameter(torch.zeros(S, U, K, CH))
            s.A = nn.Parameter(torch.randn(U, K, TT) * 0.3)
            s.g = nn.Parameter(torch.ones(S, U, TT)); s.b = nn.Parameter(torch.zeros(S, U, TT))
        def forward(s, x):
            f = s.core(x).flatten(2); p = torch.einsum("bcp,up->buc", f, s.mask)
            z = torch.einsum("buc,sukc->bsuk", p, s.W[None] + s.dW)
            return torch.einsum("bsuk,ukt->bsut", z, s.A) * s.g + s.b          # B,S,U,TT
        def reg(s): return 1e-3 * s.mask.abs().sum(1).mean() + DW * s.dW.pow(2).sum((2, 3)).mean()

    def split(out):
        d = {}; u0 = 0
        for m, nu in MICE.items():
            t0 = 0
            for h in HEADS:
                d[m, h] = out[:, :, u0:u0 + nu, t0:t0 + NB[h]].reshape(out.shape[0], S, -1); t0 += NB[h]
            u0 += nu
        return d

    def shift(x, dy, dx): return torch.roll(x, (dy, dx), (2, 3))               # glyphs have blank margins

    net = Enc(); X = torch.tensor(IMG)[:, None]; XC = torch.tensor(CAND)[:, None]
    nb = (len(tr) + 63) // 64
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=EP * nb)
    trt = torch.tensor(tr); t0 = time.time()
    for ep in range(EP):
        net.train(); pm = torch.randperm(len(tr)); tot = 0
        for i in range(0, len(tr), 64):
            idx = trt[pm[i:i + 64]]; dy, dx = np.random.randint(-1, 2, 2)
            o = split(net(shift(X[idx], int(dy), int(dx)))); loss = 0
            for (m, h), p in o.items():
                r = p - Y[m, h][idx]; loss = loss + torch.einsum("bsd,sde->bse", r, Wh[m, h]).pow(2).mean()
            loss = loss / len(o); tot += loss.item() * len(idx)
            opt.zero_grad(); (loss + net.reg()).backward(); opt.step(); sched.step()
        if ep % 5 == 0 or ep == EP - 1: print(f"ep {ep} loss {tot/len(tr):.4f} {time.time()-t0:.0f}s", flush=True)
    net.eval()

    def predict(Xin):
        acc = 0
        with torch.no_grad():
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    acc = acc + torch.cat([net(shift(Xin[i:i + 128], dy, dx)) for i in range(0, len(Xin), 128)])
        return {k: v.numpy().transpose(1, 0, 2).copy() for k, v in split(acc / 9).items()}      # S,n,D

    pt = predict(X[te]); pc = predict(XC); sv = {"te": te}
    for (m, h) in pt:
        sv[f"te_{m}_{h}"] = pt[m, h].astype(np.float32); sv[f"cand_{m}_{h}"] = pc[m, h].astype(np.float32)
    out = cfg.work(f"enc/cnn{a.tag}_f{fold}_s{seed}.npz"); np.savez(out, **sv)
    # held-out fraction of explainable variance (per head, mean over sessions)
    for m in MICE:
        for h in HEADS:
            Z, _, _ = load_z(m, h); fv = []
            for s in range(S):
                y = Z[s][te].mean(1); R = Z.shape[2]; nv = ((Z[s][te] - y[:, None]) ** 2).sum((0, 1)) / (len(te) * (R - 1)) / R
                fv.append(1 - (((pt[m, h][s] - y) ** 2).mean(0) - nv).sum() / (y.var(0) - nv).sum())
            print(f"EVAL f{fold} s{seed} {m} {h}: held-out FEV {np.mean(fv):.3f}", flush=True)
    print("saved", out, flush=True)


if __name__ == "__main__":
    ap = cfg.parser(__doc__)
    ap.add_argument("--fold", type=int, required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--tag", default="")
    ap.add_argument("--ch", type=int, default=48); ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--white", type=float, default=0.4); ap.add_argument("--dw", type=float, default=3.0)
    ap.add_argument("--heads", default="w4,b5,b10"); ap.add_argument("--limit", type=int, default=0)
    main(cfg.parse(ap))
