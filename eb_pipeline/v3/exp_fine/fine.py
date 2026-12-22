"""Does fine spike timing or co-firing identify glyphs far better than binned counts?
Per session: 2748 glyphs x 4 repeats. Hold out one repeat, templates = mean of the other 3 (shrunk per feature),
per-feature Gaussian score (signal/noise weighting), identify among 2748. Also the summed per-feature d'^2."""
import numpy as np, torch, sys, json
torch.set_num_threads(2)
m, s = sys.argv[1], sys.argv[2]
d = np.load(f'/home/user/data/official/train/{m}/session{s}.npz', allow_pickle=False)
sp, un, tp, tg = d['spike_samples'], d['unit_index'], d['trial_ptr'], d['target']
N, U = len(tg), int(un.max()) + 1; mx = int(sp.max()); fs = 30000 if mx > 2600 else (10000 if mx > 300 else 1000)
tr = np.repeat(np.arange(N), np.diff(tp)); ms = np.minimum((sp.astype(np.int64) * 1000) // fs, 249)
X1 = torch.zeros(N, U, 250, dtype=torch.uint8); X1.index_put_((torch.tensor(tr), torch.tensor(un.astype(np.int64)), torch.tensor(ms)), torch.ones(len(tr), dtype=torch.uint8), accumulate=True)
order = np.lexsort((np.arange(N), tg)); assert (np.bincount(tg) == 4).all(); X1 = X1[torch.tensor(order)]   # [glyph*4]
print(m, s, 'trials', N, 'units', U, 'max sample', mx, 'fs', fs, 'spikes/trial %.0f' % (len(sp) / N), flush=True)
ar = torch.arange(2748)
def evalF(F, name):
    F = F.reshape(2748, 4, -1).float(); D = F.shape[-1]
    F = F - F.mean((0, 1)); gm = F.mean(1); nv = ((F - gm[:, None]) ** 2).sum((0, 1)) / (2748 * 3); sv = (gm.var(0, unbiased=True) - nv / 4).clamp_min(0)
    ok = nv > 1e-9; dp2 = float((2 * sv[ok] / nv[ok]).sum())
    k = sv / (sv + nv / 3 + 1e-12); w = torch.where(ok, 1 / nv.clamp_min(1e-9), torch.zeros_like(nv))
    top1 = top10 = 0; rk = []
    for r in range(4):
        T = F[:, [i for i in range(4) if i != r]].mean(1) * k; x = F[:, r]
        S = 2 * (x * w) @ T.T - ((T ** 2) * w).sum(1)[None]
        rank = (S > S[ar, ar][:, None]).sum(1); top1 += (rank == 0).float().mean().item() / 4; top10 += (rank < 10).float().mean().item() / 4; rk.append(rank.float().median().item())
    out = dict(mouse=m, session=s, feat=name, dim=D, dprime2=round(dp2, 3), top1=round(top1, 4), top10=round(top10, 4), median_rank=float(np.mean(rk)))
    print(json.dumps(out), flush=True); open(f'res_{m}_{s}.jsonl', 'a').write(json.dumps(out) + '\n')
Xw = X1[:, :, 40:240].float()                                    # 200 ms response window
for b in ((200, 50, 25, 10, 5, 2, 1) if len(sys.argv) < 4 else ()):
    evalF(Xw.reshape(N, U, 200 // b, b).sum(-1), f'counts_{b}ms')
for sg in (1, 2, 4):                                              # 1-ms trains smoothed with a Gaussian (jitter-tolerant fine timing)
    t = torch.arange(-4 * sg, 4 * sg + 1).float(); kern = torch.exp(-t ** 2 / (2 * sg ** 2)); kern /= kern.sum()
    Y = torch.cat([torch.nn.functional.conv1d(Xw[i:i + 500].reshape(-1, 1, 200), kern[None, None], padding=4 * sg, stride=sg).reshape(min(500, N - i), -1) for i in range(0, N, 500)]); evalF(Y, f'smooth_sigma{sg}ms'); del Y
# first-spike latency per unit (after 40 ms), 200 if silent
has = Xw > 0; lat = torch.where(has.any(-1), has.float().argmax(-1).float(), torch.full((N, U), 200.)); evalF(lat, 'first_spike_latency')
evalF(torch.cat([lat, Xw.reshape(N, U, 8, 25).sum(-1).reshape(N, -1)], 1), 'latency+counts_25ms')
# co-firing: coincidences within +-2 ms for every unit pair, summed over the window; and 25-ms count products
B5 = (Xw.reshape(N, U, 40, 5).sum(-1) > 0).float(); iu = torch.triu_indices(U, U, 1)
co = torch.einsum('nut,nvt->nuv', B5, B5)[:, iu[0], iu[1]]; evalF(co, 'cofiring_5ms_pairs')
evalF(torch.cat([co, Xw.reshape(N, U, 8, 25).sum(-1).reshape(N, -1)], 1), 'cofiring+counts_25ms')
c200 = Xw.sum(-1); evalF((c200[:, iu[0]] * c200[:, iu[1]]), 'count_products_pairs')
# ISI / burst features: number of spike pairs within 3 ms and 10 ms in the same unit
def near(k): return sum((Xw[:, :, j:] * Xw[:, :, :200 - j]).sum(-1) for j in range(1, k + 1))
evalF(torch.cat([near(3), near(10), c200], 1), 'bursts+counts')
