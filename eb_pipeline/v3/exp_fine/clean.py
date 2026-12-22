"""Same test as fine.py but every weight (signal variance, noise variance, shrinkage, mean) is estimated WITHOUT the held-out repeat."""
import numpy as np, torch, sys, json
torch.set_num_threads(2); m, s = sys.argv[1], sys.argv[2]
d = np.load(f'/home/user/data/official/train/{m}/session{s}.npz', allow_pickle=False); sp, un, tp, tg = d['spike_samples'], d['unit_index'], d['trial_ptr'], d['target']
N, U = len(tg), int(un.max()) + 1; tr = np.repeat(np.arange(N), np.diff(tp)); ms = np.minimum(sp.astype(np.int64) // 30, 249)
X = torch.zeros(N, U, 250, dtype=torch.uint8); X.index_put_((torch.tensor(tr), torch.tensor(un.astype(np.int64)), torch.tensor(ms)), torch.ones(len(tr), dtype=torch.uint8), accumulate=True)
X = X[torch.tensor(np.lexsort((np.arange(N), tg)))][:, :, 40:240].float(); ar = torch.arange(2748)
for b in (200, 25, 5, 2, 1):
    F = X.reshape(N, U, 200 // b, b).sum(-1).reshape(2748, 4, -1); t1 = t10 = 0
    for r in range(4):
        A = F[:, [i for i in range(4) if i != r]]; mu = A.mean((0, 1)); A = A - mu; x = F[:, r] - mu; gm = A.mean(1)
        nv = ((A - gm[:, None]) ** 2).sum((0, 1)) / (2748 * 2); sv = (gm.var(0, unbiased=True) - nv / 3).clamp_min(0)
        T = gm * (sv / (sv + nv / 3 + 1e-12)); w = torch.where(nv > 1e-9, 1 / nv.clamp_min(1e-9), torch.zeros_like(nv))
        S = 2 * (x * w) @ T.T - ((T ** 2) * w).sum(1)[None]; rank = (S > S[ar, ar][:, None]).sum(1); t1 += (rank == 0).float().mean().item() / 4; t10 += (rank < 10).float().mean().item() / 4
    print(json.dumps(dict(mouse=m, session=s, bin_ms=b, top1=round(t1, 4), top10=round(t10, 4))), flush=True)
