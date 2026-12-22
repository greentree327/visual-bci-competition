"""Is the fine-timing gain a stable neural code? Templates from another session (4 trials), test on this session's single trials. Plus trial-order adjacency of repeats."""
import numpy as np, torch, sys, json
torch.set_num_threads(2); m, sa, sb = sys.argv[1:4]; ar = torch.arange(2748)
def load(s):
    d = np.load(f'/home/user/data/official/train/{m}/session{s}.npz', allow_pickle=False); sp, un, tp, tg = d['spike_samples'], d['unit_index'], d['trial_ptr'], d['target']
    N, U = len(tg), int(un.max()) + 1; tr = np.repeat(np.arange(N), np.diff(tp)); ms = np.minimum(sp.astype(np.int64) // 30, 249)
    X = torch.zeros(N, U, 250, dtype=torch.uint8); X.index_put_((torch.tensor(tr), torch.tensor(un.astype(np.int64)), torch.tensor(ms)), torch.ones(len(tr), dtype=torch.uint8), accumulate=True)
    o = np.lexsort((np.arange(N), tg)); pos = np.argsort(o).reshape(-1)  # position of trial in file
    filepos = o.reshape(2748, 4); gap = np.abs(np.diff(np.sort(filepos, 1), axis=1))
    print(m, 'session', s, 'file-order gap between repeats of a glyph: median %d, frac adjacent(<=5) %.3f, frac < 100: %.3f' % (np.median(gap), (gap <= 5).mean(), (gap < 100).mean()), flush=True)
    return X[torch.tensor(o)][:, :, 40:240].float()
A, B = load(sa), load(sb)
for b in (200, 25, 5, 2, 1):
    f = lambda X: X.reshape(X.shape[0], X.shape[1], 200 // b, b).sum(-1).reshape(2748, 4, -1)
    FA, FB = f(A), f(B); FA = FA - FA.mean((0, 1)); FB = FB - FB.mean((0, 1))
    gm = FB.mean(1); nv = ((FA - FA.mean(1, keepdim=True)) ** 2).sum((0, 1)) / (2748 * 3); nvb = ((FB - gm[:, None]) ** 2).sum((0, 1)) / (2748 * 3); sv = (gm.var(0, unbiased=True) - nvb / 4).clamp_min(0)
    T = gm * (sv / (sv + nvb / 4 + 1e-12)); w = torch.where(nv > 1e-9, 1 / nv.clamp_min(1e-9), torch.zeros_like(nv)); t1 = t10 = 0
    for r in range(4):
        S = 2 * (FA[:, r] * w) @ T.T - ((T ** 2) * w).sum(1)[None]; rank = (S > S[ar, ar][:, None]).sum(1); t1 += (rank == 0).float().mean().item() / 4; t10 += (rank < 10).float().mean().item() / 4
    print(json.dumps(dict(mouse=m, test=sa, templates=sb, bin_ms=b, top1=round(t1, 4), top10=round(t10, 4))), flush=True)
