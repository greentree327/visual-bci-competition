"""Sub-millisecond check: Poisson template matching with sparse features at bin widths down to one sample (1/30 ms).
Hold out one repeat; template = counts of the other 3 repeats; rate = (c + a*p)/(3+a), p = session base rate of the feature."""
import numpy as np, scipy.sparse as S, sys, json
m, s = sys.argv[1], sys.argv[2]; alphas = (0.3, 1.0, 3.0)
d = np.load(f'/home/user/data/official/train/{m}/session{s}.npz', allow_pickle=False)
sp, un, tp, tg = d['spike_samples'].astype(np.int64), d['unit_index'].astype(np.int64), d['trial_ptr'], d['target']
N = len(tg); U = un.max() + 1; tr = np.repeat(np.arange(N), np.diff(tp)); o = np.lexsort((np.arange(N), tg)); newpos = np.empty(N, int); newpos[o] = np.arange(N); row = newpos[tr]
k = (sp >= 1200) & (sp < 7200); ar = np.arange(2748)
for w in (750, 150, 60, 30, 15, 6, 3, 1):
    nb = 6000 // w; col = un[k] * nb + (sp[k] - 1200) // w; D = U * nb
    M = S.csr_matrix((np.ones(k.sum(), np.float32), (row[k], col)), shape=(N, D)); M.sum_duplicates()
    p = np.asarray(M.sum(0)).ravel() / N; res = {}
    for a in alphas:
        t1 = t10 = 0
        for r in range(4):
            X = M[r::4]; C = sum(M[j::4] for j in range(4) if j != r).tocsr(); C.sum_duplicates()
            L = C.copy(); L.data = np.log1p(C.data / (a * p[C.indices] + 1e-12))
            Sc = (X @ L.T).toarray() - (np.asarray(C.sum(1)).ravel()[None] / (3 + a))
            rank = (Sc > Sc[ar, ar][:, None]).sum(1); t1 += (rank == 0).mean() / 4; t10 += (rank < 10).mean() / 4
        res[a] = (round(float(t1), 4), round(float(t10), 4))
    print(json.dumps(dict(mouse=m, session=s, bin_ms=round(w / 30, 3), dim=int(D), top1_top10_by_alpha=res)), flush=True)
