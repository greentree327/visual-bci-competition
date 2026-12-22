"""Exact spike-time coincidence between trials: do repeats of the same glyph share spikes at sample precision?"""
import numpy as np, scipy.sparse as sp_, sys
m, s = sys.argv[1], sys.argv[2]
d = np.load(f'/home/user/data/official/train/{m}/session{s}.npz', allow_pickle=False)
sp, un, tp, tg = d['spike_samples'].astype(np.int64), d['unit_index'].astype(np.int64), d['trial_ptr'], d['target']
N = len(tg); U = un.max() + 1; tr = np.repeat(np.arange(N), np.diff(tp)); rng = np.random.default_rng(0); q = rng.choice(N, 1500, replace=False)
for w in (1, 3, 10, 30, 150, 750):          # bin width in samples (30 kHz): 0.033, 0.1, 0.33, 1, 5, 25 ms
    for lo, hi, nm in ((0, 7500, 'all'), (1200, 7500, '40-250ms')):
        k = (sp >= lo) & (sp < hi); col = un[k] * (7500 // w + 1) + sp[k] // w
        M = sp_.csr_matrix((np.ones(k.sum(), np.float32), (tr[k], col)), shape=(N, U * (7500 // w + 1))); M.data[:] = 1
        n = np.asarray(M.sum(1)).ravel(); C = (M[q] @ M.T).toarray(); C = C / np.sqrt(np.outer(n[q], n) + 1e-9)   # cosine of binary patterns
        C[np.arange(len(q)), q] = -1; same = tg[q][:, None] == tg[None]; same[np.arange(len(q)), q] = False
        top1 = (tg[C.argmax(1)] == tg[q]).mean(); ms_, md = C[same].mean(), C[~same & (C >= 0)].mean()
        print(f'{m} s{s} bin {w/30:7.3f} ms {nm:9s} same-glyph cos {ms_:.5f} other {md:.5f} ratio {ms_/md:.3f} | nearest-trial top1 {top1:.4f} (chance {3/N:.4f})', flush=True)
