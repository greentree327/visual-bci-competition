"""Do test trials share exact (unit, sample) spikes with any training trial or with each other beyond chance?"""
import numpy as np, scipy.sparse as S
P = '/home/user/data/official/'
def mat(f):
    d = np.load(f, allow_pickle=False); sp, un, tp = d['spike_samples'].astype(np.int64), d['unit_index'].astype(np.int64), d['trial_ptr']; N = len(tp) - 1
    M = S.csr_matrix((np.ones(len(sp), np.float32), (np.repeat(np.arange(N), np.diff(tp)), un * 7500 + sp)), shape=(N, 140 * 7500)); M.data[:] = 1; return M
for m in ('mice1', 'mice2'):
    A = mat(f'{P}train/{m}/session1.npz'); na = np.asarray(A.sum(1)).ravel()
    for t, f in (('task3', 'session1'), ('task1', 'session1'), ('task2', 'session5')):
        B = mat(f'{P}test/{t}/{m}/{f}.npz')[:800]; nb = np.asarray(B.sum(1)).ravel(); C = (B @ A.T).toarray(); exp = np.outer(nb, na) / (A.shape[1] * 0 + (A.sum(0) > 0).sum() if False else (int(A.indices.max() // 7500) + 1) * 7500)
        D = (B @ B.T).toarray(); np.fill_diagonal(D, 0)
        print(m, t, 'vs train s1: shared spikes mean %.3f (chance %.3f) max %d | best-match share of own spikes: max %.3f | test-vs-test max shared %d' % (C.mean(), exp.mean(), C.max(), (C.max(1) / nb).max(), D.max()), flush=True)
