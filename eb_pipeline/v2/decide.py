"""Decision rule: log-likelihood matrix + glyph bank -> one crisp glyph index per sample.

    from decide import decide
    out = decide(LL, glyphs, mode='mbr_hung', T=1.5)     # LL [n_samples, n_candidates]; out['assign'], out['maxp']

modes
  'hung'      one-to-one Hungarian on LL
  'argmax'    argmax of the Sinkhorn posterior of LL/T                         (submitted rule for Task 2)
  'mbr'       argmax_j sum_i P[r,i] U[j,i]  (unconstrained minimum Bayes risk; unstable, not used)
  'mbr_hung'  Hungarian on the expected-utility matrix EU = P U^T              (submitted rule for Task 3)
P = Sinkhorn posterior of LL / T (every candidate used once when square); U = ocf_utility.build_utility(glyphs).
Gray (non-binary) hedged outputs were tested with the official scorer and never beat crisp glyphs at our posterior
quality, so they are not implemented here.
"""
import numpy as np, torch
from scipy.optimize import linear_sum_assignment
import ocf_utility


def sinkhorn_posterior(LL, T=1.5, iters=80):
    L = torch.tensor(np.asarray(LL, dtype=np.float64) / T); n, m = L.shape
    u = torch.zeros(n, 1, dtype=torch.float64); v = torch.zeros(1, m, dtype=torch.float64); lc = np.log(n / m)
    for _ in range(iters):
        u = -torch.logsumexp(L + v, 1, keepdim=True)
        v = lc - torch.logsumexp(L + u, 0, keepdim=True)
    u = -torch.logsumexp(L + v, 1, keepdim=True)
    return torch.exp(L + u + v).numpy()


def decide(LL, glyphs, mode="mbr_hung", T=1.5, U=None, U_cache=None):
    n, m = LL.shape; out = {}
    if mode == "hung":
        a = np.full(n, -1); r, c = linear_sum_assignment(-np.asarray(LL, dtype=np.float64)); a[r] = c
        return dict(assign=a)
    P = sinkhorn_posterior(LL, T); out["maxp"] = P.max(1)
    if mode == "argmax": return dict(assign=P.argmax(1), **out)
    if U is None: U = ocf_utility.build_utility(glyphs, cache=U_cache)
    EU = P.astype(np.float32) @ np.asarray(U, dtype=np.float32).T; out["EU"] = EU.max(1)
    if mode == "mbr": a = EU.argmax(1)
    else:
        a = np.full(n, -1); r, c = linear_sum_assignment(-EU.astype(np.float64)); a[r] = c
    return dict(assign=a, **out)
