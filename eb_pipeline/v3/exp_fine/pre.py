"""Pre-onset denoising test. Hold out one repeat; templates from the other 3; everything (regression, covariance, shrinkage) fitted without the held-out repeat.
Features: per-unit counts in 40-240 ms (one count, or 25-ms bins). Covariate: per-unit counts in 0-40 ms.
raw = full-covariance matching on features; reg = regress the covariate out of every feature first; diag = no covariance (to show what the covariance already does)."""
import numpy as np, torch, sys, json
torch.set_num_threads(2); m, s = sys.argv[1], sys.argv[2]; T64 = torch.float64
d = np.load(f'/home/user/data/official/train/{m}/session{s}.npz', allow_pickle=False); sp, un, tp, tg = d['spike_samples'], d['unit_index'], d['trial_ptr'], d['target']
N, U = len(tg), int(un.max()) + 1; tr = np.repeat(np.arange(N), np.diff(tp)); ms = np.minimum(sp.astype(np.int64) // 30, 249)
X = torch.zeros(N, U, 250, dtype=torch.uint8); X.index_put_((torch.tensor(tr), torch.tensor(un.astype(np.int64)), torch.tensor(ms)), torch.ones(len(tr), dtype=torch.uint8), accumulate=True)
X = X[torch.tensor(np.lexsort((np.arange(N), tg)))].double(); ar = torch.arange(2748)
Z = torch.sqrt(X[:, :, :40].sum(-1)).reshape(2748, 4, U)
def ident(A, x, full):
    mu = A.mean((0, 1)); A = A - mu; x = x - mu; gm = A.mean(1); R = (A - gm[:, None]).reshape(-1, A.shape[-1]); S = R.T @ R / (2748 * 2)
    if full: S = 0.9 * S + 0.1 * torch.diag(torch.diag(S)); e, V = torch.linalg.eigh(S); W = (V / e.clamp_min(1e-8).sqrt())
    else: W = torch.diag(1 / torch.diag(S).clamp_min(1e-8).sqrt())
    g = gm @ W; xw = x @ W; sv = (g.var(0, unbiased=True) - 1 / 3).clamp_min(0); Tm = g * (sv / (sv + 1 / 3))
    Sc = 2 * xw @ Tm.T - (Tm ** 2).sum(1)[None]; rank = (Sc > Sc[ar, ar][:, None]).sum(1)
    return (rank == 0).double().mean().item(), (rank < 10).double().mean().item(), rank.double().median().item()
for name, F in (('count_40-240', torch.sqrt(X[:, :, 40:240].sum(-1))), ('bins25_40-240', torch.sqrt(X[:, :, 40:240].reshape(N, U, 8, 25).sum(-1)).reshape(N, -1))):
    F = F.reshape(2748, 4, -1); res = {k: np.zeros(3) for k in ('diag_raw', 'diag_reg', 'full_raw', 'full_reg', 'full_reg_pop')}; rr = []; vr = []
    for r in range(4):
        tr_ = [i for i in range(4) if i != r]; A, x, Za, zx = F[:, tr_], F[:, r], Z[:, tr_], Z[:, r]
        zmu = Za.mean((0, 1)); Zr = (Za - zmu).reshape(-1, U); Rr = (A - A.mean(1, keepdim=True)).reshape(-1, A.shape[-1])     # noise residuals of training repeats
        B = torch.linalg.solve(Zr.T @ Zr + 50 * torch.eye(U, dtype=T64), Zr.T @ Rr)                                      # ridge: all units' baseline -> each feature
        pz = Zr.sum(1, keepdim=True); b1 = (pz * Rr).sum(0) / (pz ** 2).sum()                                             # population baseline only
        if name == 'count_40-240': rr.append(float(np.mean([np.corrcoef(Zr[:, u], Rr[:, u])[0, 1] for u in range(U)]))); 
        vr.append(float(1 - ((Rr - Zr @ B) ** 2).sum() / (Rr ** 2).sum()))
        Areg = A - ((Za - zmu).reshape(-1, U) @ B).reshape(A.shape); xreg = x - (zx - zmu) @ B
        Apop = A - ((Za - zmu).sum(-1, keepdim=True) * b1); xpop = x - (zx - zmu).sum(-1, keepdim=True) * b1
        for k, (a_, x_, f) in dict(diag_raw=(A, x, 0), diag_reg=(Areg, xreg, 0), full_raw=(A, x, 1), full_reg=(Areg, xreg, 1), full_reg_pop=(Apop, xpop, 1)).items(): res[k] += np.array(ident(a_, x_, f)) / 4
    print(json.dumps(dict(mouse=m, session=s, feat=name, same_unit_pre_post_noise_r=round(float(np.mean(rr)), 4) if rr else None, noise_var_explained_by_pre=round(float(np.mean(vr)), 4), **{k: [round(v[0], 4), round(v[1], 4), v[2]] for k, v in res.items()})), flush=True)
