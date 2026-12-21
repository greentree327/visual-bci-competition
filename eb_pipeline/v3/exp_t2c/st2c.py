"""Leave-one-trial-out self-training of a target-session map (regression calibration on Sinkhorn soft assignments).
Every regression target is a single held-out trial; its soft assignment comes from the OTHER 3 trials of the row."""
from lib2c import *
def self_train(d, T0, hv, A=None, B=None, G=None, rounds=6, temp=2.0, gk=0.05, lamA=30.0, lamB=3000.0, lamG=5e5, nb=NBIN, truth=None, verbose=1, tag="", sk_it=30, gain=True, oracle=None, fit_rows=None):
    """T0 [N,D] start template; A [K,N,D] template-like regressors (one coefficient per unit and regressor);
    B [N,U,Kb] per-unit features (coefficients per unit x bin); G [N,Kg] global features (coefficients per feature dim).
    returns LL (final, all 4 trials), Tt, history of top-1 (if truth)"""
    xt = d["xt"]; N, R, D = xt.shape; x = xt.mean(1); U = D // nb; L4 = whitener(d["C"], hv, 4); L3 = whitener(d["C"], hv, 3)
    T = T0 - T0.mean(0); Tt = T.copy(); hist = []
    if A is not None: A = A - A.mean(1, keepdims=True); K = len(A)
    if B is not None: B = (B - B.mean(0)).astype(np.float32); Kb = B.shape[2]; Bf = torch.tensor(B.reshape(N, -1))
    if G is not None: G = G - G.mean(0)
    for it in range(rounds + 1):
        LL = loglik(x, Tt, L4, center=False)
        if truth is not None:
            hist.append(float((LL.argmax(1) == truth).mean()))
            if verbose: log(f"   {tag} round {it}: top1 {hist[-1]:.4f}")
        if it == rounds: break
        Tb, Y, Ab, Bb, Gb = [], [], [], [], []
        for i in range(R):
            oth = [j for j in range(R) if j != i]
            if oracle is None: P = sinkhorn(loglik(xt[:, oth].mean(1), Tt, L3, center=False), temp, it=sk_it)
            else: P = np.zeros((N, N)); P[np.arange(N), oracle] = 1.0     # DIAGNOSTIC ONLY: true labels as assignments
            Tb.append(P @ T); Y.append(xt[:, i])
            if A is not None: Ab.append(np.stack([P @ a for a in A]))
            if B is not None: Bb.append((torch.tensor(P, dtype=torch.float32) @ Bf).numpy().reshape(N, U, Kb))
            if G is not None: Gb.append(P @ G)
        if fit_rows is not None:      # regressions use only these rows (honest oracle: evaluate on the other rows)
            Tb = [v[fit_rows] for v in Tb]; Y = [v[fit_rows] for v in Y]; Ab = [v[:, fit_rows] for v in Ab]; Bb = [v[fit_rows] for v in Bb]; Gb = [v[fit_rows] for v in Gb]
        Tb, Y = np.concatenate(Tb), np.concatenate(Y); tc = Tb - Tb.mean(0); yc = Y - Y.mean(0)
        if gain:
            den = (tc ** 2).reshape(len(tc), U, nb).sum((0, 2)); kap = gk * len(tc) * (T ** 2).mean(0).reshape(U, nb).sum(1)
            a = np.repeat(np.clip(((tc * yc).reshape(len(tc), U, nb).sum((0, 2)) + kap) / (den + kap + 1e-9), 0, 3), nb)
        else: a = np.ones(D)
        b = Y.mean(0) - a * Tb.mean(0); new = b + a * T; r = Y - b - a * Tb
        if A is not None:
            Ab = np.concatenate(Ab, 1); cs = np.zeros((U, K))
            for u in range(U):
                sl = slice(u * nb, (u + 1) * nb); Xr = Ab[:, :, sl].reshape(K, -1).T; c = np.linalg.solve(Xr.T @ Xr + lamA * np.eye(K), Xr.T @ r[:, sl].reshape(-1)); cs[u] = c
                r[:, sl] -= np.tensordot(c, Ab[:, :, sl], 1); new[:, sl] += np.tensordot(c, A[:, :, sl], 1)
            if verbose > 1 or (verbose and it == rounds - 1): log(f"      {tag} A-weights median over units {np.round(np.median(cs, 0), 3).tolist()} mean|c| {np.round(np.abs(cs).mean(0), 3).tolist()}")
        if B is not None:
            Bb = np.concatenate(Bb, 0)
            for u in range(U):
                sl = slice(u * nb, (u + 1) * nb); Xr = Bb[:, u].astype(np.float64); W = np.linalg.solve(Xr.T @ Xr + lamB * np.eye(Kb), Xr.T @ r[:, sl])
                r[:, sl] -= Xr @ W; new[:, sl] += B[:, u].astype(np.float64) @ W
        if G is not None:
            Gb = np.concatenate(Gb); W = np.linalg.solve(Gb.T @ Gb + lamG * np.eye(G.shape[1]), Gb.T @ r); new = new + G @ W
        Tt = new
    return LL, Tt, hist

def self_train2(d, T0, hv, B=None, G=None, rounds=6, temp=2.0, gk=0.05, lamB=3000.0, lamG=5e5, nb=NBIN, truth=None, verbose=1, tag="", sk_it=30, xfit=0, seed=0):
    """as self_train (gain/bias + per-unit pooled-channel slot B + global ridge delta G), plus ROW CROSS-FITTING (xfit=K>1): the rows are
    split into K folds; the map that scores (and soft-assigns) the rows of fold f is fitted on the other folds' rows only, so no row is
    ever compared with a template that its own trials helped to fit (removes the self-confirmation bias of transductive fitting)."""
    xt = d["xt"]; N, R, D = xt.shape; x = xt.mean(1); U = D // nb; L4 = whitener(d["C"], hv, 4); L3 = whitener(d["C"], hv, 3)
    T = T0 - T0.mean(0); hist = []; K = max(xfit, 1); fold = np.random.default_rng(seed).permutation(N) % K; Tts = [T.copy() for _ in range(K)]
    if B is not None: B = (B - B.mean(0)).astype(np.float32); Kb = B.shape[2]; Bf = torch.tensor(B.reshape(N, -1))
    if G is not None: G = G - G.mean(0)
    def score(xx, L):
        LL = np.zeros((N, N))
        for f in range(K): LL[fold == f] = loglik(xx[fold == f], Tts[f], L, center=False)
        return LL
    for it in range(rounds + 1):
        LL = score(x, L4)
        if truth is not None:
            hist.append(float((LL.argmax(1) == truth).mean()))
            if verbose: log(f"   {tag} round {it}: top1 {hist[-1]:.4f}")
        if it == rounds: break
        Tb, Y, Bb, Gb = [], [], [], []
        for i in range(R):
            oth = [j for j in range(R) if j != i]; P = sinkhorn(score(xt[:, oth].mean(1), L3), temp, it=sk_it)
            Tb.append(P @ T); Y.append(xt[:, i])
            if B is not None: Bb.append((torch.tensor(P, dtype=torch.float32) @ Bf).numpy().reshape(N, U, Kb))
            if G is not None: Gb.append(P @ G)
        for f in range(K):
            rows = np.flatnonzero(fold != f) if K > 1 else np.arange(N); cat = lambda v: np.concatenate([q[rows] for q in v])
            tb, y = cat(Tb), cat(Y); tc = tb - tb.mean(0); yc = y - y.mean(0)
            den = (tc ** 2).reshape(len(tc), U, nb).sum((0, 2)); kap = gk * len(tc) * (T ** 2).mean(0).reshape(U, nb).sum(1)
            a = np.repeat(np.clip(((tc * yc).reshape(len(tc), U, nb).sum((0, 2)) + kap) / (den + kap + 1e-9), 0, 3), nb)
            b = y.mean(0) - a * tb.mean(0); new = b + a * T; r = y - b - a * tb
            if B is not None:
                bb = cat(Bb)
                for u in range(U):
                    sl = slice(u * nb, (u + 1) * nb); Xr = bb[:, u].astype(np.float64); W = np.linalg.solve(Xr.T @ Xr + lamB * np.eye(Kb), Xr.T @ r[:, sl])
                    r[:, sl] -= Xr @ W; new[:, sl] += B[:, u].astype(np.float64) @ W
            if G is not None:
                gb = cat(Gb); W = np.linalg.solve(gb.T @ gb + lamG * np.eye(G.shape[1]), gb.T @ r); new = new + G @ W
            Tts[f] = new
    return LL, Tts, hist
