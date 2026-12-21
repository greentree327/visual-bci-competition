# verifier: independent held-out-session (session 4) scoring of s4blind templates; fresh row shuffle; wrong-truth control; label-free grid check
import sys, os; os.environ['NT'] = '1'; sys.path.insert(0, '/home/user/work/exp_enc3')
import numpy as np, torch; torch.set_num_threads(1)
O = '/home/user/work/cache/'; D3 = '/home/user/work/exp_enc3/'; E5 = [8, 16, 25, 33, 42, 50]
def b5(X):
    Xf = X.astype(np.float32); return np.sqrt(np.stack([Xf[..., a:b].sum(-1) for a, b in zip(E5[:-1], E5[1:])], -1) + 0.375).reshape(*X.shape[:-2], -1)
def sink(LL, it=30):
    a = LL.double()
    for _ in range(it): a = a - torch.logsumexp(a, 1, keepdim=True); a = a - torch.logsumexp(a, 0, keepdim=True)
    return a
def whit(C, n, h):
    Sg = torch.tensor((0.5 * C + 0.5 * np.diag(np.diag(C))) / n + np.diag(h)); ev, V = torch.linalg.eigh(Sg); return ((V / ev.sqrt()) @ V.T).float()
def LLf(T, x, Lw):
    T = torch.as_tensor(np.asarray(T, np.float32)); t = (T - T.mean(0)) @ Lw; xw = x @ Lw; return xw @ t.T - 0.5 * (t ** 2).sum(1)[None]
def ml(LL, x, Lw): return float(torch.logsumexp(LL - 0.5 * ((x @ Lw) ** 2).sum(1)[:, None], 1).mean())
for m in ['mice1', 'mice2']:
    d = np.load(O + f'train_{m}_4.npz'); o = np.argsort(d['y'], kind='stable'); F = b5(d['X'][o]).reshape(2748, 4, -1)
    F = (F - F.mean((0, 1))) / (F.std((0, 1)) + 1e-6); perm = np.random.default_rng(77).permutation(2748); F = F[perm]; wrong = np.random.default_rng(78).permutation(2748)
    N, R, D = F.shape; r = (F - F.mean(1, keepdims=True)).reshape(-1, D).astype(np.float64); C = r.T @ r / (N * (R - 1)); x = torch.tensor(F.mean(1)); pt = torch.tensor(perm)
    f = np.load(D3 + f's4blind_{m}.npz'); fit = f['b5_fit']; g = f['b5_shift']; print(m, 'models', f['models'], 'delta_fit', f['delta_fit'].tolist(), 'active', f['active_sessions'].tolist())
    def acc(LL, tr=pt): return float((LL.argmax(1) == tr).float().mean())
    def rep(T, Lw): LL = LLf(T, x, Lw); return f'top1 {acc(LL):.3f} sinkhorn-argmax {acc(sink(LL)):.3f} wrong-truth {acc(LL, torch.tensor(wrong)):.4f}', LL
    # stream's noise model (h from exp_enc2 cf residuals of sessions 1-3) vs my constant-h variants and a diagonal model
    sys.path.insert(0, '/home/user/work/exp_enc'); 
    Zt = np.load(f'/home/user/work/exp_enc/zc/Z_{m}_b5.npy'); cfp = np.load(f'/home/user/work/exp_enc2/pred_{m}.npz')['b5_cnn2_cf']
    h_s = np.maximum(np.mean([((Zt[s].mean(1) - cfp[s]) ** 2).mean(0) - Zt[s].var(1, ddof=1).mean(0) / 4 for s in range(3)], 0), 0.01); del Zt, cfp
    LLs = {}
    for nm, h in [('stream h (cf residual var, s1-3)', h_s), ('h=0.05', np.full(D, .05)), ('h=0.2', np.full(D, .2)), ('h=0.5', np.full(D, .5))]:
        s_, LLs[nm] = rep(fit[4], whit(C, 4, h)); print(f'  {m} shared readout at delta_fit, full-cov, {nm}: {s_}')
    v = torch.tensor(np.diag(C) / 4 + 0.2, dtype=torch.float32); T = torch.tensor(fit[4]); T = T - T.mean(0); LLd = (x / v) @ T.T - 0.5 * ((T ** 2) / v).sum(1)[None]
    print(f'  {m} shared readout at delta_fit, DIAGONAL noise h=0.2: top1 {acc(LLd):.3f} sinkhorn-argmax {acc(sink(LLd)):.3f}')
    Lw = whit(C, 4, h_s)
    for k in range(4): print(f'  {m} readout of session {k + 1} at delta_fit{" (UNTRAINED)" if k == 3 else ""}: {rep(fit[k], Lw)[0]}')
    print(f'  {m} shared readout at mean transform (grid centre): {rep(g[3, 3, 4], Lw)[0]}')
    # label-free ML over the integer grid (shared readout), all rows and two halves; labelled top-1 shown for reference only
    G = np.zeros((7, 7)); A = np.zeros((7, 7)); Gh = np.zeros((2, 7, 7))
    for i in range(7):
        for j in range(7):
            LL = LLf(g[i, j, 4], x, Lw); G[i, j] = ml(LL, x, Lw); A[i, j] = acc(LL)
            for hf in range(2): Gh[hf, i, j] = ml(LL[hf::2], x[hf::2], Lw)
    bi = np.unravel_index(G.argmax(), G.shape); print(f'  {m} integer grid: label-free ML argmax (dy,dx)=({bi[0] - 3},{bi[1] - 3}) top1 there {A[bi]:.3f}; halves argmax', [tuple(int(v_) - 3 for v_ in np.unravel_index(Gh[hf].argmax(), (7, 7))) for hf in range(2)],
          f'; oracle best-top1 grid point ({np.unravel_index(A.argmax(), A.shape)[0] - 3},{np.unravel_index(A.argmax(), A.shape)[1] - 3}) {A.max():.3f}')
    print('   top1 grid rows dy=-3..3, cols dx=-3..3:\n' + '\n'.join('    ' + ' '.join('%.3f' % v_ for v_ in A[i]) for i in range(7)))
    LLb = LLf(g[bi[0], bi[1], 4], x, Lw); del g
    # same protocol on the exp_enc2 30-epoch session-4-blind model (paired comparison, same rows)
    e = np.load(f'/home/user/work/exp_enc2/s4blind_{m}.npz'); ge = e['b5_shift']; Ge = np.zeros((7, 7)); best = None
    for i in range(7):
        for j in range(7):
            LL = LLf(ge[i, j, 4], x, Lw); Ge[i, j] = ml(LL, x, Lw)
    be = np.unravel_index(Ge.argmax(), Ge.shape); LLe = LLf(ge[be[0], be[1], 4], x, Lw); c3 = LLb.argmax(1) == pt; c2 = LLe.argmax(1) == pt
    n10 = int((c3 & ~c2).sum()); n01 = int((~c3 & c2).sum())
    print(f'  {m} PAIRED, integer-grid ML shift, shared readout: enc3 nos4 (45 ep) top1 {acc(LLb):.3f} sink {acc(sink(LLb)):.3f} at ({bi[0] - 3},{bi[1] - 3}) | exp_enc2 nos4 (30 ep) top1 {acc(LLe):.3f} sink {acc(sink(LLe)):.3f} at ({be[0] - 3},{be[1] - 3}) | discordant enc3-only {n10} enc2-only {n01} z={(n10 - n01) / max(np.sqrt(n10 + n01), 1):.2f}', flush=True)
