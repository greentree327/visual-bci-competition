# verifier: independent recomputation of the held-out-repeat-3 FEV (own feature/z-score code from the raw cache), controls, identification
import numpy as np, torch; torch.set_num_threads(1)
O = '/home/user/work/cache/'; D3 = '/home/user/work/exp_enc3/'; E5 = [8, 16, 25, 33, 42, 50]
def b5(X):
    Xf = X.astype(np.float32); return np.sqrt(np.stack([Xf[..., a:b].sum(-1) for a, b in zip(E5[:-1], E5[1:])], -1) + 0.375).reshape(*X.shape[:-2], -1)
rng = np.random.default_rng(11)
for m in ['mice1', 'mice2']:
    Z = []
    for s in range(1, 5):
        d = np.load(O + f'train_{m}_{s}.npz'); y = d['y']; o = np.argsort(y, kind='stable'); assert (np.bincount(y, minlength=2748) == 4).all()
        F = b5(d['X'][o]).reshape(2748, 4, -1); Z.append((F - F.mean((0, 1))) / (F.std((0, 1)) + 1e-6))
        if s == 1: print(m, 'trial order: positions in the cache file of repeats 0..3 of first 3 chars', np.flatnonzero(np.isin(y, [0])), np.flatnonzero(y == 1), np.flatnonzero(y == 2), '| is repeat index == position block?', [float(np.mean(o.reshape(2748, 4)[:, r])) for r in range(4)])
    Z = np.stack(Z); Zf = np.load(f'/home/user/work/exp_enc/zc/Z_{m}_b5.npy'); print(m, 'my z vs exp_enc Z file max diff', float(np.abs(Z - Zf).max()))
    P = {'cnn2_cf (exp_enc2)': np.load(f'/home/user/work/exp_enc2/pred_{m}.npz')['b5_cnn2_cf'], 'rep3_a48_s0': np.load(D3 + 'raw/rep3_a48_s0.npz')[f'{m}_b5_in'],
         'rep3_b64_s0': np.load(D3 + 'raw/rep3_b64_s0.npz')[f'{m}_b5_in'], 'rep3blind file': np.load(D3 + f'rep3blind_{m}.npz')['b5_in'],
         'in_ file (5 all-rep models: LEAKY here)': np.load(D3 + f'in_{m}.npz')['b5_in'], 'mean of the 3 kept repeats': Z[:, :, :3].mean(2)}
    nv1 = np.stack([Z[s].var(1, ddof=1).mean(0) for s in range(4)]); sv = np.stack([(Z[s].mean(1).var(0) - nv1[s] / 4).sum() for s in range(4)])
    def hf(p, r=3, perm=None):
        return [1 - ((((p[s] if perm is None else p[s][perm]) - Z[s][:, r]) ** 2).mean(0) - nv1[s]).sum() / sv[s] for s in range(4)]
    pm = rng.permutation(2748)
    for k, p in P.items():
        f = hf(p); c = hf(p, perm=pm); print(f' {m} FEV on held-out repeat 3 | {k}: mean {np.mean(f):.3f} [' + ' '.join('%.3f' % v for v in f) + f'] | wrong-truth (chars permuted) mean {np.mean(c):.3f}')
    # asymmetry: FEV-style score against each single repeat r. A model that never saw repeat 3 must fit repeats 0-2 better than 3; all-repeat models fit all 4 alike
    for k in ['rep3blind file', 'in_ file (5 all-rep models: LEAKY here)', 'cnn2_cf (exp_enc2)']:
        print(f' {m} single-repeat FEV by repeat r=0..3 (mean over sessions) | {k}: ' + ' '.join('%.3f' % np.mean(hf(P[k], r)) for r in range(4)))
    print(f' {m} per-session single-repeat FEV by repeat, cnn2_cf: ' + ' | '.join('s%d ' % (s + 1) + ' '.join('%.2f' % hf(P['cnn2_cf (exp_enc2)'], r)[s] for r in range(4)) for s in range(4)))
    # paired per-char difference rep3blind - cf (sum over features of squared error difference / sv), SE over chars
    for s in range(4):
        dch = (((P['cnn2_cf (exp_enc2)'][s] - Z[s][:, 3]) ** 2).sum(1) - ((P['rep3blind file'][s] - Z[s][:, 3]) ** 2).sum(1)) / sv[s]
        print(f'   {m} s{s + 1} paired FEV gain rep3blind - cf: {dch.mean():+.4f} +- {dch.std() / np.sqrt(2748):.4f} (SE over chars)')
    # 2748-way identification of the single held-out trial (repeat 3). diag noise from the 3 kept repeats only. T = a*mean3 + (1-a)*prior
    print(f' {m} 2748-way top-1 of the held-out single trial (repeat 3), template = a*mean(kept 3) + (1-a)*prior; cols a=0, .25, .5, .75 ; (a=1: no prior)')
    for s in range(4):
        v = torch.tensor(Z[s][:, :3].var(1, ddof=1).mean(0)); x = torch.tensor(Z[s][:, 3]); m3 = torch.tensor(Z[s][:, :3].mean(1)); res = {}
        def top1(T, perm=None):
            LL = (x / v) @ T.T - 0.5 * ((T ** 2) / v).sum(1)[None]; tr = torch.arange(2748) if perm is None else torch.tensor(perm)
            return float((LL.argmax(1) == tr).float().mean())
        line = f'   s{s + 1}: no prior {top1(m3):.3f}'
        for k in ['cnn2_cf (exp_enc2)', 'rep3blind file', 'in_ file (5 all-rep models: LEAKY here)']:
            pr = torch.tensor(P[k][s]); line += f' | {k.split(" ")[0]}: ' + ' '.join('%.3f' % top1(a * m3 + (1 - a) * pr) for a in (0, .25, .5, .75))
        pr = torch.tensor(P['rep3blind file'][s]); line += f' | wrong-truth ctl (rep3blind a=.5): {top1(.5 * m3 + .5 * pr, pm):.4f}'
        print(line, flush=True)
