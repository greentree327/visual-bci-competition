# verifier: label-free checks on REAL session 5 (no release data): integer-grid ML argmax (+row halves), split-half decoding agreement,
# calibrated against the same statistic on the FAKE session 5 (train session 4, labels known, session-4-blind model)
import sys, os, numpy as np, torch; torch.set_num_threads(1)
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
    Zt = np.load(f'/home/user/work/exp_enc/zc/Z_{m}_b5.npy'); cfp = np.load(f'/home/user/work/exp_enc2/pred_{m}.npz')['b5_cnn2_cf']
    hs = [np.maximum(((Zt[s].mean(1) - cfp[s]) ** 2).mean(0) - Zt[s].var(1, ddof=1).mean(0) / 4, 0) for s in range(4)]; del Zt, cfp
    cal = []
    for tgt in ['fake', 'real']:
        if tgt == 'fake':
            d = np.load(O + f'train_{m}_4.npz'); o = np.argsort(d['y'], kind='stable'); F = b5(d['X'][o]).reshape(2748, 4, -1); perm = np.random.default_rng(91).permutation(2748); F = F[perm]
            f = np.load(D3 + f's4blind_{m}.npz'); h = np.maximum(np.mean(hs[:3], 0), .01)
        else:
            d = np.load(O + f't2_{m}_5.npz'); F = b5(d['X']); perm = None; f = np.load(D3 + f's5in_{m}.npz'); h = np.maximum(np.mean(hs, 0), .01); print(m, 't2 X', d['X'].shape, 'keys', d.files)
        F = (F - F.mean((0, 1))) / (F.std((0, 1)) + 1e-6); N, R, D = F.shape; r = (F - F.mean(1, keepdims=True)).reshape(-1, D).astype(np.float64); C = r.T @ r / (N * (R - 1))
        Lw4 = whit(C, 4, h); Lw2 = whit(C, 2, h); x4 = torch.tensor(F.mean(1)); xa = torch.tensor(F[:, :2].mean(1)); xb = torch.tensor(F[:, 2:].mean(1)); g = f['b5_shift']
        def stats(T):
            LL4 = LLf(T, x4, Lw4); A = LLf(T, xa, Lw2); B = LLf(T, xb, Lw2); a = A.argmax(1); b = B.argmax(1); sa = sink(A).argmax(1); sb = sink(B).argmax(1); r_ = dict(agree=float((a == b).float().mean()), agree_s=float((sa == sb).float().mean()))
            if perm is not None:
                pt = torch.tensor(perm); r_.update(acc4=float((LL4.argmax(1) == pt).float().mean()), acc4_s=float((sink(LL4).argmax(1) == pt).float().mean()), acc2=float(((a == pt).float().mean() + (b == pt).float().mean()) / 2))
            return r_, LL4
        G = np.zeros((7, 7)); Gh = np.zeros((2, 7, 7))
        for i in range(7):
            for j in range(7):
                r_, LL4 = stats(g[i, j, 4]); G[i, j] = ml(LL4, x4, Lw4)
                for hf in range(2): Gh[hf, i, j] = ml(LL4[hf::2], x4[hf::2], Lw4)
                if tgt == 'fake': cal.append((r_['agree'], r_['acc4'], r_['agree_s'], r_['acc4_s']))
        bi = np.unravel_index(G.argmax(), G.shape); print(f' {m} {tgt}: delta_fit {f["delta_fit"].tolist()} | integer-grid label-free ML argmax (dy,dx)=({bi[0] - 3},{bi[1] - 3}); row halves', [tuple(int(v) - 3 for v in np.unravel_index(Gh[hf].argmax(), (7, 7))) for hf in range(2)])
        ca = np.array(sorted(cal)); T = {'shared readout, mean transform': g[3, 3, 4], 'shared readout at delta_fit': f['b5_fit'][4]}
        if tgt == 'real': T['slot init'] = f['s5slot_b5_init']; T['session-4 readout at fit'] = f['b5_fit'][3]
        del g
        for k, t in T.items():
            r_, _ = stats(t); msg = f'   {m} {tgt} | {k}: split-half agreement argmax {r_["agree"]:.3f} sinkhorn {r_["agree_s"]:.3f}'
            if perm is not None: msg += f' | TRUE 4-trial top1 {r_["acc4"]:.3f} sink {r_["acc4_s"]:.3f}, 2-trial top1 {r_["acc2"]:.3f}'
            else:
                msg += f' | implied 4-trial top1 by the fake-s5 calibration curve: {np.interp(r_["agree"], ca[:, 0], ca[:, 1]):.3f}' + (' (EXTRAPOLATED beyond curve max %.3f -> lower bound)' % ca[-1, 0] if r_['agree'] > ca[-1, 0] else '')
                cs = ca[np.argsort(ca[:, 2])]; msg += f'; sinkhorn: {np.interp(r_["agree_s"], cs[:, 2], cs[:, 3]):.3f}' + (' (EXTRAPOLATED, max %.3f)' % cs[-1, 2] if r_['agree_s'] > cs[-1, 2] else '')
            print(msg, flush=True)
    ca = np.array(sorted(cal)); print(f' {m} fake calibration curve (agree -> acc4), every 6th point:', ' '.join('%.3f->%.3f' % (a, b) for a, b, _, _ in ca[::6]), '| acc4/agree ratio at top:', '%.2f' % (ca[-1, 1] / ca[-1, 0]), flush=True)
