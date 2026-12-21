# Assemble pred_{mouse}.npz from the raw fold models + proxy table on the exp_enc folds.
# usage: assemble.py TAG SEEDS [BLEND=0.2]
import sys; sys.path.insert(0, '/home/user/work/exp_enc')
from common import *
tag = sys.argv[1]; seeds = [int(x) for x in sys.argv[2].split(',')]; BL = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
OUT2 = '/home/user/work/exp_enc2/'


def calW(p, y, nb, ridge=10.0):
    """per-unit nb x nb temporal remix (exp_t1/calib.py fitW): actual char means regressed on predictions"""
    n = len(p); pc = (p - p.mean(0)).reshape(n, -1, nb).astype(np.float64); yc = (y - y.mean(0)).reshape(n, -1, nb).astype(np.float64)
    G = np.einsum('cui,cuj->uij', pc, pc); H = np.einsum('cui,cuj->uij', pc, yc); lam = ridge * np.trace(G, axis1=1, axis2=2) / nb / n
    I = np.eye(nb)[None] * lam[:, None, None]          # ridge prior = identity remix (as exp_t1 fitW with W0=None)
    return torch.linalg.solve(torch.tensor(G + I), torch.tensor(H + I)).numpy(), p.mean(0), y.mean(0)


def appW(p, cal, nb):
    W, mp, my = cal; return (my + np.einsum('cui,uij->cuj', (p - mp).reshape(len(p), -1, nb), W).reshape(len(p), -1)).astype(np.float32)


rows = []
for m in MICE:
    P0 = np.load(OUT + f'pred_{m}.npz'); sv = {'folds': FOLDS, 'tag': tag, 'seeds': np.array(seeds), 'blend_krr': BL}
    for h in ['b5', 'w4']:
        Z, mu, sd = load_train(m, h); D = Z.shape[-1]; nb = NB[h]; Y = Z.mean(2)     # [4,2748,D]
        cf = np.zeros((4, 2748, D), np.float32); cands = []; candT1 = []; nmod = 0
        for f in list(range(5)) + [-1]:
            fl = [OUT2 + f'raw/{tag}_f{f}_s{s}.npz' for s in seeds if os.path.exists(OUT2 + f'raw/{tag}_f{f}_s{s}.npz')]
            if f >= 0:
                assert fl, f'missing fold {f}'; cf[:, FOLDS == f] = np.mean([np.load(x)[f'te_{m}_{h}'] for x in fl], 0); nmod += len(fl)
            for x in fl:
                d = np.load(x); cands.append(d[f'cand_{m}_{h}'])
                if f'candT1_{m}_{h}' in d.files: candT1.append(d[f'candT1_{m}_{h}'])
        cand = np.mean(cands, 0)
        # calibrated (nested: W for fold f fitted on the cross-fitted predictions of the OTHER folds' chars)
        cal = np.zeros_like(cf)
        for s in range(4):
            for f in range(5):
                o = FOLDS != f; cal[s][~o] = appW(cf[s][~o], calW(cf[s][o], Y[s][o], nb), nb)
        calc = np.stack([appW(cand[s], calW(cf[s], Y[s], nb), nb) for s in range(4)])
        st = (1 - BL) * cf + BL * P0[f'{h}_krr_cf']; stc = (1 - BL) * cand + BL * P0[f'{h}_krr0_cand']
        stcal = np.zeros_like(cf)
        for s in range(4):
            for f in range(5):
                o = FOLDS != f; stcal[s][~o] = appW(st[s][~o], calW(st[s][o], Y[s][o], nb), nb)
        sv.update({f'{h}_cnn2_cf': cf, f'{h}_cnn2_cand': cand.astype(np.float32), f'{h}_cnn2cal_cf': cal, f'{h}_cnn2cal_cand': calc,
                   f'{h}_stack2_cf': st.astype(np.float32), f'{h}_stack2_cand': stc.astype(np.float32), f'{h}_stack2cal_cf': stcal,
                   f'{h}_mu': mu, f'{h}_sd': sd, f'{h}_edges': np.array(FS[h][0]), f'{h}_offset': FS[h][1]})
        if candT1: sv[f'{h}_cnn2_candT1'] = np.mean(candT1, 0).astype(np.float32)
        enc = {'enc1 krr0': P0[f'{h}_krr0_cf'], 'enc1 cnn': P0[f'{h}_cnn_cf'], 'enc1 stack': P0[f'{h}_stack_cf'], 'enc2 cnn2': cf, 'enc2 cnn2cal': cal,
               f'enc2 stack2 ({BL})': st, 'enc2 stack2cal': stcal}
        for k, P in enc.items():
            r = []
            for f in range(5):
                te = np.flatnonzero(FOLDS == f); tr = np.flatnonzero(FOLDS != f); ps = proxy_set(f); Cs = fold_cov(m, h, f)
                fv = [fev(P[s][te], Z[s], te) for s in range(4)]
                per, ph, p1, _ = ident([P[s][ps] for s in range(4)], [Z[s] for s in range(4)], ps, tr, 'full', 0.1, Cs=Cs)
                r.append([np.mean(fv), np.mean(per), ph, p1] + list(per) + fv)
            a = np.mean(r, 0)
            rows.append(f'| {m} {h} | {k} | {a[0]:.3f} | {a[1]:.3f} | {a[2]:.3f} | {a[3]:.3f} | ' + ' '.join('%.3f' % x for x in a[4:8]) + ' | ' + ' '.join('%.3f' % x for x in a[8:12]) + ' |')
            print(rows[-1], flush=True)
    np.savez(OUT2 + f'pred_{m}.npz', **sv)
open(OUT2 + f'logs/assemble_{tag}.md', 'w').write('| mouse fs | encoder | FEV | id4 (4-trial per-session 340-way Hungarian) | pooled-16 Hungarian | pooled-16 top-1 | id4 s1..s4 | FEV s1..s4 |\n|---|---|---|---|---|---|---|---|\n' + '\n'.join(rows) + '\n')
print('models per mouse', nmod, 'saved')
