# 5-fold held-out-char proxy (exp_enc folds): FEV, 4-trial 340-way identification (per-session Hungarian), pooled-16 Hungarian / top-1.
# Same code as exp_enc2/assemble.py.  usage: python evalcf.py [fs,...]   -> logs/evalcf.md
import sys, os; os.environ.setdefault('NT', '1'); sys.path.insert(0, '/home/user/work/exp_enc')
from common import *
G = '/home/user/work/exp_gpu/'; K = G + 'dl/siclink-enc-cf/'; rows = []; fsl = sys.argv[1].split(',') if len(sys.argv) > 1 else ['b5', 'w4']
for m in MICE:
    P0 = np.load(OUT + f'pred_{m}.npz'); P2 = np.load(f'/home/user/work/exp_enc2/pred_{m}.npz')
    for h in fsl:
        Z, mu, sd = load_train(m, h)
        enc = {'exp_enc krr0': P0[f'{h}_krr0_cf'], 'exp_enc2 cnn2 (2 seeds x 30 ep, CPU)': P2[f'{h}_cnn2_cf'], 'exp_enc2 stack2': P2[f'{h}_stack2_cf']}
        for g in ('a48', 'b64', 'all'):
            if os.path.exists(K + f'cf_{g}_{m}.npz'):
                d = np.load(K + f'cf_{g}_{m}.npz'); p = d[f'{h}_own'].astype(np.float32); enc[f'GPU cnn2 {g} ({int(d["nmodels"]) // 5} models/fold)'] = p
                if g == 'all': enc['GPU all, 0.8 cnn + 0.2 krr'] = 0.8 * p + 0.2 * P0[f'{h}_krr_cf']; enc['GPU all, 0.9 cnn + 0.1 krr'] = 0.9 * p + 0.1 * P0[f'{h}_krr_cf']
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
open(G + 'logs/evalcf_' + '_'.join(fsl) + '.md', 'w').write('| mouse fs | encoder | FEV | id4 (4-trial per-session 340-way Hungarian) | pooled-16 Hungarian | pooled-16 top-1 | id4 s1..s4 | FEV s1..s4 |\n|---|---|---|---|---|---|---|---|\n' + '\n'.join(rows) + '\n')
