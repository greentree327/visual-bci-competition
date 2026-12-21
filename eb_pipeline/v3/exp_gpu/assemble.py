# Assemble the non-grid deliverables from the downloaded kernel exports (float16 -> float32) and validate everything.
# usage: python assemble.py [check]     (check = only validate; grids: lgrid.py). Per-core variants (_a48/_b64) are stored float16.
import os, sys, numpy as np
G = '/home/user/work/exp_gpu/'; E = '/home/user/work/exp_enc/'; MICE = {'mice1': 134, 'mice2': 78}; NB = {'w4': 4, 'b5': 5}
FS = {'w4': ([9, 19, 29, 39, 50], 0.0), 'b5': ([8, 16, 25, 33, 42, 50], 0.375)}
f32 = lambda a: a.astype(np.float32); f16 = lambda a: a.astype(np.float16)
for m, nu in ({} if 'check' in sys.argv else MICE).items():
    P0 = np.load(E + f'pred_{m}.npz')
    cf = {g: np.load(G + f'dl/siclink-enc-cf/cf_{g}_{m}.npz') for g in ('all', 'a48', 'b64')}
    sv = {'folds': cf['all']['folds'].astype(np.int64), 'models': cf['all']['models'], 'blend_krr': 0.1, 'th_sessions': cf['all']['th_sessions']}
    for h in ('b5', 'w4'):
        st = np.load(E + f'zc/stat_{m}_{h}.npz')
        sv.update({f'{h}_cnn2_cf': f32(cf['all'][h + '_own']), f'{h}_cnn2_cf_a48': f16(cf['a48'][h + '_own']), f'{h}_cnn2_cf_b64': f16(cf['b64'][h + '_own']),
                   f'{h}_cnn2_cand': f32(cf['all'][h + '_cand']), f'{h}_cnn2_candT1': f32(cf['all'][h + '_candT1']),
                   f'{h}_stack2_cf': f32(0.9 * f32(cf['all'][h + '_own']) + 0.1 * P0[f'{h}_krr_cf']), f'{h}_stack2_cand': f32(0.9 * f32(cf['all'][h + '_cand']) + 0.1 * P0[f'{h}_krr0_cand']),
                   f'{h}_mu': st['mu'], f'{h}_sd': st['sd'], f'{h}_edges': np.array(FS[h][0]), f'{h}_offset': FS[h][1]})
    np.savez(G + f'pred_{m}.npz', **sv)
    al = {g: np.load(G + f'dl/siclink-enc-all/all_{g}_{m}.npz') for g in ('all', 'a48', 'b64')}
    sv = {'models': al['all']['models'], 'nmodels': al['all']['nmodels'], 'th_sessions': al['all']['th_sessions']}
    for h in ('b5', 'w4'):
        sv.update({f'{h}_in': f32(al['all'][h + '_own']), f'{h}_in_a48': f16(al['a48'][h + '_own']), f'{h}_in_b64': f16(al['b64'][h + '_own']),
                   f'{h}_cand': f32(al['all'][h + '_cand']), f'{h}_candT1': f32(al['all'][h + '_candT1'])})
    np.savez(G + f'in_{m}.npz', **sv)
    if os.path.exists(G + f'dl/siclink-enc-blind/rep3_all_{m}.npz'):
        r3 = {g: np.load(G + f'dl/siclink-enc-blind/rep3_{g}_{m}.npz') for g in ('all', 'a48', 'b64')}
        sv = {'models': r3['all']['models'], 'nmodels': r3['all']['nmodels'], 'heldout_repeat': 3, 'horep_fev_b5': r3['all']['horep_fev_b5'], 'th_sessions': r3['all']['th_sessions']}
        for h in ('b5', 'w4'): sv.update({f'{h}_in': f32(r3['all'][h + '_own']), f'{h}_in_a48': f16(r3['a48'][h + '_own']), f'{h}_in_b64': f16(r3['b64'][h + '_own'])})
        np.savez(G + f'rep3blind_{m}.npz', **sv)
# validation of every deliverable present
for m, nu in MICE.items():
    for f in ('pred', 'in', 'rep3blind', 's5', 's5in', 's4blind', 'in_seeds'):
        p = G + f'{f}_{m}.npz'
        if not os.path.exists(p): print('MISSING', p); continue
        d = np.load(p); bad = []
        for k in d.files:
            a = d[k]
            if a.dtype.kind != 'f' or a.ndim < 2: continue
            h = 'b5' if 'b5' in k else 'w4' if 'w4' in k else None
            if h and a.shape[-1] != nu * NB[h]: bad.append((k, a.shape))
            if h and a.ndim >= 3 and a.shape[-2] not in (2748, 340): bad.append((k, a.shape))
            fin = all(np.isfinite(a[i]).all() for i in range(a.shape[0])); z = float(np.abs(a.reshape(a.shape[0], -1)[:, ::1009]).mean())
            if not fin or z < 1e-3: bad.append((k, 'nonfinite' if not fin else 'allzero'))
        print(f'{f}_{m}.npz: {os.path.getsize(p) / 1e6:.0f} MB;', ', '.join(f'{k}{list(d[k].shape)}{"" if d[k].dtype != np.float16 else " f16"}' for k in d.files if d[k].ndim >= 2), '| problems:', bad or 'none', flush=True)
