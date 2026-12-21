# Honest validation of the repeat-3-blind in-sample models: held-out-repeat FEV and single-trial 2748-way top-1 of repeat 3
# (whitened with the noise covariance of repeats 0-2, shrunk 0.5 to its diagonal; template = encoder prediction only).
# usage: python hv.py  -> logs/hv_rep3.md
import os, numpy as np, torch
torch.set_num_threads(1); G = '/home/user/work/exp_gpu/'; rows = []
for m in ('mice1', 'mice2'):
    src = {'exp_gpu rep3blind (8 models: 4 a48x120ep + 4 b64x60ep)': np.load(G + f'rep3blind_{m}.npz'), 'exp_gpu a48 only (4)': None, 'exp_gpu b64 only (4)': None}
    p3 = f'/home/user/work/exp_enc3/rep3blind_{m}.npz'
    if os.path.exists(p3): d3 = np.load(p3); src[f'exp_enc3 rep3blind ({int(d3["nmodels"]) if "nmodels" in d3.files else "?"} models, 45 ep CPU)'] = d3
    src['(contaminated reference) exp_gpu in_ all-repeat models'] = np.load(G + f'in_{m}.npz')
    for h in ('b5', 'w4'):
        Z = np.load(G + f'prep/Z_{m}_{h}.npy')      # [4,2748,4,D]
        for name, d in src.items():
            if d is None: P = np.load(G + f'rep3blind_{m}.npz')[f'{h}_in_' + name.split()[1]].astype(np.float32)
            else: P = d[f'{h}_in'].astype(np.float32)
            fv = []; acc = []
            for s in range(4):
                z = Z[s]; nv1 = z.var(1, ddof=1).mean(0); sv = (z.mean(1).var(0) - nv1 / 4).sum(); fv.append(1 - (((P[s] - z[:, 3]) ** 2).mean(0) - nv1).sum() / sv)
                r = (z[:, :3] - z[:, :3].mean(1, keepdims=True)).reshape(-1, z.shape[-1]).astype(np.float64); C = r.T @ r / (2748 * 2); C = 0.5 * C + 0.5 * np.diag(np.diag(C))
                ev, V = np.linalg.eigh(C); W = torch.tensor((V / np.sqrt(ev)) @ V.T, dtype=torch.float32); x = torch.tensor(z[:, 3]) @ W; t = torch.tensor(P[s]) @ W
                acc.append(float((torch.cdist(x, t).argmin(1) == torch.arange(2748)).float().mean()))
            rows.append(f'| {m} {h} | {name} | {np.mean(fv):.3f} | ' + ' '.join('%.3f' % v for v in fv) + f' | {np.mean(acc):.4f} | ' + ' '.join('%.3f' % v for v in acc) + ' |'); print(rows[-1], flush=True)
open(G + 'logs/hv_rep3.md', 'w').write('| mouse fs | templates | held-out-repeat-3 FEV | FEV s1..s4 | single-trial 2748-way top-1 | top-1 s1..s4 |\n|---|---|---|---|---|---|\n' + '\n'.join(rows) + '\n')
