# Honest validation of the session-4-blind models: predict train session 4 (never seen) with the shared readout (mean of sessions 1-3)
# over the 7x7 shift grid; report FEV at the mean transform, best grid cell and FEV there, and 4-trial-mean 2748-way top-1 (Euclidean in
# session-4 z-space, no whitening) at the best cell.  usage: python hv4.py -> logs/hv_s4blind.md
import os, numpy as np, torch
torch.set_num_threads(1); G = '/home/user/work/exp_gpu/'; rows = []
for m in ('mice1', 'mice2'):
    src = {'exp_gpu s4blind (8 models)': G + f's4blind_{m}.npz', 'exp_enc2 s4blind (1 model, 30 ep)': f'/home/user/work/exp_enc2/s4blind_{m}.npz', 'exp_enc3 s4blind': f'/home/user/work/exp_enc3/s4blind_{m}.npz'}
    for h in ('b5', 'w4'):
        z = np.load(G + f'prep/Z_{m}_{h}.npy')[3]; zm = z.mean(1); nv = z.var(1, ddof=1).mean(0) / 4; sv = (zm.var(0) - nv).sum(); x = torch.tensor(zm)
        for name, p in src.items():
            if not os.path.exists(p): continue
            d = np.load(p); g = d[f'{h}_shift'][:, :, 4].astype(np.float32); nm = f' ({int(d["nmodels"])} models)' if 'nmodels' in d.files and 'exp_enc3' in name else ''
            fv = np.array([[1 - (((g[i, j] - zm) ** 2).mean(0) - nv).sum() / sv for j in range(7)] for i in range(7)]); i, j = np.unravel_index(fv.argmax(), fv.shape)
            acc = float((torch.cdist(x, torch.tensor(g[i, j])).argmin(1) == torch.arange(2748)).float().mean()); acc0 = float((torch.cdist(x, torch.tensor(g[3, 3])).argmin(1) == torch.arange(2748)).float().mean())
            rows.append(f'| {m} {h} | {name}{nm} | {fv[3, 3]:.3f} | ({i - 3:+d},{j - 3:+d}) | {fv[i, j]:.3f} | {acc0:.3f} | {acc:.3f} |'); print(rows[-1], flush=True); del g
open(G + 'logs/hv_s4blind.md', 'w').write('| mouse fs | grid | session-4 FEV at mean transform | best cell (dy,dx) | FEV at best cell | 2748-way top-1 (4-trial mean) at centre | at best cell |\n|---|---|---|---|---|---|---|\n' + '\n'.join(rows) + '\n')
