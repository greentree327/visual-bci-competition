# Per-seed in-sample predictions of the 20 all-char GPU models (each session readout at its own transform), same code path as lgrid.py.
# usage: NT=1 python seeds.py   -> in_seeds_{mouse}.npz: models [20], {fs}_in_seeds f16 [20, 4, 2748, D]   (mean over axis 0 == in_{mouse} {fs}_in)
import os, sys, time
os.environ['SIC_TMP'] = '/home/user/work/exp_gpu/prep/'; os.environ['OMP_NUM_THREADS'] = os.environ.get('NT', '1'); os.environ['MKL_NUM_THREADS'] = os.environ.get('NT', '1')
D = '/home/user/work/exp_gpu/dl/siclink-enc-all/'; os.environ['SIC_WORK'] = D; sys.path.insert(0, '/home/user/work/exp_gpu')
import numpy as np, torch
import klib
from klib import MICE, HEADS, split
torch.set_num_threads(int(os.environ.get('NT', '1'))); OUT = '/home/user/work/exp_gpu/'; dev = torch.device('cpu')
X = torch.tensor(np.load(klib.TMP + 'img.npy'))[:, None]; seeds = {}; t0 = time.time()
tags = [str(t) for t in np.load(OUT + 'in_mice1.npz')['models']]
for ti, t in enumerate(tags):
    net, d = klib.load_net(t, dev); F_ = klib.corefeat(net, X, bs=256)
    with torch.no_grad(): o = split(net.readout(F_))
    for (m, h), v in o.items(): seeds.setdefault((m, h), np.zeros((len(tags), 4, 2748, v.shape[-1]), np.float16))[ti] = v.numpy().transpose(1, 0, 2)
    print(f'seed model {ti + 1}/{len(tags)} {t} {time.time() - t0:.0f}s', flush=True)
for m in MICE:
    np.savez(OUT + f'tmp/in_seeds_{m}.npz', models=np.array(tags), **{f'{h}_in_seeds': seeds[m, h] for h in HEADS}); os.replace(OUT + f'tmp/in_seeds_{m}.npz', OUT + f'in_seeds_{m}.npz')
    e = np.load(OUT + f'in_{m}.npz')
    for h in HEADS: print(f'CHECK per-seed mean vs in_{m} {h}_in: max|diff| {np.abs(seeds[m, h].astype(np.float32).mean(0) - e[h + "_in"]).max():.4f}', flush=True)
print('done', f'{time.time() - t0:.0f}s')
