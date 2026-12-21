# Build the 7x7 integer-shift grids locally (CPU) from downloaded GPU models, same code path as the kernel export (klib.Ens.common).
# usage: python lgrid.py KERNEL KIND GROUP OUTPREFIX [SCALE=0|fit]
#   -> {OUTPREFIX}_{mouse}.npz with {fs}_shift float16 [dy+3, dx+3, 5, 2748, D] (dy down, dx right, relative to the mean transform of the
#      active sessions; axis 2 = readouts of sessions 1..4 and (4) shared) + everything from the kernel export file {KIND}_{GROUP}_{mouse}.npz
import os, sys, json, time
os.environ['SIC_TMP'] = '/home/user/work/exp_gpu/prep/'; os.environ['OMP_NUM_THREADS'] = os.environ.get('NT', '1'); os.environ['MKL_NUM_THREADS'] = os.environ.get('NT', '1')
kernel, kind, group, prefix = sys.argv[1:5]; SC = sys.argv[5] if len(sys.argv) > 5 else '0'
D = f'/home/user/work/exp_gpu/dl/{kernel}/'; os.environ['SIC_WORK'] = D
sys.path.insert(0, '/home/user/work/exp_gpu')
import numpy as np, torch
import klib
from klib import MICE, HEADS, NB, S, split
torch.set_num_threads(int(os.environ.get('NT', '1')))
OUT = '/home/user/work/exp_gpu/'; R = 3; dev = torch.device('cpu'); FOLDS = klib.emb()['folds'].astype(int)
ex = {m: np.load(D + f'{kind}_{group}_{m}.npz') for m in MICE}; tags = [str(t) for t in ex['mice1']['models']]
X = torch.tensor(np.load(klib.TMP + 'img.npy'))[:, None]
# env DISK="mice1:b5,..." = accumulators kept as memmaps in tmp/ (others in RAM); env SEQ=1 = one pass over the models per mouse (less RAM)
DISK = [x for x in os.environ.get('DISK', '').split(',') if x]; SEQ = int(os.environ.get('SEQ', '0')); MI = {m: i for i, m in enumerate(MICE)}


def common_fast(net, f, th, mlist):
    """= net.readout(f, common_th=th) with the pooled features computed once per mouse instead of once per readout -> {(m,h): B,5,D}"""
    out = {}; u0 = 0; act = net.act
    for mi, (m, nu) in enumerate(MICE.items()):
        sl = slice(u0, u0 + nu); u0 += nu
        if m not in mlist: continue
        p = (net.warp(f, th[mi]).flatten(2) @ net.mask[sl].T).transpose(1, 2); o = []      # B,U,C
        for si in list(range(S)) + [None]:
            w = net.W[sl] if si is None else net.W[sl] + net.dW[si, sl]
            y = torch.einsum('buk,ukt->but', torch.einsum('buc,ukc->buk', p, w), net.A[sl])
            o.append(y * net.g[act][:, sl].mean(0) + net.b[act][:, sl].mean(0) if si is None else y * net.g[si, sl] + net.b[si, sl])
        y = torch.stack(o, 1); t0_ = 0
        for h in HEADS: out[m, h] = y[..., t0_:t0_ + NB[h]].reshape(y.shape[0], 5, -1); t0_ += NB[h]
    return out


seeds = {}; cnt = np.zeros(2748)
for t in tags:
    d = torch.load(D + f'models/{t}.pt', weights_only=False); cnt[FOLDS == d['fold'] if d['fold'] >= 0 else slice(None)] += 1
cnt = np.maximum(cnt, 1); t0 = time.time()      # uncovered chars (smoke only) stay 0, as in the kernel
for pi, mlist in enumerate([[m] for m in MICE] if SEQ else [list(MICE)]):
    mm = {(m, h): np.lib.format.open_memmap(OUT + f'tmp/{prefix}_{m}_{h}.f32.npy', 'w+', np.float32, (7, 7, 5, 2748, MICE[m] * NB[h])) if f'{m}:{h}' in DISK
          else np.zeros((7, 7, 5, 2748, MICE[m] * NB[h]), np.float32) for m in mlist for h in HEADS}
    for ti, t in enumerate(tags):
        net, d = klib.load_net(t, dev); te = np.flatnonzero(FOLDS == d['fold']) if d['fold'] >= 0 else np.arange(2748); F_ = klib.corefeat(net, X[te], bs=256); w = (1 / cnt[te]).astype(np.float32)[None, :, None]
        if prefix == 's5in' and pi == 0:      # per-seed in-sample predictions, each session readout at its own transform
            with torch.no_grad(): o = split(net.readout(F_))
            for (m, h), v in o.items(): seeds.setdefault((m, h), np.zeros((len(tags), 4, 2748, v.shape[-1]), np.float16))[ti] = v.numpy().transpose(1, 0, 2)
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                dl = torch.zeros(2, 3); dl[:, 0] = dx; dl[:, 1] = dy
                if SC == 'fit': dl[:, 2] = torch.tensor([float(ex[m]['delta_fit'][2]) for m in MICE])
                with torch.no_grad(): y = common_fast(net, F_, net.th[:, net.act].mean(1) + dl, mlist)
                for (m, h), v in y.items():
                    v = v.numpy().transpose(1, 0, 2) * w
                    if len(te) == 2748: mm[m, h][dy + R, dx + R] += v
                    else: blk = np.array(mm[m, h][dy + R, dx + R]); blk[:, te] += v; mm[m, h][dy + R, dx + R] = blk
        print(f'{prefix} {"+".join(mlist)} model {ti + 1}/{len(tags)} {t} {time.time() - t0:.0f}s', flush=True)
    for m in mlist:
        e = ex[m]; f32 = lambda k: e[k].astype(np.float32); pre = 's5_' if prefix == 's5' else ''
        if prefix == 's5':      # cross-fitted session-5 file, keys as exp_enc2/s5_{mouse}.npz
            sv = {k: e[k] for k in ('delta_fit', 'delta_doc', 'folds', 'models', 'th_sessions', 'slope_b5', 'herr_b5')}
            for h in HEADS: sv[f's5_{h}_fit'] = f32(h + '_fit'); sv[f's5_{h}_zero'] = f32(h + '_zero')
        else:                   # in-sample / session-blind files, keys as exp_enc2/s5in_{mouse}.npz, s4blind_{mouse}.npz (+ fit, zero)
            sv = {k: e[k] for k in ('models', 'nmodels', 'active_sessions', 'th_sessions', 'th_mean_active', 'delta_doc', 'delta_fit') if k in e.files}
            for h in HEADS:
                sv[f'{h}_own'] = f32(h + '_own'); sv[f'{h}_zero'] = f32(h + '_zero')
                if h + '_fit' in e.files: sv[f'{h}_fit'] = f32(h + '_fit')
        sv['grid_scale'] = 'logscale offset of the grid: ' + ('delta_fit[2]' if SC == 'fit' else '0')
        act = [int(x) for x in e['active_sessions']]; comp = len(act) < 4; ina = [s_ for s_ in range(4) if s_ not in act]
        if comp: sv['note'] = 'readouts of inactive (never trained) sessions are stored as zeros; shared (index 4) = mean over the active sessions'
        for h in HEADS:
            g = np.zeros(mm[m, h].shape, np.float16)
            for i in range(7): g[i] = mm[m, h][i]
            if comp:
                g[:, :, ina] = 0
                for k in (h + '_own', h + '_zero'): sv[k][ina] = 0
            if SC == '0':     # consistency with the GPU export: centre = {fs}_zero, and one off-centre point
                rd = act + [4]; print(f'CHECK {prefix} {m} {h}: centre vs kernel zero max|diff| {np.abs(g[3, 3][rd].astype(np.float32) - e[h + "_zero"][rd].astype(np.float32)).max():.4f}', end='')
                if h + '_gridcheck_dy2_dxm1' in e.files: print(f'; [dy=+2,dx=-1] vs kernel max|diff| {np.abs(g[5, 2].astype(np.float32) - e[h + "_gridcheck_dy2_dxm1"].astype(np.float32)).max():.4f}', end='')
                print(flush=True)
            sv[f'{pre}{h}_shift'] = g; del mm[m, h], g
            if os.path.exists(OUT + f'tmp/{prefix}_{m}_{h}.f32.npy'): os.remove(OUT + f'tmp/{prefix}_{m}_{h}.f32.npy')
        (np.savez_compressed if comp else np.savez)(OUT + f'tmp/{prefix}_{m}.npz', **sv); os.replace(OUT + f'tmp/{prefix}_{m}.npz', OUT + f'{prefix}_{m}.npz'); del sv
if seeds:
    for m in MICE:
        np.savez(OUT + f'in_seeds_{m}.npz', models=np.array(tags), **{f'{h}_in_seeds': seeds[m, h] for h in HEADS})
        for h in HEADS: print(f'CHECK per-seed mean vs kernel own {m} {h}: max|diff| {np.abs(seeds[m, h].astype(np.float32).mean(0) - ex[m][h + "_own"].astype(np.float32)).max():.4f}', flush=True)
print('done', prefix, f'{time.time() - t0:.0f}s')
