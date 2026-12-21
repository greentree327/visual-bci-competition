# Independent check of the cross-fitted predictions.
#  forward code = exp_enc2/predict.py (NOT klib), images = raw official pictures, targets = exp_enc/zc cache, folds = exp_enc pred file.
#  (1) every cf model: predict ALL chars for a subset of models -> FEV per fold subset (held-out fold must be the low one)
#  (2) rebuild cnn2_cf from the 40 models using only held-out chars -> compare with pred_{mouse}.npz
#  (3) held-out FEV of pred files, in-sample FEV of in_ files, correlation with exp_enc2 cnn2_cf per session
import os, sys, glob, time, numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, '/home/user/work/exp_enc2')
from predict import load_models, predict_images
G = '/home/user/work/exp_gpu/'; W = '/home/user/work/'
img = (np.load('/home/user/data/official/train/pictures.npz')['images'] >= 128).astype(np.float32)
FOLDS = np.load(W + 'exp_enc/pred_mice1.npz')['folds'].astype(int)
MICE = ['mice1', 'mice2']; FS = ['b5', 'w4']
Z = {(m, h): np.load(W + f'exp_enc/zc/Z_{m}_{h}.npy') for m in MICE for h in FS}   # [4,2748,4,D]
def fev(P, z, idx):   # noise-corrected FEV of 4-trial mean, chars idx
    y = z[idx].mean(1); nv = z[idx].var(1, ddof=1).mean(0) / 4
    return float(1 - (((P[idx] - y) ** 2).mean(0) - nv).sum() / (y.var(0) - nv).sum())
t0 = time.time()
if 'models' in sys.argv:
    acc = {(m, h, c): np.zeros(Z[m, h][:, :, 0].shape, np.float32) for m in MICE for h in FS for c in ('a48', 'b64')}
    full = [f'cf_{c}_f{f}_s{(f + i) % 4}' for i, c in enumerate(('a48', 'b64')) for f in range(5)]
    for c in ('a48', 'b64'):
        for f in range(5):
            for s in range(4):
                tag = f'cf_{c}_f{f}_s{s}'; nets = load_models(G + f'dl/siclink-enc-cf/models/{tag}.pt'); d = torch.load(G + f'dl/siclink-enc-cf/models/{tag}.pt', weights_only=False)
                assert d['fold'] == f and d['seed'] == s
                idx = np.arange(2748) if tag in full else np.flatnonzero(FOLDS == f)
                P = predict_images(nets, img[idx])
                for m in MICE:
                    for h in FS:
                        p = np.zeros((4, 2748, P[m, h].shape[-1]), np.float32); p[:, idx] = P[m, h][:4]
                        te = np.flatnonzero(FOLDS == f); acc[m, h, c][:, te] += p[:, te] / 4
                        if tag in full and h == 'b5':
                            fv = [np.mean([fev(p[s_], Z[m, h][s_], np.flatnonzero(FOLDS == g)) for s_ in range(4)]) for g in range(5)]
                            print(f'FULL {tag} {m} b5 FEV by char fold: ' + ' '.join('%.3f' % v for v in fv) + f'  (held-out fold {f}: {fv[f]:.3f}; trained folds mean {np.mean([v for g, v in enumerate(fv) if g != f]):.3f})', flush=True)
                print(tag, f'{time.time() - t0:.0f}s', flush=True)
    np.savez(G + 'verify/v2_rebuilt.npz', **{f'{m}_{h}_{c}': v.astype(np.float16) for (m, h, c), v in acc.items()})
R = np.load(G + 'verify/v2_rebuilt.npz') if os.path.exists(G + 'verify/v2_rebuilt.npz') else None
for m in MICE:
    P = np.load(G + f'pred_{m}.npz'); I = np.load(G + f'in_{m}.npz'); E2 = np.load(W + f'exp_enc2/pred_{m}.npz'); R3 = np.load(G + f'rep3blind_{m}.npz')
    assert (P['folds'] == FOLDS).all()
    for h in FS:
        for k in (h + '_mu', h + '_sd', h + '_edges', h + '_offset'): assert np.array_equal(P[k], E2[k]), k
        z = Z[m, h]; allc = np.arange(2748)
        for name, p in [('GPU cnn2_cf', P[h + '_cnn2_cf']), ('GPU cf a48', P[h + '_cnn2_cf_a48'].astype(np.float32)), ('GPU cf b64', P[h + '_cnn2_cf_b64'].astype(np.float32)), ('GPU stack2_cf', P[h + '_stack2_cf']),
                        ('exp_enc2 cnn2_cf', E2[h + '_cnn2_cf']), ('GPU in_ (in-sample)', I[h + '_in']), ('GPU rep3blind (in-sample chars)', R3[h + '_in'])]:
            fv = [np.mean([fev(p[s], z[s], np.flatnonzero(FOLDS == f)) for f in range(5)]) for s in range(4)]
            print(f'{m} {h} {name:34s} FEV {np.mean(fv):.3f} [' + ' '.join('%.3f' % v for v in fv) + ']')
        a = P[h + '_cnn2_cf']; b = E2[h + '_cnn2_cf']; c = I[h + '_in']
        print(f'{m} {h} corr(GPU cf, exp_enc2 cf) per session ' + ' '.join('%.4f' % np.corrcoef(a[s].ravel(), b[s].ravel())[0, 1] for s in range(4)) +
              ' | regression slope GPU on enc2 ' + ' '.join('%.3f' % ((a[s] * b[s]).sum() / (b[s] ** 2).sum()) for s in range(4)) +
              ' | corr(GPU cf, GPU in) ' + ' '.join('%.4f' % np.corrcoef(a[s].ravel(), c[s].ravel())[0, 1] for s in range(4)))
        print(f'{m} {h} |cf - mean(a48,b64)| max {np.abs(a - (P[h + "_cnn2_cf_a48"].astype(np.float32) + P[h + "_cnn2_cf_b64"].astype(np.float32)) / 2).max():.4f}; |in - mean cores| max {np.abs(c - (I[h + "_in_a48"].astype(np.float32) + I[h + "_in_b64"].astype(np.float32)) / 2).max():.4f}; cand corr GPU/enc2 ' +
              ' '.join('%.3f' % np.corrcoef(P[h + '_cnn2_cand'][s].ravel(), E2[h + '_cnn2_cand'][s].ravel())[0, 1] for s in range(4)) + ' candT1 ' + ' '.join('%.3f' % np.corrcoef(P[h + '_cnn2_candT1'][s].ravel(), E2[h + '_cnn2_candT1'][s].ravel())[0, 1] for s in range(4)))
        if R is not None:
            for c_ in ('a48', 'b64'): print(f'{m} {h} rebuilt-from-models (exp_enc2 forward code, held-out chars only) vs pred cnn2_cf_{c_}: max|diff| {np.abs(R[f"{m}_{h}_{c_}"].astype(np.float32) - P[f"{h}_cnn2_cf_{c_}"].astype(np.float32)).max():.4f}')
