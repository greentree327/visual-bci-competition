# Per-session glyph-shift scan with a trained fold model (held-out chars only -> honest).
# usage: python shiftscan.py MODEL.pt [MODEL2.pt ...]   (all models must be of the SAME fold)
# For readout session a and data session b: FEV of readout-a prediction of glyphs displaced by (dy,dx) vs session-b means of the
# held-out chars. Also T1 blocks (labels = exp_t1 block_assign; candidates were never seen by the encoder) .
from predict import *
from common import *
R = 3
files = sys.argv[1:]; nets = load_models(*files); fold = torch.load(files[0], weights_only=False)['fold']
te = np.flatnonzero(FOLDS == fold); tag = os.path.basename(files[0])[:-3]
G = predict_grid(nets, IMG[te], R=R)          # (m,h) -> [7,7,5,n,D]
GC = predict_grid(nets, CAND, R=R)
np.savez(f'/home/user/work/exp_enc2/raw/scan_{tag}.npz', te=te, **{f'te_{m}_{h}': v.astype(np.float16) for (m, h), v in G.items()},
         **{f'cand_{m}_{h}': v.astype(np.float16) for (m, h), v in GC.items()})


def subpix(M):
    """M [7,7] score -> integer argmax (dy,dx) and parabola-refined"""
    i, j = np.unravel_index(M.argmax(), M.shape); r = [i - R, j - R]; o = []
    for ax, (k, n) in enumerate([(i, M.shape[0]), (j, M.shape[1])]):
        if 0 < k < n - 1:
            a, b, c = (M[k - 1, j], M[k, j], M[k + 1, j]) if ax == 0 else (M[i, k - 1], M[i, k], M[i, k + 1])
            o.append(r[ax] + 0.5 * (a - c) / (a - 2 * b + c))
        else: o.append(float(r[ax]))
    return (i - R, j - R), o


def cfev(P, y, nv):
    """centred FEV: P,y (n,D), nv (D,) noise variance of y means"""
    P = P - P.mean(0); y = y - y.mean(0); return float(1 - (((P - y) ** 2).mean(0) - nv).sum() / (y.var(0) - nv).sum())


t1 = np.load('/home/user/work/exp_t1/t1_final.npz')
for mi, m in enumerate(MICE):
    for h in ['b5']:
        Z, mu, sd = load_train(m, h); g = G[m, h]
        print(f'\n=== {m} {h}: TRAIN sessions, held-out chars of fold {fold}. rows = readout a, cols = data session b : best (dy,dx) int | subpixel | FEV@best / FEV@0')
        for a in list(range(4)) + [4]:
            line = []
            for b in range(4):
                y = Z[b][te].mean(1); nv = ((Z[b][te] - y[:, None]) ** 2).sum((0, 1)) / (len(te) * 3) / 4
                M = np.array([[cfev(g[i, j, a], y, nv) for j in range(2 * R + 1)] for i in range(2 * R + 1)])
                bi, sp = subpix(M); line.append(f'({bi[0]:+d},{bi[1]:+d}) ({sp[0]:+.2f},{sp[1]:+.2f}) {M.max():.3f}/{M[R, R]:.3f}')
                if a == b or a == 4: np.save(f'/home/user/work/exp_enc2/raw/scanM_{tag}_{m}_r{a}_d{b}.npy', M)
            print(('shared' if a == 4 else f'read s{a + 1}'), ' | '.join(line), flush=True)
        print(f'=== {m} {h}: TASK-1 blocks (340 unseen chars, labels from exp_t1), block of session b vs readout a (train z-space, centred per feature)')
        gc = GC[m, h]
        for a in list(range(4)) + [4]:
            line = []
            for b in range(4):
                d = np.load(O + f't1_{m}_{b + 1}.npz'); z = (feat(d['X'], h) - mu[b]) / sd[b]; y = np.zeros((340, z.shape[-1]), np.float32); nv = 0
                y[t1['block_assign'][mi * 4 + b]] = z.mean(1); nv = z.var(1, ddof=1).mean(0) / 20
                M = np.array([[cfev(gc[i, j, a], y, nv) for j in range(2 * R + 1)] for i in range(2 * R + 1)])
                bi, sp = subpix(M); line.append(f'({bi[0]:+d},{bi[1]:+d}) ({sp[0]:+.2f},{sp[1]:+.2f}) {M.max():.3f}/{M[R, R]:.3f}')
                if a == b: np.save(f'/home/user/work/exp_enc2/raw/scanT1_{tag}_{m}_b{b}.npy', M)
            print(('shared' if a == 4 else f'read s{a + 1}'), ' | '.join(line), flush=True)
