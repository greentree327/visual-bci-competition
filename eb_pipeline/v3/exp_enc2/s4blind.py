# HONEST held-out-SESSION proxy for Task 2: model 'nos4' never saw any session-4 response (train rows and T1 rows of session 4
# excluded from the loss); all 2748 chars are in-sample for sessions 1-3 (as in the real Task 2, where sessions 1-4 are known).
# Target = train session 4 treated as unlabeled (4-trial rows, z-scored on itself). 2748-way top-1.
import sys; sys.path.insert(0, '/home/user/work/exp_enc'); sys.path.insert(0, '/home/user/work/exp_enc2')
from predict import *
from common import *
from t2check_util import decode, zs
MODEL = sys.argv[1] if len(sys.argv) > 1 else 'nos4_f-1_s0'; PREFIX = sys.argv[2] if len(sys.argv) > 2 else 's4blind'
net = load_models(f'/home/user/work/exp_enc2/models/{MODEL}.pt')[0]; X = torch.tensor(IMG)[:, None]; R = 3; act = net.act; print('active sessions', act)
with torch.no_grad():
    F_ = torch.cat([sum(net.core(shift(X[i:i + 256], a, b)) for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9 for i in range(0, 2748, 256)])
    own = split(net.readout(F_))                                   # per-session readouts with own transforms (in-sample)
    grid = {}; sv = {}
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            d = torch.zeros(2, 3); d[:, 0] = dx; d[:, 1] = dy
            full = split(net.readout(F_, common_th=net.th[:, act].mean(1) + d)); grid[dy, dx] = {k: v[:, 4].numpy() for k, v in full.items()}
            for k, v in full.items(): sv.setdefault(k, np.zeros((7, 7, 5, 2748, v.shape[-1]), np.float16))[dy + R, dx + R] = v.numpy().transpose(1, 0, 2)
for m in MICE:
    np.savez(f'/home/user/work/exp_enc2/{PREFIX}_{m}.npz', active_sessions=np.array(act), model=MODEL, **{f'{h}_shift': sv[m, h] for h in HEADS}, **{f'{h}_own': own[m, h].numpy().transpose(1, 0, 2).astype(np.float32) for h in HEADS})
    if len(act) == 4: continue
    Z, _, _ = load_train(m, 'b5'); Y = Z.mean(2); E = own[m, 'b5'].numpy().transpose(1, 0, 2)       # [4,2748,D]
    res = Y[act] - E[act]; nvar = np.stack([Z[s].var(1, ddof=1).mean(0) for s in act])
    cfp = np.load(f'/home/user/work/exp_enc2/pred_{m}.npz')['b5_cnn2_cf']                           # only for the model-error variance h
    h = np.maximum(np.mean([((Y[s] - cfp[s]) ** 2).mean(0) - Z[s].var(1, ddof=1).mean(0) / 4 for s in act], 0), 0.01)
    d = np.load(O + f'train_{m}_4.npz'); o = np.argsort(d['y'], kind='stable'); F = zs(feat(d['X'][o], 'b5').reshape(2748, 4, -1))
    perm = np.random.default_rng(3).permutation(2748); F = F[perm]; x = F.mean(1); C = noise_cov(F); ns = 4 * len(act)
    tau2 = np.maximum(np.mean([(res[a] * res[b]).mean(0) for a in range(len(act)) for b in range(len(act)) if a < b], 0), 0); sig = nvar.mean(0) / ns
    Gn = tau2 / (tau2 + sig); rbar = res.mean(0)
    ml = np.array([[decode(grid[i, j][m, 'b5'], x, C, 4, h)[1] for j in range(-R, R + 1)] for i in range(-R, R + 1)]); bi, bj = np.unravel_index(ml.argmax(), ml.shape)
    T0 = grid[0, 0][m, 'b5']; Tb = grid[bi - R, bj - R][m, 'b5']
    tpl = {'R raw means s1-3': (Y[act].mean(0), sig + 0.2 * h), 'A0 enc shared no shift': (T0, h), 'A enc shared ML shift': (Tb, h),
           'B0 enc+residual no shift': (T0 + Gn * rbar, h * (1 - Gn) + 0.2 * h), 'B enc+residual ML shift': (Tb + Gn * rbar, h * (1 - Gn) + 0.2 * h),
           'M memorised: mean of in-sample session readouts s1-3 (own transforms) + residual = EB of raw means': (E[act].mean(0) + Gn * rbar, h * (1 - Gn) + 0.2 * h)}
    out = []
    for k, (T, hv) in tpl.items():
        a, _ = decode(T, x, C, 4, hv); out.append(f'{k}: {(a == perm).mean():.3f}')
    print(f'{m} session 4 (blind): label-free ML shift (dy,dx)=({bi - R:+d},{bj - R:+d}), ML gain vs 0 {ml.max() - ml[R, R]:.3f} | top-1 ' + ' | '.join(out), flush=True)
