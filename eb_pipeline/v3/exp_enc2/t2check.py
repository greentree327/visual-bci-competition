# Does the shift-aware encoder help Task-2-style decoding?  (2748-way, 4-trial rows, block z-scored on itself, labels never used
# for the target block).  Templates compared:
#   R  : raw pooled train-trial means of the source sessions (what the round-1 pipelines effectively use)
#   A0 : encoder only, shared readout, mean transform (no shift)
#   A  : encoder only, shared readout at the label-free ML-best integer shift (s5_{fs}_shift grid)
#   B0 : residual transfer at shift 0:  Enc_shared(c) + G * mean_s(Y_s(c) - Enc_s(c))
#   B  : residual transfer at the ML-best shift
# PROXY: each train session t in turn is the unlabeled target, sources = the other 3 sessions' means/residuals.
#   CAVEAT: the CNN (core + the average in the shared readout) was trained WITH session t's data (chars are cross-fitted, sessions
#   are not) -> A/B are optimistic w.r.t. a truly new session; R is honest.
# REAL: session 5, agreement with the public release's crisp rows (YARDSTICK ONLY, single run, nothing tuned on it).
import sys; sys.path.insert(0, '/home/user/work/exp_enc')
from common import *
REAL = int(sys.argv[1]) if len(sys.argv) > 1 else 0


def zs(F): return (F - F.mean((0, 1))) / (F.std((0, 1)) + 1e-6)


def decode(T, x, C, n, hv):
    Sg = torch.tensor((0.5 * C + 0.5 * np.diag(np.diag(C))) / n + np.diag(hv)); ev, V = torch.linalg.eigh(Sg); L = ((V / ev.sqrt()) @ V.T).float()
    t = torch.tensor(T - T.mean(0)).float() @ L; xw = torch.tensor(x).float() @ L
    LL = xw @ t.T - 0.5 * (t ** 2).sum(1)[None]
    return LL.argmax(1).numpy(), torch.logsumexp(LL - 0.5 * (xw ** 2).sum(1)[:, None], 1).mean().item()


def refidx(m):
    import csv
    off = 0 if m == "mice1" else 2748; r = -np.ones(2748, int)
    for row in csv.DictReader(open("/home/user/kaggle_ds/release/predictions_index.csv")):
        if row["sample_id"].startswith("test_task2_pic") and row["kind"] == "index":
            i = int(row["sample_id"].split("pic")[1]) - off
            if 0 <= i < 2748: r[i] = int(row["train_index"])
    return r


for m in MICE:
    s5 = np.load(f'/home/user/work/exp_enc2/s5_{m}.npz'); P = np.load(f'/home/user/work/exp_enc2/pred_{m}.npz')
    G5 = s5['s5_b5_shift']; cf = P['b5_cnn2_cf']; Z, _, _ = load_train(m, 'b5'); Y = Z.mean(2)        # [4,2748,D]
    res = Y - cf; nvar = np.stack([Z[s].var(1, ddof=1).mean(0) for s in range(4)])                   # per-trial noise var [4,D]
    h = np.maximum(np.mean([(res[s] ** 2).mean(0) - nvar[s] / 4 for s in range(4)], 0), 0.01)        # model-error variance
    blocks = [('train s%d' % (t + 1), t) for t in range(4)] if not REAL else [('SESSION 5', None)]
    for name, t in blocks:
        src = [s for s in range(4) if s != t]
        if t is None:
            d = np.load(O + f't2_{m}_5.npz'); F = zs(feat(d['X'], 'b5')); lab = refidx(m); keep = lab >= 0; perm = np.arange(2748)
        else:
            d = np.load(O + f'train_{m}_{t + 1}.npz'); o = np.argsort(d['y'], kind='stable'); F = zs(feat(d['X'][o], 'b5').reshape(2748, 4, -1))
            perm = np.random.default_rng(t).permutation(2748); F = F[perm]; lab = perm; keep = np.ones(2748, bool)
        x = F.mean(1); C = noise_cov(F); ns = 4 * len(src)
        # shared residual signal variance tau2 from cross-session products of source residuals (source sessions only)
        tau2 = np.maximum(np.mean([(res[a] * res[b]).mean(0) for a in src for b in src if a < b], 0), 0); sig = nvar[src].mean(0) / ns
        Gn = tau2 / (tau2 + sig); rbar = res[src].mean(0)
        # label-free choice of the integer shift by marginal likelihood (shared readout)
        ml = np.array([[decode(G5[i, j, 4].astype(np.float32), x, C, 4, h)[1] for j in range(7)] for i in range(7)])
        bi, bj = np.unravel_index(ml.argmax(), ml.shape)
        tpl = {'R raw source means': (Y[src].mean(0), sig + 0.2 * h),
               'A0 encoder shared, no shift': (G5[3, 3, 4].astype(np.float32), h),
               'A  encoder shared, ML shift': (G5[bi, bj, 4].astype(np.float32), h),
               'B0 residual transfer, no shift': (G5[3, 3, 4].astype(np.float32) + Gn * rbar, h * (1 - Gn) + 0.2 * h),
               'B  residual transfer, ML shift': (G5[bi, bj, 4].astype(np.float32) + Gn * rbar, h * (1 - Gn) + 0.2 * h)}
        out = []
        for k, (T, hv) in tpl.items():
            a, _ = decode(T, x, C, 4, hv); out.append(f'{k}: {(a[keep] == lab[keep]).mean():.3f}')
        print(f'{m} {name}: ML-best shift (dy,dx)=({bi - 3:+d},{bj - 3:+d}) | top-1 ' + ' | '.join(out) + (f' (n={keep.sum()} yardstick rows)' if t is None else ''), flush=True)
