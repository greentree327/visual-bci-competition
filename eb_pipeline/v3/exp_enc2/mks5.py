# Session-5 (Task 2) predictions from the cross-fitted STN models + label-free fit of the session-5 transform.
# usage: mks5.py TAG SEEDS(0,1)  [validate=1]
# Every char is predicted only by fold models that never saw it. All 5 readouts (sessions 1-4, shared) are evaluated with ONE common
# transform th = mean_s(th_s) + delta, delta = (dx right px, dy down px, log-scale): feature-map warp exactly as used in training.
import sys; sys.path.insert(0, '/home/user/work/exp_enc'); sys.path.insert(0, '/home/user/work/exp_enc2')
from predict import *
from common import *
import time
tag = sys.argv[1]; seeds = [int(x) for x in sys.argv[2].split(',')]; VAL = int(sys.argv[3]) if len(sys.argv) > 3 else 1
OUT2 = '/home/user/work/exp_enc2/'; X = torch.tensor(IMG)[:, None]; S = 4
MODELS = []       # (net, te, TTA-averaged core features of te)
for f in range(5):
    te = np.flatnonzero(FOLDS == f)
    for sd in seeds:
        p = OUT2 + f'models/{tag}_f{f}_s{sd}.pt'
        if not os.path.exists(p): continue
        net = load_models(p)[0]
        with torch.no_grad(): F_ = sum(net.core(shift(X[te], dy, dx)) for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9
        MODELS.append((net, te, F_))
    print('core feats fold', f, flush=True)
nper = {f: sum(1 for n, te, _ in MODELS if te[0] == np.flatnonzero(FOLDS == f)[0]) for f in range(5)}; print('models per fold', nper)


def templates(delta, mi=None):
    """delta: tensor [mice,3] -> tensor [2748, 5, U, TT] cross-fitted, all readouts under the common transform mean(th)+delta"""
    out = torch.zeros(2748, 5, sum(MICE.values()), 9)
    with torch.no_grad():
        for net, te, F_ in MODELS:
            out[te] += net.readout(F_, common_th=net.th[:, net.act].mean(1) + delta) / nper[int(FOLDS[te[0]])]
    return out


def shared_b5(mi, d):
    """fast path: shared readout, b5 head, one mouse, transform mean(th)+d -> [2748, D]"""
    UL = list(MICE.values()); u0 = sum(UL[:mi]); sl = slice(u0, u0 + UL[mi]); out = torch.zeros(2748, UL[mi] * 5)
    with torch.no_grad():
        for net, te, F_ in MODELS:
            ff = net.warp(F_, net.th[mi, net.act].mean(0) + d).flatten(2); p = torch.einsum('bcp,up->buc', ff, net.mask[sl])
            y = torch.einsum('buk,ukt->but', torch.einsum('buc,ukc->buk', p, net.W[sl]), net.A[sl]) * net.g[net.act][:, sl].mean(0) + net.b[net.act][:, sl].mean(0)
            out[te] += y[:, :, 4:9].reshape(len(te), -1) / nper[int(FOLDS[te[0]])]
    return out


def msplit(T):
    return {k: v for k, v in split(T).items()}     # (m,h) -> [2748,5,D]


def ml_score(Tm, x, Lw, b):
    """Tm [N,D] templates, x [M,D] rows, Lw whitening [D,D] -> mean_i logsumexp_c loglik (up to const)"""
    t = (Tm - Tm.mean(0)) * b; tw = t @ Lw; xw = x @ Lw
    LL = xw @ tw.T - 0.5 * (tw ** 2).sum(1)[None] - 0.5 * (xw ** 2).sum(1)[:, None]
    return torch.logsumexp(LL, 1).mean().item(), LL


def zs(F): return (F - F.mean((0, 1))) / (F.std((0, 1)) + 1e-6)


def whit(F, h):
    C = noise_cov(F); Sg = torch.tensor((0.5 * C + 0.5 * np.diag(np.diag(C))) / F.shape[1] + np.diag(h)); ev, V = torch.linalg.eigh(Sg)
    return ((V / ev.sqrt()) @ V.T).float()


def fit_delta(mi, m, x, Lw, b, labels=None, log='', start=None, levels=3):
    """coordinate search of delta for mouse mi (shared readout), maximising the label-free marginal likelihood"""
    cur = torch.zeros(2, 3); cache = {}
    if start is not None: cur[mi] = start

    def ev(d):
        key = tuple(np.round(d.numpy(), 3))
        if key not in cache:
            sc, LL = ml_score(shared_b5(mi, d), x, Lw, b)
            acc = float((LL.argmax(1).numpy() == labels).mean()) if labels is not None else float('nan'); cache[key] = (sc, acc)
        return cache[key][0]
    ev(torch.zeros(3)); best = ev(cur[mi]); steps = [1.0, 1.0, 0.08] if start is None else [0.5, 0.5, 0.04]
    for it in range(levels):
        for rnd in range(6):
            imp = False
            for ax in range(3):
                for sg in (+1, -1):
                    while True:
                        c = cur[mi].clone(); c[ax] += sg * steps[ax]; v = ev(c)
                        if v > best + 1e-5: best = v; cur[mi] = c; imp = True
                        else: break
            if not imp: break
        steps = [s_ / 2 for s_ in steps]
    k0 = (0.0, 0.0, 0.0); kb = tuple(np.round(cur[mi].numpy(), 3))
    print(f'{log} delta (dx,dy,logscale) = ({cur[mi][0]:+.2f},{cur[mi][1]:+.2f},{cur[mi][2]:+.3f})  ML gain over delta=0: {best - cache[k0][0]:.3f} nats/row; '
          f'top1 2748-way encoder-only at fit {cache[kb][1]:.3f} at 0 {cache[k0][1]:.3f}; evals {len(cache)}', flush=True)
    return cur[mi].clone()


res = {}
T0 = msplit(templates(torch.zeros(2, 3)))
for mi, m in enumerate(MICE):
    Z, mu, sd = load_train(m, 'b5')
    # calibration slope b / model error h per feature from the cross-fitted per-session predictions (raw files)
    cf = np.zeros((4, 2748, Z.shape[-1]), np.float32)
    for f in range(5):
        fl = [OUT2 + f'raw/{tag}_f{f}_s{sd_}.npz' for sd_ in seeds if os.path.exists(OUT2 + f'raw/{tag}_f{f}_s{sd_}.npz')]
        cf[:, FOLDS == f] = np.mean([np.load(x)[f'te_{m}_b5'] for x in fl], 0)
    bs = []; hs = []
    for s in range(S):
        y = Z[s].mean(1); y = y - y.mean(0); nv = Z[s].var(1, ddof=1).mean(0) / 4; p = cf[s] - cf[s].mean(0)
        k = 0.2 * np.median((p * p).sum(0)); b = ((p * y).sum(0) + k) / ((p * p).sum(0) + k)      # slope shrunk to 1 (unstable for near-silent features)
        bs.append(b); hs.append(np.maximum(((y - b * p) ** 2).mean(0) - nv, 0.01))
    b = torch.tensor(np.mean(bs, 0).astype(np.float32)); h = np.mean(hs, 0)
    print(f'\n=== {m}: slope mean {b.mean():.2f} median {b.median():.2f} min {b.min():.2f} max {b.max():.2f}; model-error var {h.mean():.3f}', flush=True)
    thm = np.mean([n.th.detach().numpy()[mi] for n, _, _ in MODELS], 0)      # [S,3]
    print(' learned session transforms (dx,dy,logscale) relative to their mean:', np.round(thm - thm.mean(0), 2).tolist())
    if VAL:
        for s in range(S):
            d = np.load(O + f'train_{m}_{s + 1}.npz'); o = np.argsort(d['y'], kind='stable'); F = zs(feat(d['X'][o], 'b5').reshape(2748, 4, -1))
            perm = np.random.default_rng(s).permutation(2748); x = torch.tensor(F.mean(1)[perm])
            fit_delta(mi, m, x, whit(F, h), b, labels=perm, log=f' train s{s + 1} as unlabeled (true rel. transform {np.round(thm[s] - thm.mean(0), 2).tolist()}):')
    d = np.load(O + f't2_{m}_5.npz'); F = zs(feat(d['X'], 'b5')); x = torch.tensor(F.mean(1)); Lw = whit(F, h)
    res[m] = fit_delta(mi, m, x, Lw, b, log=' SESSION 5:')
    for hf in range(2): fit_delta(mi, m, x[hf::2], Lw, b, log=f'   half {hf} (started at the full fit):', start=res[m], levels=2)
delta = torch.stack([res[m] for m in MICE])
Tf = msplit(templates(delta))
# integer-shift grid (scale as fitted and scale 0) relative to the mean transform
R = 3; G = {k: np.zeros((2 * R + 1, 2 * R + 1, 5, 2748, v.shape[-1]), np.float16) for k, v in Tf.items()}
t = time.time()
for dy in range(-R, R + 1):
    for dx in range(-R, R + 1):
        dd = torch.zeros(2, 3); dd[:, 0] = dx; dd[:, 1] = dy; dd[:, 2] = delta[:, 2]
        for k, v in msplit(templates(dd)).items(): G[k][dy + R, dx + R] = v.numpy().transpose(1, 0, 2).astype(np.float16)
    print('grid dy', dy, '%.0fs' % (time.time() - t), flush=True)
for mi, m in enumerate(MICE):
    sv = {'delta_fit': delta[mi].numpy(), 'delta_doc': 'dx right px, dy down px, log-scale; relative to the mean session transform', 'folds': FOLDS}
    for h in HEADS:
        sv[f's5_{h}_fit'] = Tf[m, h].numpy().transpose(1, 0, 2).astype(np.float32)          # [5,2748,D]
        sv[f's5_{h}_zero'] = T0[m, h].numpy().transpose(1, 0, 2).astype(np.float32)         # delta = 0
        sv[f's5_{h}_shift'] = G[m, h]                                                         # [dy+3, dx+3, 5, 2748, D], scale = fitted
    np.savez(OUT2 + f's5_{m}.npz', **sv)
print('saved')
