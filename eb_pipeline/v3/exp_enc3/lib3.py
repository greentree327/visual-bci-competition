# ENC3 shared helpers (model loading, common-transform readout, label-free transform fit, grid files)
#  all  -> in_{mouse}.npz, s5in_{mouse}.npz   (seed-averaged all-char models)
#  nos4 -> s4blind_{mouse}.npz                (session-4-blind models; fake session 5 = train session 4)
#  rep3 -> rep3blind_{mouse}.npz              (repeat-3-blind models) + held-out-repeat FEV table
import sys, os, glob, time
os.environ.setdefault('NT', '1')
sys.path.insert(0, '/home/user/work/exp_enc'); sys.path.insert(0, '/home/user/work/exp_enc2')
from common import *
from cnn2 import Enc, split, shift, HEADS
torch.set_num_threads(NT)
OUT3 = '/home/user/work/exp_enc3/'; S = 4; R = 3; UL = list(MICE.values()); X = torch.tensor(IMG)[:, None]
# which model tags enter the ensemble of each mouse (decided on the repeat-blind check, see results.md)
USE = {'mice1': ['a48', 'b64'], 'mice2': ['a48', 'b64']}
if os.path.exists(OUT3 + 'use.txt'): USE = eval(open(OUT3 + 'use.txt').read())


def load(f):
    d = torch.load(f, weights_only=False); n = Enc(d['cfg']); n.load_state_dict(d['state']); n.eval(); return n


def corefeat(net):
    with torch.no_grad():
        return torch.cat([sum(net.core(shift(X[i:i + 256], a, b)) for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9 for i in range(0, 2748, 256)])


def readout_common(net, F_, mi, th):
    """all 5 readouts (sessions 1..4, shared = mean over active sessions) of mouse mi under ONE transform th(3,) -> [B,5,nu,9]"""
    u0 = sum(UL[:mi]); sl = slice(u0, u0 + UL[mi]); act = net.act
    with torch.no_grad():
        p = net.warp(F_, th).flatten(2) @ net.mask[sl].T          # B,C,U
        p = p.transpose(1, 2)                                                     # B,U,C
        o = []
        for si in list(range(S)) + [None]:
            w = net.W[sl] if si is None else net.W[sl] + net.dW[si, sl]
            y = torch.einsum('buk,ukt->but', torch.einsum('buc,ukc->buk', p, w), net.A[sl])
            o.append(y * net.g[act][:, sl].mean(0) + net.b[act][:, sl].mean(0) if si is None else y * net.g[si, sl] + net.b[si, sl])
    return torch.stack(o, 1)


def heads(y, mi):
    """[B,5,nu,9] -> {fs: [5,B,D]}"""
    return {'w4': y[..., :4].reshape(y.shape[0], y.shape[1], -1).transpose(0, 1), 'b5': y[..., 4:].reshape(y.shape[0], y.shape[1], -1).transpose(0, 1)}


def zs(F): return (F - F.mean((0, 1))) / (F.std((0, 1)) + 1e-6)


def whit(C, n, h):
    Sg = torch.tensor((0.5 * C + 0.5 * np.diag(np.diag(C))) / n + np.diag(h)); ev, V = torch.linalg.eigh(Sg); return ((V / ev.sqrt()) @ V.T).float()


def ml_score(T, x, Lw):
    t = (T - T.mean(0)) @ Lw; xw = x @ Lw; LL = xw @ t.T - 0.5 * (t ** 2).sum(1)[None]
    return torch.logsumexp(LL - 0.5 * (xw ** 2).sum(1)[:, None], 1).mean().item(), LL


def herr(m, act):
    """model-error variance per b5 feature from the exp_enc2 cross-fitted predictions (only used as the 'h' of the ML shift fit)"""
    Z, _, _ = load_train(m, 'b5'); cfp = np.load(f'/home/user/work/exp_enc2/pred_{m}.npz')['b5_cnn2_cf']
    return np.maximum(np.mean([((Z[s].mean(1) - cfp[s]) ** 2).mean(0) - Z[s].var(1, ddof=1).mean(0) / 4 for s in act], 0), 0.01)


def fit_delta(models, mi, x, Lw, start, labels=None, log=''):
    """coordinate search of delta=(dx,dy,logscale) rel. to the mean session transform, maximising the label-free marginal likelihood
    of rows x under the ensemble SHARED readout (b5)"""
    cache = {}

    def ev(d):
        key = tuple(np.round(d.numpy(), 3))
        if key not in cache:
            T = sum(readout_common(n, F_, mi, n.th[mi, n.act].mean(0).detach() + d)[:, 4, :, 4:].reshape(2748, -1) for n, F_ in models) / len(models)
            sc, LL = ml_score(T, x, Lw); cache[key] = (sc, float((LL.argmax(1).numpy() == labels).mean()) if labels is not None else float('nan'))
        return cache[key][0]
    cur = torch.as_tensor(start, dtype=torch.float32).clone(); z0 = ev(torch.zeros(3)); best = ev(cur); steps = [0.5, 0.5, 0.04]
    for it in range(3):
        for rnd in range(6):
            imp = False
            for ax in range(3):
                for sg in (1, -1):
                    while True:
                        c = cur.clone(); c[ax] += sg * steps[ax]; v = ev(c)
                        if v > best + 1e-5: best = v; cur = c; imp = True
                        else: break
            if not imp: break
        steps = [s_ / 2 for s_ in steps]
    kb = tuple(np.round(cur.numpy(), 3))
    print(f'{log} delta (dx,dy,logscale)=({cur[0]:+.3f},{cur[1]:+.3f},{cur[2]:+.3f}) ML gain over 0: {best - z0:.3f} nats/row; top1 at fit {cache[kb][1]:.3f} at 0 {cache[(0.0, 0.0, 0.0)][1]:.3f}; evals {len(cache)}', flush=True)
    return cur


def model_files(kind, m): return sorted(f for t in USE[m] for f in glob.glob(OUT3 + f"models/{kind}_{t}_s*.pt"))


def grid_files(models, mi, m, prefix, extra):
    """writes {prefix}_{m}.npz with {fs}_shift [7,7,5,2748,D] f16 (integer displacement dy,dx rel. to mean transform, scale 0) + extra"""
    nu = UL[mi]; mm = {fs: np.lib.format.open_memmap(OUT3 + f'tmp/{prefix}_{m}_{fs}.npy', 'w+', np.float16, (7, 7, 5, 2748, nu * NB[fs])) for fs in HEADS}
    t = time.time()
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            d = torch.tensor([dx, dy, 0.0]); y = sum(readout_common(n, F_, mi, n.th[mi, n.act].mean(0).detach() + d) for n, F_ in models) / len(models)
            for fs, v in heads(y, mi).items(): mm[fs][dy + R, dx + R] = v.numpy().astype(np.float16)
        print(f' {m} grid dy {dy} {time.time() - t:.0f}s', flush=True)
    np.savez(OUT3 + f'tmp/{prefix}_{m}.npz', **{f'{fs}_shift': mm[fs] for fs in HEADS}, **extra)
    os.replace(OUT3 + f'tmp/{prefix}_{m}.npz', OUT3 + f'{prefix}_{m}.npz')
    for fs in HEADS: del mm[fs]; os.remove(OUT3 + f'tmp/{prefix}_{m}_{fs}.npy')


def model_files(kind, m): return sorted(f for t in USE[m] for f in glob.glob(OUT3 + f'models/{kind}_{t}_s*.pt'))




def npz_append(path, arrays, tmp):
    """atomically add arrays to an existing (uncompressed) npz without loading it: copy -> append zip members -> replace"""
    import shutil, zipfile
    shutil.copy(path, tmp)
    with zipfile.ZipFile(tmp, 'a', allowZip64=True) as z:
        have = set(z.namelist())
        for k, v in arrays.items():
            assert k + '.npy' not in have, k
            with z.open(k + '.npy', 'w', force_zip64=True) as f: np.lib.format.write_array(f, np.asanyarray(v), allow_pickle=False)
    os.replace(tmp, path)
