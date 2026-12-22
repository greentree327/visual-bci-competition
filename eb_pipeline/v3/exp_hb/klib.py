# Self-contained SiClink encoder library for Kaggle GPU kernels (and local CPU checks).
#   prep (raw competition files -> 5-ms count cache -> z-scored w4/b5 features, noise covariances, T1 targets), exactly as
#   work/prep.py + exp_enc/common.py + exp_enc/mkcache.py; model/training = exp_enc2/cnn2.py (+ exp_enc3/cnn3.py REPX);
#   exports = exp_enc2 predict/mks5/s4blind conventions.
# usage: python klib.py main config.json | python klib.py worker WID jobs.json
import os, sys, json, time, hashlib, subprocess, glob
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = os.environ.get('SIC_DATA', '/kaggle/input/competitions/siclink-mouse-visual-reconstruction-bci-challenge/siclink_chinese_character_decoding_dataset/')
WK = os.environ.get('SIC_WORK', '/kaggle/working/'); TMP = os.environ.get('SIC_TMP', '/tmp/sic/')
if not os.path.exists(ROOT + 'train/pictures.npz'):      # competition mount point differs between Kaggle images/accounts: locate it
    _c = sorted(glob.glob('/kaggle/input/**/train/pictures.npz', recursive=True), key=len)
    if _c: ROOT = _c[0][:-len('train/pictures.npz')]
HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
MICE_ALL = {'mice1': 134, 'mice2': 78}; MIDX = {m: i for i, m in enumerate(MICE_ALL)}
MICE = {m: MICE_ALL[m] for m in os.environ.get('SIC_MICE', 'mice1,mice2').split(',')}      # SIC_MICE=mice2: local smoke runs only
# b10 = exp_enc definition: 40-60,60-80,80-100,100-125,125-145,145-165,165-185,185-210,210-230,230-250 ms (nested in the b5 bins)
FS = {'w4': ([9, 19, 29, 39, 50], 0.0), 'b5': ([8, 16, 25, 33, 42, 50], 0.375), 'b10': ([8, 12, 16, 20, 25, 29, 33, 37, 42, 46, 50], 0.375)}
NB = {k: len(v[0]) - 1 for k, v in FS.items()}
HEADS = os.environ.get('SIC_HEADS', 'w4,b5,b10').split(',')      # union of heads prepared; each model has its own cfg['HEADS']
UL = list(MICE.values()); U = sum(UL); S = 4


def emb():
    return np.load(HERE + 'emb.npz')


# ----------------------------------------------------------------------------------------------------------------- prep
def load_raw(p, nu, bins=50):
    d = np.load(ROOT + p); tp = d['trial_ptr']; ss = d['spike_samples']; ui = d['unit_index']
    nt = len(tp) - 1; tr = np.repeat(np.arange(nt), np.diff(tp))
    b = np.minimum(ss // (7500 // bins), bins - 1)
    X = np.zeros((nt, nu, bins), np.uint8); np.add.at(X, (tr, ui, b), 1)
    ids = np.array([int(s.split('pic')[1]) for s in d['sample_ids']])
    return X, ids, (d['target'] if 'target' in d.files else None)


def feat(X, fs):
    """X [...,units,50] uint8 counts in 5 ms bins -> [...,units*nb] float32 (index = unit*nb+bin), NOT z-scored"""
    e, off = FS[fs]; Xf = X.astype(np.float32)
    return np.sqrt(np.stack([Xf[..., a:b].sum(-1) for a, b in zip(e[:-1], e[1:])], -1) + off).reshape(*X.shape[:-2], -1)


def noise_cov(Zs):
    N, R, D = Zs.shape; r = (Zs - Zs.mean(1, keepdims=True)).reshape(-1, D).astype(np.float64)
    return r.T @ r / (N * (R - 1))


def sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def prep():
    """writes TMP/ Z_{m}_{h}.npy [4,2748,4,D] (z-scored per session), stat, C_{m}_{h}.npy [5,4,D,D], T1Y_{m}_{h}.npy [340,4,D],
    t2_{m}.npy (session-5 counts [2748,4,nu,50]), img.npy, cand.npy; returns dict of checks"""
    os.makedirs(TMP, exist_ok=True); E = emb(); FOLDS = E['folds'].astype(int); chk = {}; t0 = time.time()
    img = (np.load(ROOT + 'train/pictures.npz')['images'] >= 128).astype(np.float32); np.save(TMP + 'img.npy', img)
    cand = np.unpackbits(E['cand_bits'])[:340 * 4096].reshape(340, 64, 64).astype(np.float32); np.save(TMP + 'cand.npy', cand)
    chk['img_sha'] = sha(img.astype(np.uint8)); chk['cand_sha'] = sha(cand.astype(np.uint8))
    for m, nu in MICE.items():
        mi = MIDX[m]; Xtr = []; Xt1 = []
        for s in range(1, 5):
            X, ids, y = load_raw(f'train/{m}/session{s}.npz', nu); o = np.argsort(y, kind='stable')
            assert (y[o].reshape(2748, 4) == np.arange(2748)[:, None]).all()
            chk[f'X_train_{m}_{s}_sha'] = sha(X); Xtr.append(X[o].reshape(2748, 4, nu, 50))
            X, ids, _ = load_raw(f'test/task1/{m}/session{s}.npz', nu); chk[f'X_t1_{m}_{s}_sha'] = sha(X)
            assert (ids == E['block_ids'][mi * 4 + s - 1]).all(); Xt1.append(X.reshape(340, 20, nu, 50))
        for h in HEADS:
            Z = np.stack([feat(x, h) for x in Xtr]); mu = Z.mean((1, 2)); sd = Z.std((1, 2)) + 1e-6
            Z = ((Z - mu[:, None, None]) / sd[:, None, None]).astype(np.float32)
            np.save(TMP + f'Z_{m}_{h}.npy', Z); np.savez(TMP + f'stat_{m}_{h}.npz', mu=mu, sd=sd)
            Sn, N, R, D = Z.shape; C = np.zeros((5, Sn, D, D), np.float32)
            for s in range(Sn):
                r = torch.tensor(Z[s] - Z[s].mean(1, keepdims=True))
                G = torch.stack([torch.einsum('nrd,nre->de', r[torch.tensor(FOLDS == f)], r[torch.tensor(FOLDS == f)]) for f in range(5)])
                for f in range(5): C[f, s] = ((G.sum(0) - G[f]) / ((FOLDS != f).sum() * (R - 1))).numpy()
            np.save(TMP + f'C_{m}_{h}.npy', C)
            Y1 = np.zeros((340, S, D), np.float32)
            for s in range(S): Y1[E['block_assign'][mi * 4 + s], s] = ((feat(Xt1[s], h) - mu[s]) / sd[s]).mean(1)
            np.save(TMP + f'T1Y_{m}_{h}.npy', Y1)
            sl = Z[:, ::97, :, ::13]; ref = E[f'zslice_{m}_{h}'] if f'zslice_{m}_{h}' in E.files else None
            chk[f'Z_{m}_{h}_sha'] = sha(Z); chk[f'Z_{m}_{h}_sum'] = float(Z.astype(np.float64).sum()); chk[f'Z_{m}_{h}_abs'] = float(np.abs(Z).astype(np.float64).sum())
            chk[f'T1Y_{m}_{h}_abs'] = float(np.abs(Y1).astype(np.float64).sum()); chk[f'C_{m}_{h}_abs'] = float(np.abs(C).astype(np.float64).sum())
            if ref is not None: chk[f'Z_{m}_{h}_slice_maxdiff'] = float(np.abs(sl - ref).max())
        print('prep', m, '%.0fs' % (time.time() - t0), flush=True)
    for k in E.files:
        if k.startswith('ref_'):
            kk = k[4:]
            if kk not in chk: continue
            v = E[k]; ok = (str(v) == chk[kk]) if v.dtype.kind == 'U' else bool(abs(float(v) - chk[kk]) <= 1e-6 * abs(float(v)) + 1e-6)
            chk['match_' + kk] = ok
            if not ok: print('PREP MISMATCH', kk, v, chk[kk], flush=True)
    nm = [k for k in chk if k.startswith('match_')]
    print(f'prep checks vs local cache: {sum(chk[k] for k in nm)}/{len(nm)} match; slice maxdiff', {k: v for k, v in chk.items() if 'maxdiff' in k}, flush=True)
    return chk


# ---------------------------------------------------------------------------------------------------------------- model
def bn(c): return nn.BatchNorm2d(c)


class Res(nn.Module):
    def __init__(s, c):
        super().__init__(); s.a = nn.Conv2d(c, c, 3, 1, 1); s.b = nn.Conv2d(c, c, 3, 1, 1); s.n1 = bn(c); s.n2 = bn(c)

    def forward(s, x): return F.elu(x + s.n2(s.b(F.elu(s.n1(s.a(x))))))


class Enc(nn.Module):       # verbatim exp_enc2/cnn2.Enc (device-agnostic)
    def __init__(s, cfg):
        super().__init__()
        s.cfg = cfg; CH = cfg['CH']; K = cfg['K']; s.heads = cfg['HEADS']; TT = sum(NB[h] for h in s.heads); s.act = [i for i in range(S) if i != cfg.get('SKIP', -1)]
        if cfg['ARCH'] == 'a':
            c1 = CH // 3; c2 = 2 * CH // 3
            s.core = nn.Sequential(nn.Conv2d(1, c1, 9, 2, 4), bn(c1), nn.ELU(), nn.Conv2d(c1, c2, 5, 1, 2), bn(c2), nn.ELU(), nn.AvgPool2d(2),
                                   nn.Conv2d(c2, CH, 5, 1, 2), bn(CH), nn.ELU(), nn.Conv2d(CH, CH, 3, 1, 1), bn(CH), nn.ELU(), Res(CH))
        else:
            c1 = CH // 4; c2 = CH // 2
            s.core = nn.Sequential(nn.Conv2d(1, c1, 9, 2, 4), bn(c1), nn.ELU(), nn.Conv2d(c1, c2, 7, 1, 3), bn(c2), nn.ELU(), nn.AvgPool2d(2),
                                   nn.Conv2d(c2, CH, 5, 1, 2), bn(CH), nn.ELU(), nn.Conv2d(CH, CH, 5, 1, 2), bn(CH), nn.ELU(), Res(CH), Res(CH))
        s.mask = nn.Parameter(torch.randn(U, 256) * 0.03)
        s.dM = nn.Parameter(torch.zeros(S, U, 256)) if cfg['MD'] > 0 else None
        s.W = nn.Parameter(torch.randn(U, K, CH) * 0.1); s.dW = nn.Parameter(torch.zeros(S, U, K, CH))
        s.A = nn.Parameter(torch.randn(U, K, TT) * 0.3)
        s.g = nn.Parameter(torch.ones(S, U, TT)); s.b = nn.Parameter(torch.zeros(S, U, TT))
        s.b1 = nn.Parameter(torch.zeros(S, U, TT))
        s.th = nn.Parameter(torch.zeros(len(UL), S, 6 if cfg['STN'] == 2 else 3)) if cfg['STN'] else None
        s.th1 = nn.Parameter(torch.zeros(len(UL), S, 3)) if cfg.get('T1X', 0) == 2 else None

    def warp(s, f, th):
        sc = torch.exp(th[2]); t = th[:2] * (2 / 64)
        A = torch.stack([torch.stack([1 / sc, th[2] * 0, -t[0] / sc]), torch.stack([th[2] * 0, 1 / sc, -t[1] / sc])])
        grid = F.affine_grid(A[None].expand(f.shape[0], 2, 3), f.shape, align_corners=False)
        return F.grid_sample(f, grid, mode='bilinear', padding_mode='border', align_corners=False)

    def forward(s, x, shared=False, th_override=None):
        return s.readout(s.core(x), shared, th_override)

    def readout(s, f, shared=False, th_override=None, common_th=None, mice=None):
        """f = core features B,C,16,16 -> B,S,U,TT. common_th [mice,3]: all readouts (4 sessions + shared -> B,5,U,TT) under one transform.
        mice: optional list of mouse indices (output units restricted to them)"""
        outs = []; u0 = 0
        for mi, nu in enumerate(UL):
            sl = slice(u0, u0 + nu); u0 += nu; o = []
            if mice is not None and mi not in mice: continue
            if common_th is not None: ff_c = s.warp(f, common_th[mi]).flatten(2)
            for si in (list(range(S)) + [None] if common_th is not None else [None] if shared else range(S)):
                if common_th is not None: ff = ff_c
                else:
                    th = None
                    if th_override is not None: th = th_override[mi] if si is None else th_override[mi, si]
                    elif s.th is not None: th = s.th[mi, s.act].mean(0) if si is None else s.th[mi, si]
                    ff = (f if th is None else s.warp(f, th)).flatten(2)
                mk = s.mask[sl]
                p = torch.einsum('bcp,up->buc', ff, mk)
                w = s.W[sl] if si is None else s.W[sl] + s.dW[si, sl]
                z = torch.einsum('buc,ukc->buk', p, w)
                y = torch.einsum('buk,ukt->but', z, s.A[sl])
                y = y * s.g[s.act][:, sl].mean(0) + s.b[s.act][:, sl].mean(0) if si is None else y * s.g[si, sl] + s.b[si, sl]
                o.append(y)
            outs.append(torch.stack(o, 1))
        return torch.cat(outs, 2)

    def reg(s):
        return s.cfg['L1'] * s.mask.abs().sum(1).mean() + s.cfg['DW'] * s.dW.pow(2).sum((2, 3)).mean()


def split(out, heads, mice=None):
    """B,S,U,TT -> dict (m,h)-> B,S,D   (heads = the model's cfg['HEADS'])"""
    d = {}; u0 = 0
    for mi, (m, nu) in enumerate(MICE.items()):
        if mice is not None and mi not in mice: continue
        t0 = 0
        for h in heads:
            d[m, h] = out[:, :, u0:u0 + nu, t0:t0 + NB[h]].reshape(out.shape[0], out.shape[1], -1); t0 += NB[h]
        u0 += nu
    return d


def shift(x, dy, dx): return torch.roll(x, (dy, dx), (2, 3))


def mkcfg(job):
    return dict(CH=job['ch'], K=job.get('k', 4), HEADS=job.get('heads', ['w4', 'b5']), WHITE=0.4, DW=0.3, STN=1, MD=0.0, T1X=2, T1W=2.0, AUG=1, ARCH=job['arch'], L1=1e-3, TLR=10.0,
                SKIP=job.get('skip', -1), REPX=job.get('repx', -1))


def fev(P, Zs, te):
    y = Zs[te].mean(1); R = Zs.shape[1]; nv = ((Zs[te] - y[:, None]) ** 2).sum((0, 1)) / (len(te) * (R - 1)) / R
    mse = ((P - y) ** 2).mean(0); sv = y.var(0) - nv
    return float(1 - (mse - nv).sum() / sv.sum())


def corefeat(net, X, bs=512):
    """9-shift TTA-averaged core features (identical to averaging the outputs: warp + readout are linear in the features)"""
    with torch.no_grad():
        return torch.cat([sum(net.core(shift(X[i:i + bs], a, b)) for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9 for i in range(0, len(X), bs)])


def train(job, dev, log=print):
    """job: tag arch ch fold(-1 = all chars) seed ep [skip] [repx] [maxep]"""
    cfg = mkcfg(job); fold = job['fold']; seed = job['seed']; EP = job['ep']; FOLDS = emb()['folds'].astype(int); REPX = cfg['REPX']
    tr = np.flatnonzero(FOLDS != fold); te = np.flatnonzero(FOLDS == fold); keep = [r for r in range(4) if r != REPX]
    torch.manual_seed(seed); np.random.seed(seed)
    Y = {}; Wh = {}; Y1 = {}; HD = cfg['HEADS']
    for h in HD:
        for m in MICE:
            Z = np.load(TMP + f'Z_{m}_{h}.npy'); Y[m, h] = torch.tensor(Z[:, :, keep].mean(2).transpose(1, 0, 2).copy()).to(dev)
            Y1[m, h] = torch.tensor(np.load(TMP + f'T1Y_{m}_{h}.npy')).to(dev)
            CC = np.load(TMP + f'C_{m}_{h}.npy'); CC = (CC[fold] if 0 <= fold < 5 else CC.mean(0)).astype(np.float64); ws = []
            for s in range(S):
                C = CC[s]; dg = np.diag(np.diag(C)); W_ = cfg['WHITE']
                ev, V = torch.linalg.eigh(torch.tensor(W_ * C + (1 - W_) * dg)); ws.append(((V / ev.sqrt()) @ V.T).numpy())
            Wh[m, h] = torch.tensor(np.stack(ws), dtype=torch.float32).to(dev); del Z
    net = Enc(cfg).to(dev); X = torch.tensor(np.load(TMP + 'img.npy'))[:, None].to(dev); XC = torch.tensor(np.load(TMP + 'cand.npy'))[:, None].to(dev)
    items = np.concatenate([tr, 2748 + np.arange(340)]); nbat = (len(items) + 63) // 64
    pg = [{'params': [p for n_, p in net.named_parameters() if n_ not in ('th', 'th1')]}, {'params': [net.th1], 'weight_decay': 0.0}, {'params': [net.th], 'weight_decay': 0.0}]
    mlr = [3e-3, 3e-3 * cfg['TLR'], 3e-3 * cfg['TLR']]
    opt = torch.optim.AdamW(pg, 3e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, mlr, total_steps=EP * nbat)
    t0 = time.time(); curve = []

    def wloss(p, y, W):
        r = torch.einsum('bsd,sde->bse', p - y, W)
        r = 2 * F.huber_loss(r, torch.zeros_like(r), reduction='none', delta=1.0) if job.get('loss') == 'huber' else r.pow(2)
        return r.mean(2)[:, net.act].mean(1)

    for ep in range(min(EP, job.get('maxep', EP))):
        net.train(); pm = np.random.permutation(items); tot = torch.zeros((), device=dev); tota = torch.zeros((), device=dev); na_tot = 0
        for i in range(0, len(items), 64):
            idx = pm[i:i + 64]; a = torch.tensor(idx[idx < 2748], device=dev); c = torch.tensor(idx[idx >= 2748] - 2748, device=dev)
            dy, dx = np.random.randint(-1, 2, 2)
            xb = torch.cat([X[a], XC[c]]); na = len(a); loss = 0; la = 0
            f = net.core(shift(xb, int(dy), int(dx)))
            out = torch.cat([net.readout(f[:na]), net.readout(f[na:], th_override=net.th + net.th1) + net.b1[None]]) if len(c) else net.readout(f)
            o = split(out, HD)
            for (m, h), p in o.items():
                l0 = wloss(p[:na], Y[m, h][a], Wh[m, h]).sum(); l = l0; la = la + l0.detach() / len(o)
                if len(c): l = l + cfg['T1W'] * wloss(p[na:], Y1[m, h][c], Wh[m, h]).sum()
                loss = loss + l / (na + cfg['T1W'] * len(c))
            loss = loss / len(o); tot += loss.detach() * len(idx); tota += la; na_tot += na
            opt.zero_grad(); (loss + net.reg()).backward(); opt.step(); sched.step()
        curve.append((tot.item() / len(items), tota.item() / na_tot))
        if ep % 10 == 0 or ep == EP - 1 or ep < 3:
            ths = ' th ' + np.array2string(net.th.detach().cpu().numpy().reshape(len(UL) * S, -1), precision=2, separator=',').replace('\n', '') if ep % 20 == 0 or ep == EP - 1 else ''
            log(f'{job["tag"]} ep {ep} loss {curve[-1][0]:.4f} trainchar {curve[-1][1]:.4f} {time.time() - t0:.0f}s{ths}')
    net.eval(); res = {'tag': job['tag'], 'sec': time.time() - t0, 'curve': curve}
    os.makedirs(TMP + 'models', exist_ok=True)       # models stay in TMP: the kernel exports results.json only
    torch.save({'cfg': cfg, 'state': {k: v.cpu() for k, v in net.state_dict().items()}, 'fold': fold, 'seed': seed, 'ep': EP, 'curve': np.array(curve), 'job': job}, TMP + f'models/{job["tag"]}.pt')
    # quick report: held-out-char FEV (fold models), in-sample fit FEV / held-out-repeat FEV (all-char models)
    with torch.no_grad():
        idx = te if len(te) else np.arange(2748); own = split(net.readout(corefeat(net, X[torch.tensor(idx, device=dev)])), HD)
    for m in MICE:
        for h in HD:
            Z = np.load(TMP + f'Z_{m}_{h}.npy'); P = own[m, h].cpu().numpy().transpose(1, 0, 2)
            if len(te): res[f'fev_{m}_{h}'] = [fev(P[s], Z[s], te) for s in range(S)]
            else:
                fit = []; ho = []
                for s in range(S):
                    nv1 = Z[s].var(1, ddof=1).mean(0); yk = Z[s][:, keep].mean(1); sv = (Z[s].mean(1).var(0) - nv1 / 4).sum()
                    fit.append(float(1 - (((P[s] - yk) ** 2).mean(0) - nv1 / len(keep)).sum() / sv))
                    if REPX >= 0: ho.append(float(1 - (((P[s] - Z[s][:, REPX]) ** 2).mean(0) - nv1).sum() / sv))
                res[f'fit_{m}_{h}'] = fit
                if ho: res[f'horep_{m}_{h}'] = ho
    log('RES ' + job['tag'] + f' {res["sec"]:.0f}s ' + ' | '.join(f'{k} {np.mean(v):.4f} [' + ' '.join('%.3f' % x for x in v) + ']' for k, v in res.items() if k[:3] in ('fev', 'fit', 'hor')))
    return res


def worker(wid, jobfile):
    jobs = json.load(open(jobfile)); ng = torch.cuda.device_count(); dev = torch.device(f'cuda:{wid % ng}' if ng else 'cpu')
    if not ng: torch.set_num_threads(int(os.environ.get('NT', '1')))
    for job in jobs:
        res = train(job, dev, log=lambda s: print(s, flush=True))
        with open(TMP + f'logs/res_{wid}.jsonl', 'a') as f: f.write(json.dumps(res) + '\n')


# -------------------------------------------------------------------------------------------------------------- exports
def load_net(tag, dev):
    d = torch.load(TMP + f'models/{tag}.pt', weights_only=False); n = Enc(d['cfg']); n.load_state_dict(d['state']); return n.to(dev).eval(), d


# ----------------------------------------------------------------------------------------------- in-kernel evaluation (exp_b10)
# Everything below scores the trained models inside the kernel; only results.json leaves the kernel.
#   T2 proxy  = exp_gpu2/st.py round 0 (session-4-blind models, unlabeled session = train session 4, rows shuffled; label-free transform
#               fit with the shared readout, gap-weighted readout slot, Gaussian LL with shrunk full noise covariance / 4 + model error)
#   T3 proxy  = exp_gpu/hv.py (repeat-3-blind models, single held-out trial, 2748-way, noise covariance of repeats 0-2)
#   val       = fold-0 held-out characters: FEV per head and 550-way identification in the own session
SINK_IT = [30]


def sinkhorn(LL, temp):
    a = (LL / temp).double()
    for _ in range(SINK_IT[0]): a = a - torch.logsumexp(a, 1, keepdim=True); a = a - torch.logsumexp(a, 0, keepdim=True)
    return (a - torch.logsumexp(a, 1, keepdim=True)).exp().float()


def whitm(C, n, h, dev, a=0.5, lowrank=0):
    """W = Sg^-1/2, Sg = shrunk(C) / n + diag(h).  shrunk = a C + (1-a) diag(C)   [pipeline: a = 0.5]
    lowrank r > 0: shrunk = diagonal + rank-r (top-r eigenvectors of the noise correlation matrix, remainder moved to the diagonal)"""
    C = np.asarray(C, np.float64); dg = np.diag(C).copy()
    if lowrank:
        d = np.sqrt(dg); ev, V = torch.linalg.eigh(torch.tensor(C / np.outer(d, d))); V = V[:, -lowrank:].numpy(); ev = ev[-lowrank:].numpy()
        Rl = (V * ev) @ V.T; Rl = Rl + np.diag(1 - np.diag(Rl)); Cs = Rl * np.outer(d, d)
    else: Cs = a * C + (1 - a) * np.diag(dg)
    ev, V = torch.linalg.eigh(torch.tensor(Cs / n + np.diag(np.asarray(h, np.float64) if np.ndim(h) else np.full(len(C), float(h)))))
    return ((V / ev.sqrt()) @ V.T).float().to(dev), float(ev.max() / ev.min()), float(-0.5 * ev.log().sum())


def loglik(T, x, Lw, center=True):
    t = ((T - T.mean(0)) if center else T) @ Lw; xw = x @ Lw
    return xw @ t.T - 0.5 * (t ** 2).sum(1)[None]


def margll(LL, x, Lw, logdet):
    """label-free marginal log-likelihood (nats per row) of rows x under the uniform mixture over the candidate templates;
    LL = loglik(...). Comparable between covariance variants of the same view (not between views of different dimension)."""
    xw = x @ Lw
    return float((torch.logsumexp(LL.double(), 1) - 0.5 * (xw.double() ** 2).sum(1)).mean() - np.log(LL.shape[1]) + logdet - 0.5 * x.shape[1] * np.log(2 * np.pi))


def metrics(LL, tr_t, t15=True):
    am = LL.argmax(1); P1 = sinkhorn(LL, 1.0); r_ = torch.arange(len(LL), device=LL.device); sm = torch.log_softmax(LL.double(), 1)
    d = dict(top1=float((am == tr_t).float().mean()), sk=float((P1.argmax(1) == tr_t).float().mean()), nll1=float(-torch.log(P1[r_, tr_t].clamp_min(1e-30)).mean()),
             nll_softmax=float(-sm[r_, tr_t].mean()), uniq=int(len(torch.unique(am))))
    if t15: P15 = sinkhorn(LL, 1.5); d['sk15'] = float((P15.argmax(1) == tr_t).float().mean()); d['nll15'] = float(-torch.log(P15[r_, tr_t].clamp_min(1e-30)).mean())
    return d


def hslice(heads, h):
    t0 = 0
    for h_ in heads:
        if h_ == h: return slice(t0, t0 + NB[h])
        t0 += NB[h_]


class Grp:
    """models of one arm and kind with cached 9-shift-averaged core features of the 2748 train glyphs"""
    def __init__(s, tags, dev):
        s.dev = dev; s.tags = list(tags); X = torch.tensor(np.load(TMP + 'img.npy'))[:, None].to(dev); s.M = []
        for t in s.tags:
            net, d = load_net(t, dev); s.M.append(dict(net=net, F=corefeat(net, X), fold=d['fold']))
        s.heads = s.M[0]['net'].heads; s.act = s.M[0]['net'].act

    def slot(s, th_fn, wdW, wgb, mice=None, heads=None, idx=None):
        """ensemble-mean templates of a readout built from the trained session readouts:
        dW = sum_s wdW[s] dW_s, (g, b) = sum_s wgb[s] (g_s, b_s), glyph transform th_fn(net) [mice,3] -> {(m,h): [n,D]}"""
        out = {}; wdW = torch.as_tensor(wdW, dtype=torch.float32, device=s.dev); wgb = torch.as_tensor(wgb, dtype=torch.float32, device=s.dev)
        with torch.no_grad():
            for M in s.M:
                net = M['net']; th = th_fn(net); F_ = M['F'] if idx is None else M['F'][idx]; u0 = 0
                for mi, (m, nu) in enumerate(MICE.items()):
                    sl = slice(u0, u0 + nu); u0 += nu
                    if mice is not None and m not in mice: continue
                    w = net.W[sl] + torch.einsum('s,sukc->ukc', wdW, net.dW[:, sl]); g = torch.einsum('s,sut->ut', wgb, net.g[:, sl]); b = torch.einsum('s,sut->ut', wgb, net.b[:, sl])
                    ys = []
                    for i in range(0, len(F_), 512):
                        ff = net.warp(F_[i:i + 512], th[mi]).flatten(2); p = torch.einsum('bcp,up->buc', ff, net.mask[sl])
                        ys.append(torch.einsum('buk,ukt->but', torch.einsum('buc,ukc->buk', p, w), net.A[sl]) * g + b)
                    y = torch.cat(ys)
                    for h in (heads or s.heads):
                        out[m, h] = out.get((m, h), 0) + y[:, :, hslice(s.heads, h)].reshape(len(y), -1) / len(s.M)
        return out

    def own(s, idx=None):
        """each session readout at its own transform -> {(m,h): [S,n,D]}"""
        acc = 0
        with torch.no_grad():
            for M in s.M:
                F_ = M['F'] if idx is None else M['F'][idx]
                acc = acc + torch.cat([M['net'].readout(F_[i:i + 512]) for i in range(0, len(F_), 512)]) / len(s.M)
        return {k: v.transpose(0, 1) for k, v in split(acc, s.heads).items()}


def onehot(i, n=S): w = [0.0] * n; w[i] = 1.0; return w


def gapw(act, tgt):
    w = np.zeros(S); w[act] = [1.0 / (tgt - a) ** 2 for a in act]; return (w / w.sum()).tolist()


def fit_delta(ev_T, x, Lw, start=None, levels=3, log=''):
    """exp_enc2/mks5.fit_delta (as klib of exp_gpu): coordinate search of delta=(dx,dy,logscale) maximising the label-free marginal
    likelihood of rows x [M,D] under templates ev_T(delta) [2748,D]"""
    cache = {}

    def ev(d):
        key = tuple(np.round(d.numpy(), 3))
        if key not in cache:
            Tm = ev_T(d); t = Tm - Tm.mean(0)
            tw = t @ Lw; xw = x @ Lw; LL = xw @ tw.T - 0.5 * (tw ** 2).sum(1)[None] - 0.5 * (xw ** 2).sum(1)[:, None]
            cache[key] = torch.logsumexp(LL, 1).mean().item()
        return cache[key]
    cur = torch.zeros(3) if start is None else torch.as_tensor(start, dtype=torch.float32).clone()
    z0 = ev(torch.zeros(3)); best = ev(cur); steps = [1.0, 1.0, 0.08] if start is None else [0.5, 0.5, 0.04]
    for it in range(levels):
        for rnd in range(6):
            imp = False
            for ax in range(3):
                for sg in (+1, -1):
                    while True:
                        c = cur.clone(); c[ax] += sg * steps[ax]; v = ev(c)
                        if v > best + 1e-5: best = v; cur = c; imp = True
                        else: break
            if not imp: break
        steps = [s_ / 2 for s_ in steps]
    print(f'{log} delta (dx,dy,logscale) = ({cur[0]:+.3f},{cur[1]:+.3f},{cur[2]:+.3f})  ML gain over delta=0: {best - z0:.3f} nats/row; evals {len(cache)}', flush=True)
    return cur.clone()


def combos(heads):
    out = [[h] for h in heads]
    for c in (['b5', 'w4'], ['b10', 'w4'], ['b5', 'b10'], ['b5', 'b10', 'w4']):
        if all(h in heads for h in c): out.append(c)
    return out


def variants(cfg):
    """(name, a, hscale, lowrank). First = the pipeline's fixed choice (0.5-shrunk covariance, model error x 1)."""
    v = [('a0.5_h1', 0.5, 1.0, 0)]
    if cfg.get('vgrid', 1) == 'smoke': v += [('a0.25_h2', 0.25, 2.0, 0), ('lr32_h1', 0.5, 1.0, 32)]
    elif cfg.get('vgrid', 1):
        v += [(f'a{a}_h{hs}', a, float(hs), 0) for a in (0.25, 0.5, 0.75, 0.9) for hs in (0.5, 1, 2) if not (a == 0.5 and hs == 1)]
        v += [('diag_h1', 0.0, 1.0, 0), ('lr32_h1', 0.5, 1.0, 32), ('lr96_h1', 0.5, 1.0, 96), ('lr192_h1', 0.5, 1.0, 192)]
    return v


def herr_emb(m, h):
    e = emb()[f'herr_{m}'].astype(np.float64)        # b5, from cross-fitted exp_enc2 predictions of all 4 sessions (as exp_gpu2/st.py)
    return np.repeat(e.reshape(-1, 5).mean(1), 4) if h == 'w4' else e


def eval_t2(G, cfg, dev, log):
    """session-4-blind Task-2 proxy (st.py round 0)."""
    tgt = 3; act = G.act; assert tgt not in act; truth = np.random.default_rng(3).permutation(2748); tr_t = torch.tensor(truth, device=dev); heads = G.heads
    Zall = {(m, h): np.load(TMP + f'Z_{m}_{h}.npy') for m in MICE for h in heads}
    F_ = {k: Z[tgt][truth] for k, Z in Zall.items()}; Cn = {k: noise_cov(v) for k, v in F_.items()}; x = {k: torch.tensor(v.mean(1)).to(dev) for k, v in F_.items()}
    # model-error variance, generic estimator ("lso"): predict each TRAINED session s with the gap-weighted readout of the other trained
    # sessions at session s's own transform; error = 4-trial mean - prediction, minus trial noise.  Uses no session-4 data.
    e = {}
    for s_ in act:
        oth = [a for a in act if a != s_]; w = gapw(oth, s_); T = G.slot(lambda n: n.th[:, s_], w, w)
        for k, Z in Zall.items():
            y = Z[s_].mean(1); nv = Z[s_].var(1, ddof=1).mean(0) / 4; t = T[k].cpu().numpy()
            e.setdefault(k, []).append((((y - y.mean(0)) - (t - t.mean(0))) ** 2).mean(0) - nv)
    H = {'lso': {k: np.maximum(np.mean(v, 0), 0.01) for k, v in e.items()}}
    if 'b5' in heads and all(f'herr_{m}' in emb().files for m in MICE): H['emb'] = {(m, h): herr_emb(m, h) for m in MICE for h in heads if h in ('b5', 'w4')}
    fh = 'b5' if 'b5' in heads else 'b10'; wg = gapw(act, tgt); ws = [1.0 / len(act) if a in act else 0.0 for a in range(S)]; out = {}
    for hv, Hd in H.items():
        out[hv] = {}
        for mi, m in enumerate(MICE):
            o = {'fit_head': fh, 'herr_mean': {h: float(Hd[m, h].mean()) for h in heads if (m, h) in Hd}}
            Lw = whitm(Cn[m, fh], 4, Hd[m, fh], dev)[0]

            def ev_T(d, mi=mi, m=m):        # shared readout (no session delta, session-mean gain/bias) under mean transform + d
                def th(n): t = n.th[:, n.act].mean(1).clone(); t[mi] = t[mi] + d.to(dev); return t
                return G.slot(th, [0.0] * S, ws, mice=[m], heads=[fh])[m, fh]
            d = fit_delta(ev_T, x[m, fh], Lw, levels=cfg.get('fit_levels', 3), log=f' [{hv}] {m} label-free fit ({fh}):'); o['delta'] = [float(v) for v in d]

            def th(n, mi=mi, d=d): t = n.th[:, n.act].mean(1).clone(); t[mi] = t[mi] + d.to(dev); return t
            T = G.slot(th, wg, wg, mice=[m]); o['fev_s4'] = {}; o['var'] = {}; o['cond'] = {}; o['mll'] = {}
            for h in heads:
                y = Zall[m, h][tgt].mean(1); nv = Zall[m, h][tgt].var(1, ddof=1).mean(0) / 4; t = T[m, h].cpu().numpy()
                o['fev_s4'][h] = float(1 - ((((y - y.mean(0)) - (t - t.mean(0))) ** 2).mean(0) - nv).sum() / (y.var(0) - nv).sum())
            for vn, a, hs, lr in variants(cfg):
                LL = {}; o['cond'][vn] = {}; o['var'][vn] = {}; o['mll'][vn] = {}
                for h in heads:
                    if (m, h) not in Hd: continue
                    W_, cd, ld = whitm(Cn[m, h], 4, Hd[m, h] * hs, dev, a, lr); LL[h] = loglik(T[m, h], x[m, h], W_); o['cond'][vn][h] = cd
                    o['mll'][vn][h] = margll(LL[h], x[m, h], W_, ld)
                    if vn == 'a0.5_h1' and hv == 'lso' and cfg.get('_arm'): torch.save(LL[h].cpu(), TMP + f'LL_{cfg["_arm"]}_{m}_{h}.pt')
                for c in combos(heads):
                    if all(h in LL for h in c): o['var'][vn]['+'.join(c)] = metrics(sum(LL[h] for h in c) / len(c), tr_t)
                del LL
            # label-free choice of the covariance variant per view: highest marginal likelihood (summed over the heads of the view)
            o['sel_mll'] = {}
            for c in combos(heads):
                cn = '+'.join(c); sc = {vn: sum(o['mll'][vn][h] for h in c) for vn in o['var'] if cn in o['var'][vn]}
                if sc: o['sel_mll'][cn] = max(sc, key=sc.get)
            out[hv][m] = o
            log(f'T2 {hv} {m} delta {o["delta"]} fev_s4 {o["fev_s4"]} | ' + ' | '.join(f'{c} top1 {v["top1"]:.4f} sk {v["sk"]:.4f} sk15 {v["sk15"]:.4f} nll15 {v["nll15"]:.3f}' for c, v in o['var']['a0.5_h1'].items()))
    return out


def eval_t3(G, cfg, dev, log):
    """repeat-3-blind Task-3 proxy (hv.py): one held-out trial per glyph and session, rows shuffled, templates = encoder (enc) or
    encoder shrunk towards the 3 training repeats (blend, per-feature empirical-Bayes weight)."""
    heads = G.heads; P = G.own(); truth = np.random.default_rng(5).permutation(2748); tr_t = torch.tensor(truth, device=dev); out = {}
    vs = [('a0.5', 0.5, 0)] + ([('a0.25', 0.25, 0), ('lr96', 0.5, 96)] if cfg.get('vgrid', 1) == 1 else [('lr96', 0.5, 96)] if cfg.get('vgrid', 1) else [])
    for m in MICE:
        o = {'horep_fev': {}, 'var': {}}; acc = {}
        for h in heads:
            Z = np.load(TMP + f'Z_{m}_{h}.npy'); p = P[m, h].cpu().numpy(); fv = []
            for s in range(S):
                z = Z[s]; nv1 = z.var(1, ddof=1).mean(0); sv = (z.mean(1).var(0) - nv1 / 4).sum(); fv.append(float(1 - (((p[s] - z[:, 3]) ** 2).mean(0) - nv1).sum() / sv))
                z3 = z[:, :3]; C = noise_cov(z3); yb = z3.mean(1); nv3 = np.diag(C) / 3; hh = np.maximum(((yb - p[s]) ** 2).mean(0) - nv3, 0); wb = hh / (hh + nv3)
                x = torch.tensor(z[:, 3][truth]).to(dev); Te = {'enc': torch.tensor(p[s]).to(dev), 'blend': torch.tensor(p[s] + wb * (yb - p[s])).float().to(dev)}
                for vn, a, lr in vs:
                    W_ = whitm(C, 1, 0.0, dev, a, lr)[0]
                    for tn, T in Te.items(): acc[vn, tn, h, s] = loglik(T, x, W_, center=False)
            o['horep_fev'][h] = fv
        for vn, a, lr in vs:
            for tn in ('enc', 'blend'):
                for c in combos(heads):
                    ms = [metrics(sum(acc[vn, tn, h, s] for h in c) / len(c), tr_t, t15=False) for s in range(S)]
                    d = {k: float(np.mean([q[k] for q in ms])) for k in ms[0]}; d['top1_s'] = [q['top1'] for q in ms]; o['var'].setdefault(f'{tn}_{vn}', {})['+'.join(c)] = d
        out[m] = o; del acc
        log(f'T3 {m} horep_fev ' + ' '.join(f'{h} {np.mean(v):.4f}' for h, v in o['horep_fev'].items()) + ' | ' + ' | '.join(f'{tn} {c} top1 {v["top1"]:.4f} sk {v["sk"]:.4f} nll {v["nll_softmax"]:.3f}' for tn in ('enc', 'blend') for c, v in o['var'][f'{tn}_a0.5'].items()))
    return out


def eval_val(G, cfg, dev, log):
    """held-out characters of the models' fold: ensemble FEV per head/session and nte-way identification in the own session
    (4-trial mean and single trial; noise covariance from the other folds, 0.5-shrunk; no model-error term)."""
    fold = G.M[0]['fold']; assert all(M['fold'] == fold for M in G.M); te = np.flatnonzero(emb()['folds'].astype(int) == fold); heads = G.heads
    P = G.own(torch.tensor(te, device=dev)); pm = np.random.default_rng(7).permutation(len(te)); tr_t = torch.tensor(pm, device=dev); out = {}
    for m in MICE:
        o = {'fev': {}, 'id4': {}, 'id1': {}, 'nte': int(len(te))}; acc = {}
        for h in heads:
            Z = np.load(TMP + f'Z_{m}_{h}.npy'); C = np.load(TMP + f'C_{m}_{h}.npy')[fold]; p = P[m, h].cpu().numpy(); o['fev'][h] = [fev(p[s], Z[s], te) for s in range(S)]
            for s in range(S):
                for n, key in ((4, 'id4'), (1, 'id1')):
                    xx = Z[s][te].mean(1) if n == 4 else Z[s][te][:, 0]
                    acc[key, h, s] = loglik(torch.tensor(p[s]).to(dev), torch.tensor(xx[pm]).to(dev), whitm(C[s], n, 0.0, dev)[0], center=False)
        for key in ('id4', 'id1'):
            for c in combos(heads):
                ms = [metrics(sum(acc[key, h, s] for h in c) / len(c), tr_t, t15=False) for s in range(S)]; o[key]['+'.join(c)] = {k: float(np.mean([q[k] for q in ms])) for k in ms[0]}
        out[m] = o
        log(f'VAL {m} fold {fold} fev ' + ' '.join(f'{h} {np.mean(v):.4f}' for h, v in o['fev'].items()) + ' | id4 ' + ' | '.join(f'{c} top1 {v["top1"]:.4f} sk {v["sk"]:.4f}' for c, v in o['id4'].items()))
    return out


CROSS = [('ref:b5+ref:w4', 'reference two-view, 4 models'), ('ref:b5+b5b10:b5', 'CONTROL: b5 of two independent 4-model sets'),
         ('ref:b5+b10:b10', 'b5 and b10 of two independent 4-model sets'), ('ref:b5+b10k8:b10', 'same, b10 from the K=8 arm'),
         ('b5b10:b5+b10:b10', 'same, b5 from the 3-head arm'), ('b5b10:b5+b10k8:b10', 'same, b5 from the 3-head arm, b10 from K=8'),
         ('ref:b5+ref:w4+b10:b10', 'three views, 8 models'), ('ref:b5+ref:w4+b5b10:b5+b5b10:w4', 'CONTROL: (b5,w4) of two independent 4-model sets'),
         ('ref:b5+ref:w4+b10:b10+b10:w4', '(b5,w4) + (b10,w4) of two independent 4-model sets')]


def eval_cross(dev, log):
    """T2 proxy, pipeline variant (a0.5_h1, herr=lso): mean of log-likelihood matrices of views taken from DIFFERENT arms.
    Compare a combination only with its CONTROL (same number of models, b5 instead of b10)."""
    tr_t = torch.tensor(np.random.default_rng(3).permutation(2748), device=dev); out = {}
    for m in MICE:
        out[m] = {}
        for name, doc in CROSS:
            fs = [TMP + 'LL_%s_%s_%s.pt' % (*p.split(':')[:1], m, p.split(':')[1]) for p in name.split('+')]
            if not all(os.path.exists(f) for f in fs): continue
            d = metrics(sum(torch.load(f).to(dev) for f in fs) / len(fs), tr_t); d['doc'] = doc; out[m][name] = d
        log(f'CROSS {m} ' + ' | '.join(f'{k} top1 {v["top1"]:.4f} sk15 {v["sk15"]:.4f}' for k, v in out[m].items()))
    return out


# exp_gpu2 round 0, same 4-model set (a48 s0,s1 + b64 s0,s1), b5 view, herr=emb, 4-model transform fit: top1, sk(T=1), nll15.
# This evaluation code reproduces them exactly on the exp_gpu models (exp_b10/verify/ref_check.log); a retrained set differs by seed noise.
KNOWN = {'mice1': (0.419, 0.468, 2.35), 'mice2': (0.138, 0.167, 4.40)}


def summary(R):
    L = []
    for arm, A in R.get('arms', {}).items():
        for hv, D in A.get('t2', {}).items():
            for m, o in D.items():
                if not isinstance(o, dict) or 'var' not in o: continue
                p = o['var']['a0.5_h1']; L.append(f'SUMMARY T2 arm={arm} herr={hv} {m} delta=' + ','.join('%+.2f' % v for v in o['delta']) + ' pipeline(a0.5_h1) top1/sk/sk15/nll15: ' + '  '.join(f'{c} {v["top1"]:.3f}/{v["sk"]:.3f}/{v["sk15"]:.3f}/{v["nll15"]:.2f}' for c, v in p.items()))
                bst = {}
                for vn, V in o['var'].items():
                    for c, v in V.items():
                        if c not in bst or v['sk15'] > bst[c][1]: bst[c] = (vn, v['sk15'], v['nll15'])
                if hv == 'emb' and arm == 'ref' and m in KNOWN:
                    k = KNOWN[m]; v = p['b5']; L.append(f'SUMMARY REFCHECK {m} b5 view top1/sk/nll15: this kernel {v["top1"]:.3f}/{v["sk"]:.3f}/{v["nll15"]:.2f}  known (exp_gpu2, same recipe and seeds) {k[0]:.3f}/{k[1]:.3f}/{k[2]:.2f}  [binomial SE about 0.010 mice1, 0.007 mice2]')
                if len(o['var']) > 1 and o.get('sel_mll'): L.append(f'SUMMARY T2 arm={arm} herr={hv} {m} variant chosen LABEL-FREE (marginal likelihood) top1/sk/sk15/nll15: ' + '  '.join(f'{c} {vn} {o["var"][vn][c]["top1"]:.3f}/{o["var"][vn][c]["sk"]:.3f}/{o["var"][vn][c]["sk15"]:.3f}/{o["var"][vn][c]["nll15"]:.2f}' for c, vn in o['sel_mll'].items()))
                if len(o['var']) > 1:
                    for vn in ('a0.25_h1', 'diag_h1', 'lr96_h1'):
                        if vn in o['var']: L.append(f'SUMMARY T2 arm={arm} herr={hv} {m} {vn} top1/sk/sk15/nll15: ' + '  '.join(f'{c} {v["top1"]:.3f}/{v["sk"]:.3f}/{v["sk15"]:.3f}/{v["nll15"]:.2f}' for c, v in o['var'][vn].items()))
                if len(o['var']) > 1: L.append(f'SUMMARY T2 arm={arm} herr={hv} {m} best variant per view BY PROXY LABELS (optimistic) sk15: ' + '  '.join(f'{c} {b[0]} {b[1]:.3f}' for c, b in bst.items()))
                L.append(f'SUMMARY T2 arm={arm} herr={hv} {m} fev_s4 ' + ' '.join(f'{h} {v:.3f}' for h, v in o['fev_s4'].items()) + ' cond(Sg) ' + ' '.join(f'{h} {v:.0f}' for h, v in o['cond']['a0.5_h1'].items()))
        for m, o in A.get('t3', {}).items():
            if not isinstance(o, dict) or 'var' not in o: continue
            L.append(f'SUMMARY T3 arm={arm} {m} horep_fev ' + ' '.join(f'{h} {np.mean(v):.3f}' for h, v in o['horep_fev'].items()) + ' top1/sk/nll_softmax: ' + '  '.join(f'{tn}:{c} {v["top1"]:.4f}/{v["sk"]:.4f}/{v["nll_softmax"]:.3f}' for tn in ('enc', 'blend') for c, v in o['var'][f'{tn}_a0.5'].items()))
        for m, o in A.get('val', {}).items():
            if not isinstance(o, dict) or 'fev' not in o: continue
            L.append(f'SUMMARY VAL arm={arm} {m} heldout-char FEV ' + ' '.join(f'{h} {np.mean(v):.3f}' for h, v in o['fev'].items()) + f' | {o["nte"]}-way 4-trial top1/sk: ' + '  '.join(f'{c} {v["top1"]:.3f}/{v["sk"]:.3f}' for c, v in o['id4'].items()) + ' | 1-trial top1: ' + '  '.join(f'{c} {v["top1"]:.3f}' for c, v in o['id1'].items()))
    for m, D in R.get('cross', {}).items():
        if isinstance(D, dict):
            for k, v in D.items(): L.append(f'SUMMARY CROSS {m} {k} top1/sk/sk15/nll15 {v["top1"]:.3f}/{v["sk"]:.3f}/{v["sk15"]:.3f}/{v["nll15"]:.2f}  ({v["doc"]})')
    # headline: one-to-one (Sinkhorn T=1.5) top-1 of the T2 proxy, pipeline covariance, generic model-error estimate
    for m in MICE:
        c = [f'{arm}:{cn} {o["var"]["a0.5_h1"][cn]["sk15"]:.3f}' for arm, A in R.get('arms', {}).items() for o in [A.get('t2', {}).get('lso', {}).get(m)] if isinstance(o, dict) and 'var' in o
             for cn in o['var']['a0.5_h1'] if cn in ('b5', 'b10', 'b5+w4', 'b10+w4', 'b5+b10', 'b5+b10+w4')]
        if c: L.append(f'SUMMARY HEADLINE T2 {m} one-to-one top-1 (a0.5_h1, herr=lso): ' + '  '.join(c))
        c = [f'{arm}:{cn} {v["top1"]:.4f}' for arm, A in R.get('arms', {}).items() for o in [A.get('t3', {}).get(m)] if isinstance(o, dict) and 'var' in o for cn, v in o['var']['enc_a0.5'].items()
             if cn in ('b5', 'b10', 'b5+w4', 'b10+w4', 'b5+b10', 'b5+b10+w4')]
        if c: L.append(f'SUMMARY HEADLINE T3 {m} single-trial top-1 (encoder templates, a0.5): ' + '  '.join(c))
    return L


def main(cfgfile):
    import traceback
    cfg = json.load(open(cfgfile)); T0 = time.time(); os.makedirs(TMP + 'logs', exist_ok=True); os.makedirs(WK, exist_ok=True); SINK_IT[0] = cfg.get('sink_it', 30)
    ng = torch.cuda.device_count(); dev = torch.device('cuda:0' if ng else 'cpu')
    if not ng: torch.set_num_threads(int(os.environ.get('NT', '1')))
    print('torch', torch.__version__, 'numpy', np.__version__, 'gpus', ng, [torch.cuda.get_device_name(i) for i in range(ng)], 'cpus', os.cpu_count(), 'heads', HEADS, 'mice', list(MICE), flush=True)
    if ng:
        x = torch.randn(8, 1, 64, 64, device=dev); print('gpu conv check', float(nn.Conv2d(1, 4, 3).to(dev)(x).abs().mean()), flush=True)
    R = {'doc': 'exp_b10: encoder response targets b5 (5 x 42 ms) vs b10 (10 x 21 ms) vs both; arms[arm].t2 = session-4-blind Task-2 proxy, .t3 = repeat-3-blind Task-3 proxy, .val = held-out characters (fold 0); cross = views from different arms; summary = printed SUMMARY lines', 'config': cfg, 'arms': {}}

    def dump(): R['wall_sec'] = time.time() - T0; json.dump(R, open(WK + 'results.json', 'w'))
    chk = prep(); R['prep'] = {k: v for k, v in chk.items() if k.startswith('match_') or 'maxdiff' in k}; dump()
    print(f'prep done {time.time() - T0:.0f}s', flush=True)
    jobs = cfg['jobs']; npr = max(1, min(cfg.get('nproc', 1), len(jobs))); procs = []
    cost = lambda j: -j['ep'] * (2 if j['arch'] == 'b' else 1) * (1 if j.get('maxep', j['ep']) >= j['ep'] else 0.01)
    order = sorted(range(len(jobs)), key=lambda i: cost(jobs[i]))       # long jobs first, round-robin
    for w in range(npr):
        jf = TMP + f'jobs_{w}.json'; json.dump([jobs[i] for i in order[w::npr]], open(jf, 'w'))
        procs.append(subprocess.Popen([sys.executable, HERE + 'klib.py', 'worker', str(w), jf], stdout=open(TMP + f'logs/worker_{w}.log', 'w'), stderr=subprocess.STDOUT))
    seen = [0] * npr
    while True:
        alive = any(p.poll() is None for p in procs)
        for w in range(npr):
            L = open(TMP + f'logs/worker_{w}.log').read().split('\n'); new = L[seen[w]:-1]; seen[w] += len(new)
            for l in new:
                if l.startswith('RES') or 'Error' in l or 'Traceback' in l or cfg.get('verbose') or ' ep 0 ' in l: print(f'[w{w} {time.time() - T0:.0f}s] {l[:700]}', flush=True)
        if not alive: break
        time.sleep(5)
    rc = [p.returncode for p in procs]; print(f'training done {time.time() - T0:.0f}s, return codes {rc}', flush=True)
    res = [json.loads(l) for f in sorted(glob.glob(TMP + 'logs/res_*.jsonl')) for l in open(f)]; R['train'] = res; R['train_rc'] = rc; dump()
    if any(rc):
        for w in range(npr): print(f'--- worker {w} log tail\n' + open(TMP + f'logs/worker_{w}.log').read()[-3000:], flush=True)
    done = {r['tag'] for r in res}; arms = []
    for j in jobs:
        if j['arm'] not in arms: arms.append(j['arm'])
    log = lambda s_: print(f'[eval {time.time() - T0:.0f}s] {s_}', flush=True)
    for arm in arms:
        A = R['arms'].setdefault(arm, {'heads': [j for j in jobs if j['arm'] == arm][0].get('heads', ['w4', 'b5']), 'k': [j for j in jobs if j['arm'] == arm][0].get('k', 4)})
        for kind, key, fn in (('val', 'val', eval_val), ('nos4', 't2', eval_t2), ('rep3', 't3', eval_t3)):
            tags = [j['tag'] for j in jobs if j['arm'] == arm and j['kind'] == kind and j['tag'] in done]
            if not tags: continue
            try:
                log(f'--- arm {arm} {key}: {len(tags)} models {tags}'); G = Grp(tags, dev); lean = time.time() - T0 > cfg.get('lean_after', 1e9)
                if lean: log('time budget: covariance-variant grid skipped for this step')
                A[key] = fn(G, dict(cfg, _arm=arm, vgrid=0 if lean else cfg.get('vgrid', 1)), dev, lambda s_: log(f'{arm} {s_}')); A[key + '_models'] = tags; del G
            except Exception:
                A[key] = {'error': traceback.format_exc()}; print(A[key]['error'], flush=True)
            if dev.type == 'cuda': torch.cuda.empty_cache()
            dump()
    try: R['cross'] = eval_cross(dev, log)
    except Exception: R['cross'] = {'error': traceback.format_exc()}; print(R['cross']['error'], flush=True)
    import shutil      # export: weights of every finished model + the proxy log-likelihood matrices (rows shuffled with rng(3))
    os.makedirs(WK + 'models', exist_ok=True)
    for f in glob.glob(TMP + 'models/*.pt') + glob.glob(TMP + 'LL_*.pt'): shutil.copy(f, WK + 'models/')
    try: R['summary'] = summary(R)
    except Exception: R['summary'] = ['SUMMARY failed: ' + traceback.format_exc()]
    dump()
    for l in R['summary']: print(l, flush=True)
    print(f'ALL DONE {time.time() - T0:.0f}s total wall', flush=True)
    if any(rc): raise SystemExit('a worker failed (results.json holds what finished)')


if __name__ == '__main__':
    if sys.argv[1] == 'main': main(sys.argv[2])
    elif sys.argv[1] == 'worker': worker(int(sys.argv[2]), sys.argv[3])
