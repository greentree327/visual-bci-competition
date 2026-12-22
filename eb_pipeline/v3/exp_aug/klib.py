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
HEADS = os.environ.get('SIC_HEADS', 'w4,b5').split(',')      # union of heads prepared; each model has its own cfg['HEADS']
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
        if th.dim() == 2:       # per-sample transform [B,3] (equivariant input augmentation)
            sc = torch.exp(th[:, 2]); t = th[:, :2] * (2 / 64); z = sc * 0
            A = torch.stack([torch.stack([1 / sc, z, -t[:, 0] / sc], 1), torch.stack([z, 1 / sc, -t[:, 1] / sc], 1)], 1)
            return F.grid_sample(f, F.affine_grid(A, f.shape, align_corners=False), mode='bilinear', padding_mode='border', align_corners=False)
        sc = torch.exp(th[2]); t = th[:2] * (2 / 64)
        A = torch.stack([torch.stack([1 / sc, th[2] * 0, -t[0] / sc]), torch.stack([th[2] * 0, 1 / sc, -t[1] / sc])])
        grid = F.affine_grid(A[None].expand(f.shape[0], 2, 3), f.shape, align_corners=False)
        return F.grid_sample(f, grid, mode='bilinear', padding_mode='border', align_corners=False)

    def forward(s, x, shared=False, th_override=None):
        return s.readout(s.core(x), shared, th_override)

    def readout(s, f, shared=False, th_override=None, common_th=None, mice=None, eq=None, lso=()):
        """f = core features B,C,16,16 -> B,S,U,TT. common_th [mice,3]: all readouts (4 sessions + shared -> B,5,U,TT) under one transform.
        mice: optional list of mouse indices (output units restricted to them)
        eq = (d [B,2] px, ls [B]): the input glyph of each sample was moved by d and scaled by exp(ls); the session transform is composed
             with the inverse so that the readout sees the un-augmented geometry (training only)
        lso: sessions whose own readout (dW, g, b) is replaced by the gap-weighted mix of the OTHER trained sessions (own transform kept)"""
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
                    if eq is not None and th is not None:
                        l2 = th[2] - eq[1]; th = torch.cat([th[:2][None] - torch.exp(l2)[:, None] * eq[0], l2[:, None]], 1)
                    ff = (f if th is None else s.warp(f, th)).flatten(2)
                mk = s.mask[sl]
                p = torch.einsum('bcp,up->buc', ff, mk)
                if si is not None and si in lso:
                    oth = [a for a in s.act if a != si]; wv = torch.tensor(gapw(oth, si), dtype=torch.float32, device=f.device)
                    w = s.W[sl] + torch.einsum('s,sukc->ukc', wv, s.dW[:, sl]); g_ = torch.einsum('s,sut->ut', wv, s.g[:, sl]); b_ = torch.einsum('s,sut->ut', wv, s.b[:, sl])
                    y = torch.einsum('buk,ukt->but', torch.einsum('buc,ukc->buk', p, w), s.A[sl]) * g_ + b_
                    o.append(y); continue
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


def aug_img(x, d, ls):
    """x [B,1,64,64]; glyph of sample i moved by d[i] = (dx right, dy down) px and scaled by exp(ls[i]) about the image centre
    (same convention as Enc.warp; bilinear, background 0)"""
    sc = torch.exp(ls); t = d * (2 / 64); z = sc * 0
    A = torch.stack([torch.stack([1 / sc, z, -t[:, 0] / sc], 1), torch.stack([z, 1 / sc, -t[:, 1] / sc], 1)], 1)
    return F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), mode='bilinear', padding_mode='zeros', align_corners=False)


def avg_state(states, wts=None):
    """weighted mean of state dicts (float tensors, incl. BatchNorm running statistics; integer buffers from the last one)"""
    wts = wts or [1.0 / len(states)] * len(states)
    return {k: (sum(w * st[k].double() for w, st in zip(wts, states)).float() if states[-1][k].is_floating_point() else states[-1][k].clone()) for k in states[-1]}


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
    """job: tag arch ch fold(-1 = all chars) seed ep [skip] [repx] [maxep] [tr = robustness flags, all optional; {} = reference recipe]
    tr flags:  aug: ['inv'|'eq', shift_px, logscale]  per-sample sub-pixel shift/scale of the input glyph (uniform); 'inv' = target unchanged
                    (replaces the +-1 px batch roll), 'eq' = session transform compensated (on top of the +-1 px roll)
               tmix: alpha    targets = Dirichlet(alpha) convex mix of the 4 trials per (glyph, session) instead of their mean
               mixup: alpha   lam ~ Beta(alpha, alpha) mix of (image, target) pairs of the batch (train-glyph rows only)
               sdrop: p       per batch and session with prob p: readout (dW, gain, bias) replaced by the gap-weighted mix of the other sessions
               gjit: sigma    per batch/session/unit random gain (1 + sigma n) and offset (sigma n) of the targets
               loss: 'huber' (Huber, delta 1, on whitened residuals) | 'pois' (0.5 whitened MSE + 0.5 scaled Poisson deviance on counts)
               white: a       loss whitening strength (reference 0.4)
               drop: p        channel dropout of the core feature map
               distill: beta  targets = (1-beta) data + beta teacher (TMP/teacher_{m}_{h}.npy [2748,S,D])
               ema: h         also save EMA weights (horizon = h x total steps) as tag@ema;  swa: f  mean of the epoch-end weights of the last
               fraction f as tag@swa;  snap: [fractions]  snapshots at these fractions of training as tag@snap{i}"""
    cfg = mkcfg(job); fold = job['fold']; seed = job['seed']; EP = job['ep']; FOLDS = emb()['folds'].astype(int); REPX = cfg['REPX']; TR = job.get('tr', {})
    if 'white' in TR: cfg['WHITE'] = TR['white']
    tr = np.flatnonzero(FOLDS != fold); te = np.flatnonzero(FOLDS == fold); keep = [r for r in range(4) if r != REPX]
    torch.manual_seed(seed); np.random.seed(seed)
    rs2 = np.random.RandomState(seed + 1000); g2 = torch.Generator(device=dev); g2.manual_seed(seed + 1000)      # extra randomness: global streams stay those of the reference
    Y = {}; Wh = {}; Y1 = {}; HD = cfg['HEADS']; ZR = {}; CNT = {}; ST = {}
    for h in HD:
        for m in MICE:
            Z = np.load(TMP + f'Z_{m}_{h}.npy'); Y[m, h] = torch.tensor(Z[:, :, keep].mean(2).transpose(1, 0, 2).copy()).to(dev)
            if 'tmix' in TR: ZR[m, h] = torch.tensor(Z[:, :, keep].transpose(1, 0, 2, 3).copy()).to(dev)        # N,S,R,D
            if TR.get('loss') == 'pois':
                st = np.load(TMP + f'stat_{m}_{h}.npz'); mu = st['mu'][:, None, None]; sd = st['sd'][:, None, None]
                CNT[m, h] = torch.tensor(np.maximum((Z[:, :, keep] * sd + mu) ** 2 - FS[h][1], 0).mean(2).transpose(1, 0, 2).copy()).to(dev)     # mean counts N,S,D
                ST[m, h] = (torch.tensor(st['mu']).to(dev), torch.tensor(st['sd']).to(dev), FS[h][1])
            if 'distill' in TR:
                T_ = torch.tensor(np.load(TMP + f'teacher_{m}_{h}.npy')).to(dev); Y[m, h] = (1 - TR['distill']) * Y[m, h] + TR['distill'] * T_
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
    t0 = time.time(); curve = []; act = net.act; EPR = min(EP, job.get('maxep', EP))
    cpu_state = lambda: {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()} if 'ema' in TR else None; edec = 1 - 1 / max(TR.get('ema', 0.1) * EP * nbat, 1.0)
    swa = []; snaps = {}; snap_ep = {max(1, int(round(f * EPR))) - 1: i for i, f in enumerate(TR.get('snap', []))}; swa_from = EPR - max(1, int(round(TR.get('swa', 0) * EPR)))
    LOSS = TR.get('loss', 'wmse'); AUG = TR.get('aug')

    def wloss(p, y, W):
        r = torch.einsum('bsd,sde->bse', p - y, W)
        r = 2 * F.huber_loss(r, torch.zeros_like(r), reduction='none', delta=1.0) if LOSS == 'huber' else r.pow(2)
        return r.mean(2)[:, act].mean(1)

    def ploss(p, c, st):        # Poisson deviance of the mean counts, scaled to z-units (dev ~ 4 (d sqrt)^2 -> / (4 sd^2))
        mu, sd, off = st; lam = (p * sd + mu).clamp_min((off + 0.01) ** 0.5).pow(2) - off
        dv = 2 * (c * (torch.log(c.clamp_min(1e-8)) - torch.log(lam)) - c + lam) / (4 * sd ** 2)
        return dv.mean(2)[:, act].mean(1)

    for ep in range(EPR):
        net.train(); pm = np.random.permutation(items); tot = torch.zeros((), device=dev); tota = torch.zeros((), device=dev); na_tot = 0
        for i in range(0, len(items), 64):
            idx = pm[i:i + 64]; a = torch.tensor(idx[idx < 2748], device=dev); c = torch.tensor(idx[idx >= 2748] - 2748, device=dev)
            dy, dx = np.random.randint(-1, 2, 2)
            xb = torch.cat([X[a], XC[c]]); na = len(a); loss = 0; la = 0; eq = None; nb_ = len(xb)
            if AUG:
                d_ = (torch.rand(nb_, 2, device=dev, generator=g2) * 2 - 1) * AUG[1]; ls_ = (torch.rand(nb_, device=dev, generator=g2) * 2 - 1) * AUG[2]
                xb = aug_img(xb if AUG[0] == 'inv' else shift(xb, int(dy), int(dx)), d_, ls_)
                if AUG[0] == 'eq': eq = (d_, ls_)
            else: xb = shift(xb, int(dy), int(dx))
            lam = 1.0; pmx = None
            if 'mixup' in TR and na > 1:
                lam = float(rs2.beta(TR['mixup'], TR['mixup'])); lam = max(lam, 1 - lam); pmx = torch.tensor(rs2.permutation(na), device=dev)
                xb = torch.cat([lam * xb[:na] + (1 - lam) * xb[:na][pmx], xb[na:]])
            lso = [s_ for s_ in act if rs2.rand() < TR['sdrop']] if 'sdrop' in TR else ()
            f = net.core(xb)
            if 'drop' in TR: f = F.dropout2d(f, TR['drop'], training=True)
            e1 = None if eq is None else (eq[0][:na], eq[1][:na]); e2 = None if eq is None else (eq[0][na:], eq[1][na:])
            out = torch.cat([net.readout(f[:na], eq=e1, lso=lso), net.readout(f[na:], th_override=net.th + net.th1, eq=e2, lso=lso) + net.b1[None]]) if len(c) else net.readout(f, eq=e1, lso=lso)
            o = split(out, HD)
            wmix = torch.distributions.Dirichlet(torch.full((len(keep),), float(TR['tmix']), device=dev)).sample((na, S)) if 'tmix' in TR else None
            gj = {m: (1 + TR['gjit'] * torch.randn(S, nu, device=dev, generator=g2), TR['gjit'] * torch.randn(S, nu, device=dev, generator=g2)) for m, nu in MICE.items()} if 'gjit' in TR else None
            for (m, h), p in o.items():
                ya = torch.einsum('bsr,bsrd->bsd', wmix, ZR[m, h][a]) if wmix is not None else Y[m, h][a]; yc = Y1[m, h][c] if len(c) else None
                if pmx is not None: ya = lam * ya + (1 - lam) * ya[pmx]
                if gj is not None:
                    gg = gj[m][0].repeat_interleave(NB[h], 1)[None]; oo = gj[m][1].repeat_interleave(NB[h], 1)[None]; ya = ya * gg + oo
                    if len(c): yc = yc * gg + oo
                l0 = wloss(p[:na], ya, Wh[m, h])
                if LOSS == 'pois': l0 = 0.5 * l0 + 0.5 * ploss(p[:na], CNT[m, h][a] if pmx is None else lam * CNT[m, h][a] + (1 - lam) * CNT[m, h][a][pmx], ST[m, h])
                l0 = l0.sum(); l = l0; la = la + l0.detach() / len(o)
                if len(c): l = l + cfg['T1W'] * wloss(p[na:], yc, Wh[m, h]).sum()
                loss = loss + l / (na + cfg['T1W'] * len(c))
            loss = loss / len(o); tot += loss.detach() * len(idx); tota += la; na_tot += na
            opt.zero_grad(); (loss + net.reg()).backward(); opt.step(); sched.step()
            if ema is not None:
                with torch.no_grad():
                    for k, v in net.state_dict().items():
                        if v.is_floating_point(): ema[k].mul_(edec).add_(v.detach(), alpha=1 - edec)
                        else: ema[k].copy_(v)
        curve.append((tot.item() / len(items), tota.item() / na_tot))
        if 'swa' in TR and ep >= swa_from: swa.append(cpu_state())
        if ep in snap_ep: snaps[snap_ep[ep]] = cpu_state()
        if ep % 10 == 0 or ep == EP - 1 or ep < 3:
            ths = ' th ' + np.array2string(net.th.detach().cpu().numpy().reshape(len(UL) * S, -1), precision=2, separator=',').replace('\n', '') if ep % 20 == 0 or ep == EP - 1 else ''
            log(f'{job["tag"]} ep {ep} loss {curve[-1][0]:.4f} trainchar {curve[-1][1]:.4f} {time.time() - t0:.0f}s{ths}')
    net.eval(); res = {'tag': job['tag'], 'sec': time.time() - t0, 'curve': curve, 'extra': []}
    os.makedirs(TMP + 'models', exist_ok=True)       # models stay in TMP: the kernel exports results.json only

    def save(tag, state):
        torch.save({'cfg': cfg, 'state': state, 'fold': fold, 'seed': seed, 'ep': EP, 'curve': np.array(curve), 'job': job}, TMP + f'models/{tag}.pt')
    save(job['tag'], cpu_state())
    if ema is not None: save(job['tag'] + '@ema', {k: v.cpu() for k, v in ema.items()}); res['extra'].append('@ema')
    if swa: save(job['tag'] + '@swa', avg_state(swa)); res['extra'].append('@swa'); res['swa_n'] = len(swa)
    for i_, st in snaps.items(): save(job['tag'] + f'@snap{i_}', st); res['extra'].append(f'@snap{i_}')
    del swa, snaps
    # quick report: in-sample fit FEV of the trained sessions (all-char models)
    with torch.no_grad():
        idx = te if len(te) else np.arange(2748); own = split(net.readout(corefeat(net, X[torch.tensor(idx, device=dev)])), HD)
    for m in MICE:
        for h in HD:
            Z = np.load(TMP + f'Z_{m}_{h}.npy'); P = own[m, h].cpu().numpy().transpose(1, 0, 2)
            if len(te): res[f'fev_{m}_{h}'] = [fev(P[s], Z[s], te) for s in act]
            else:
                fit = []
                for s in act:
                    nv1 = Z[s].var(1, ddof=1).mean(0); yk = Z[s][:, keep].mean(1); sv = (Z[s].mean(1).var(0) - nv1 / 4).sum()
                    fit.append(float(1 - (((P[s] - yk) ** 2).mean(0) - nv1 / len(keep)).sum() / sv))
                res[f'fit_{m}_{h}'] = fit
    log('RES ' + job['tag'] + f' {res["sec"]:.0f}s ' + ' | '.join(f'{k} {np.mean(v):.4f} [' + ' '.join('%.3f' % x for x in v) + ']' for k, v in res.items() if k[:3] in ('fev', 'fit', 'hor')))
    return res


def worker(wid, jobfile):
    import traceback
    jobs = json.load(open(jobfile)); ng = torch.cuda.device_count(); dev = torch.device(f'cuda:{wid % ng}' if ng else 'cpu'); T0 = float(os.environ.get('SIC_T0', time.time()))
    if not ng: torch.set_num_threads(int(os.environ.get('NT', '1')))
    for job in jobs:
        if time.time() - T0 > job.get('start_before', 1e9):
            print(f'SKIP {job["tag"]}: time budget ({time.time() - T0:.0f}s > {job["start_before"]}s)', flush=True); continue
        print(f'START {job["tag"]}', flush=True)
        if os.environ.get('SIC_CRASH') == job['tag']: os.kill(os.getpid(), 11)       # local test of the worker-restart logic only
        try: res = train(job, dev, log=lambda s: print(s, flush=True))
        except Exception:
            print(f'FAIL {job["tag"]} Traceback: ' + traceback.format_exc().replace('\n', ' || '), flush=True); continue
        with open(TMP + f'logs/res_{wid}.jsonl', 'a') as f: f.write(json.dumps(res) + '\n')


# -------------------------------------------------------------------------------------------------------------- exports
def load_net(tag, dev):
    d = torch.load(TMP + f'models/{tag}.pt', weights_only=False); n = Enc(d['cfg']); n.load_state_dict(d['state']); return n.to(dev).eval(), d


# ----------------------------------------------------------------------------------------------- in-kernel evaluation (as exp_b10)
# Only results.json leaves the kernel.
#   T2 proxy  = exp_gpu2/st.py round 0 (session-4-blind models, unlabeled session = train session 4, rows shuffled; label-free transform
#               fit with the shared readout, gap-weighted readout slot, Gaussian LL with shrunk full noise covariance / 4 + model error)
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
    H = {k: v for k, v in H.items() if k in cfg.get('hv', ['emb', 'lso'])}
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




# exp_gpu2 round 0, same 4-model set (a48 s0,s1 + b64 s0,s1), b5 view, herr=emb, 4-model transform fit: top1, sk(T=1), nll15.
# The evaluation code reproduces them exactly on the exp_gpu models (exp_b10/verify/ref_check.log); a retrained set differs by seed noise.
KNOWN = {'mice1': (0.419, 0.468, 2.35), 'mice2': (0.138, 0.167, 4.40)}
VIEWS = ('b5', 'b5+w4')


def summary(R):
    L = []; A = R.get('arms', {}); ref = A.get('ref', {}).get('t2', {})
    for hv in ('emb', 'lso'):
        for m in MICE:
            for arm, D in A.items():
                o = D.get('t2', {}).get(hv, {}).get(m) if isinstance(D.get('t2'), dict) else None
                if not isinstance(o, dict) or 'var' not in o: continue
                p = o['var']['a0.5_h1']; r = ref.get(hv, {}).get(m, {}).get('var', {}).get('a0.5_h1') if isinstance(ref, dict) else None; parts = []
                for c in VIEWS:
                    if c not in p: continue
                    v = p[c]; t = f'{c} top1 {v["top1"]:.3f} sk {v["sk"]:.3f} sk15 {v["sk15"]:.3f} nll15 {v["nll15"]:.3f} nllsm {v["nll_softmax"]:.3f}'
                    if r and c in r and arm != 'ref': t += f' (vs ref: top1 {v["top1"] - r[c]["top1"]:+.3f} sk {v["sk"] - r[c]["sk"]:+.3f} sk15 {v["sk15"] - r[c]["sk15"]:+.3f} nll15 {v["nll15"] - r[c]["nll15"]:+.3f})'
                    parts.append(t)
                L.append(f'SUMMARY T2 herr={hv} {m} arm={arm} n={len(D.get("t2_models", []))} | ' + ' | '.join(parts) + f' | fev_s4 b5 {o["fev_s4"].get("b5", float("nan")):.3f} delta ' + ','.join('%+.2f' % v for v in o['delta']))
    for m in MICE:
        o = ref.get('emb', {}).get(m) if isinstance(ref, dict) else None
        if isinstance(o, dict) and 'var' in o and m in KNOWN:
            k = KNOWN[m]; v = o['var']['a0.5_h1']['b5']
            L.append(f'SUMMARY REFCHECK {m} arm=ref b5 view herr=emb top1/sk/nll15: this kernel {v["top1"]:.3f}/{v["sk"]:.3f}/{v["nll15"]:.2f}  known (exp_gpu2, same recipe and seeds) {k[0]:.3f}/{k[1]:.3f}/{k[2]:.2f}  [binomial SE about 0.010 mice1, 0.007 mice2]')
    if not any('REFCHECK' in l for l in L): L.append('SUMMARY REFCHECK unavailable: the reference arm was not evaluated')
    return L


def run_workers(jobs, npr, T0, cfg, phase):
    procs = []; env = dict(os.environ, SIC_T0=str(T0)); wj = [[j for j in jobs if j['w'] % npr == w] for w in range(npr)]; rcs = []

    def launch(w, jl, mode):
        jf = TMP + f'jobs_{phase}_{w}.json'; json.dump(jl, open(jf, 'w'))
        return subprocess.Popen([sys.executable, HERE + 'klib.py', 'worker', str(w), jf], stdout=open(TMP + f'logs/worker_{phase}_{w}.log', mode), stderr=subprocess.STDOUT, env=env)
    for w in range(npr): procs.append(launch(w, wj[w], 'w'))
    seen = [0] * npr
    while True:
        for w in range(npr):        # a worker that died (e.g. segfault) is restarted with the jobs after the one it died in
            rc_ = procs[w].poll()
            if rc_ not in (None, 0):
                rcs.append(rc_); st = [l[6:].strip() for l in open(TMP + f'logs/worker_{phase}_{w}.log').read().split('\n') if l.startswith('START ')]
                tags = [j['tag'] for j in wj[w]]; rest = wj[w][tags.index(st[-1]) + 1:] if st and st[-1] in tags else []
                print(f'[w{w} {time.time() - T0:.0f}s] FAIL worker died with return code {rc_} in {st[-1] if st else "?"}; restarting with {len(rest)} remaining jobs', flush=True)
                wj[w] = rest; procs[w] = launch(w, rest, 'a')
        alive = any(p.poll() is None for p in procs)
        for w in range(npr):
            L = open(TMP + f'logs/worker_{phase}_{w}.log').read().split('\n'); new = L[seen[w]:-1]; seen[w] += len(new)
            for l in new:
                if l.startswith(('RES', 'SKIP', 'FAIL')) or 'Error' in l or 'Traceback' in l or cfg.get('verbose') or ' ep 0 ' in l: print(f'[w{w} {time.time() - T0:.0f}s] {l[:900]}', flush=True)
        if not alive: break
        time.sleep(5)
    rc = [p.returncode for p in procs] + rcs; print(f'phase {phase} training done {time.time() - T0:.0f}s, return codes {rc}', flush=True)
    if any(rc):
        for w in range(npr): print(f'--- worker {w} log tail\n' + open(TMP + f'logs/worker_{phase}_{w}.log').read()[-3000:], flush=True)
    return rc


def main(cfgfile):
    import traceback
    cfg = json.load(open(cfgfile)); T0 = time.time(); os.makedirs(TMP + 'logs', exist_ok=True); os.makedirs(WK, exist_ok=True); SINK_IT[0] = cfg.get('sink_it', 30)
    ng = torch.cuda.device_count(); dev = torch.device('cuda:0' if ng else 'cpu')
    if not ng: torch.set_num_threads(int(os.environ.get('NT', '1')))
    print('torch', torch.__version__, 'numpy', np.__version__, 'gpus', ng, [torch.cuda.get_device_name(i) for i in range(ng)], 'cpus', os.cpu_count(), 'heads', HEADS, 'mice', list(MICE), 'data', ROOT, flush=True)
    jobs = cfg['jobs']; npr = max(1, cfg.get('nproc', 1)); arms = []
    for j in jobs:
        if j['arm'] not in arms: arms.append(j['arm'])
    print('PLAN training arms in priority order (4 workers, one model of each arm per worker; an arm is skipped when its start_before has passed):', flush=True)
    for a in arms:
        ja = [j for j in jobs if j['arm'] == a]; print(f'PLAN   arm {a}: phase {ja[0].get("phase", 0)} models {len(ja)} flags {json.dumps(ja[0].get("tr", {}))} start_before {ja[0].get("start_before")}s', flush=True)
    print('PLAN evaluated arms: ' + ', '.join(f'{n}({len(t)})' for n, t in cfg['evals']), flush=True)
    R = {'doc': 'exp_aug: training-robustness techniques for the encoder, each arm = a48 x 120 ep + b64 x 60 ep, 2 seeds, session-4-blind; arms[arm].t2[herr][mouse] = session-4-blind Task-2 proxy (var.a0.5_h1[view]: top1, sk = Sinkhorn T=1 one-to-one top-1, sk15, nll1, nll15, nll_softmax); summary = printed SUMMARY lines', 'config': cfg, 'arms': {}, 'train': [], 'train_rc': []}

    def dump(): R['wall_sec'] = time.time() - T0; json.dump(R, open(WK + 'results.json', 'w'))
    chk = prep(); R['prep'] = {k: v for k, v in chk.items() if k.startswith('match_') or 'maxdiff' in k}; dump()
    print(f'prep done {time.time() - T0:.0f}s', flush=True)
    log = lambda s_: print(f'[eval {time.time() - T0:.0f}s] {s_}', flush=True)
    for phase in sorted({j.get('phase', 0) for j in jobs}):
        pj = [j for j in jobs if j.get('phase', 0) == phase]
        if phase > 0:        # self-distillation: teacher = mean prediction of the reference ensemble (each session readout at its own transform)
            try:
                tt = [j['tag'] for j in jobs if j['arm'] == 'ref']; assert all(os.path.exists(TMP + f'models/{t}.pt') for t in tt), 'reference models missing'
                if time.time() - T0 > pj[0].get('start_before', 1e9): print(f'phase {phase} skipped: time budget', flush=True); continue
                G = Grp(tt, dev); P = G.own(); del G
                for k, v in P.items(): np.save(TMP + f'teacher_{k[0]}_{k[1]}.npy', v.transpose(0, 1).cpu().numpy())
                del P
                if dev.type == 'cuda': torch.cuda.empty_cache()
                log(f'teacher written from {tt}')
            except Exception:
                R['phase%d_error' % phase] = traceback.format_exc(); print(R['phase%d_error' % phase], flush=True); continue
        R['train_rc'] += run_workers(pj, npr, T0, cfg, phase)
        R['train'] = [json.loads(l) for f in sorted(glob.glob(TMP + 'logs/res_*.jsonl')) for l in open(f)]; dump()
    have = lambda t: os.path.exists(TMP + f'models/{t}.pt')
    for arm, tags in cfg['evals']:
        tg = [t for t in tags if have(t)]; A = R['arms'].setdefault(arm, {'models_wanted': len(tags)})
        if len(tg) < len(tags) or not tg:
            A['t2'] = {'error': f'only {len(tg)}/{len(tags)} models trained (time budget or failure): arm not evaluated'}; log(f'--- arm {arm}: ' + A['t2']['error']); continue
        try:
            lean = time.time() - T0 > cfg.get('lean_after', 1e9); log(f'--- arm {arm}: {len(tg)} models {tg}' + (' [lean: herr=emb only]' if lean else ''))
            G = Grp(tg, dev); A['t2'] = eval_t2(G, dict(cfg, vgrid=0, hv=['emb'] if lean else cfg.get('hv', ['emb', 'lso'])), dev, lambda s_: log(f'{arm} {s_}')); A['t2_models'] = tg; del G
        except Exception:
            A['t2'] = {'error': traceback.format_exc()}; print(A['t2']['error'], flush=True)
        if dev.type == 'cuda': torch.cuda.empty_cache()
        dump()
    R['summary'] = summary(R); dump()
    for l in R['summary']: print(l, flush=True)
    print(f'ALL DONE {time.time() - T0:.0f}s total wall', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'main': main(sys.argv[2])
    elif sys.argv[1] == 'worker': worker(int(sys.argv[2]), sys.argv[3])
