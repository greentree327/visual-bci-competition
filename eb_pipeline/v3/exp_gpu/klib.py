# Self-contained SiClink encoder library for Kaggle GPU kernels (and local CPU checks).
#   prep (raw competition files -> 5-ms count cache -> z-scored w4/b5 features, noise covariances, T1 targets), exactly as
#   work/prep.py + exp_enc/common.py + exp_enc/mkcache.py; model/training = exp_enc2/cnn2.py (+ exp_enc3/cnn3.py REPX);
#   exports = exp_enc2 predict/mks5/s4blind conventions.
# usage: python klib.py main config.json | python klib.py worker WID jobs.json
import os, sys, json, time, hashlib, subprocess, glob
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = os.environ.get('SIC_DATA', '/kaggle/input/competitions/siclink-mouse-visual-reconstruction-bci-challenge/siclink_chinese_character_decoding_dataset/')
WK = os.environ.get('SIC_WORK', '/kaggle/working/'); TMP = os.environ.get('SIC_TMP', '/tmp/sic/')
HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
MICE = {'mice1': 134, 'mice2': 78}
FS = {'w4': ([9, 19, 29, 39, 50], 0.0), 'b5': ([8, 16, 25, 33, 42, 50], 0.375)}
NB = {k: len(v[0]) - 1 for k, v in FS.items()}
HEADS = ['w4', 'b5']; TT = sum(NB[h] for h in HEADS); UL = list(MICE.values()); U = sum(UL); S = 4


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
    for mi, (m, nu) in enumerate(MICE.items()):
        Xtr = []; Xt1 = []
        for s in range(1, 5):
            X, ids, y = load_raw(f'train/{m}/session{s}.npz', nu); o = np.argsort(y, kind='stable')
            assert (y[o].reshape(2748, 4) == np.arange(2748)[:, None]).all()
            chk[f'X_train_{m}_{s}_sha'] = sha(X); Xtr.append(X[o].reshape(2748, 4, nu, 50))
            X, ids, _ = load_raw(f'test/task1/{m}/session{s}.npz', nu); chk[f'X_t1_{m}_{s}_sha'] = sha(X)
            assert (ids == E['block_ids'][mi * 4 + s - 1]).all(); Xt1.append(X.reshape(340, 20, nu, 50))
        X, ids, _ = load_raw(f'test/task2/{m}/session5.npz', nu); chk[f'X_t2_{m}_sha'] = sha(X); np.save(TMP + f't2_{m}.npy', X.reshape(2748, 4, nu, 50))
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
            kk = k[4:]; v = E[k]; ok = (str(v) == chk[kk]) if v.dtype.kind == 'U' else bool(abs(float(v) - chk[kk]) <= 1e-6 * abs(float(v)) + 1e-6)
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
        s.cfg = cfg; CH = cfg['CH']; K = cfg['K']; s.act = [i for i in range(S) if i != cfg.get('SKIP', -1)]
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


def split(out, mice=None):
    """B,S,U,TT -> dict (m,h)-> B,S,D"""
    d = {}; u0 = 0
    for mi, (m, nu) in enumerate(MICE.items()):
        if mice is not None and mi not in mice: continue
        t0 = 0
        for h in HEADS:
            d[m, h] = out[:, :, u0:u0 + nu, t0:t0 + NB[h]].reshape(out.shape[0], out.shape[1], -1); t0 += NB[h]
        u0 += nu
    return d


def shift(x, dy, dx): return torch.roll(x, (dy, dx), (2, 3))


def mkcfg(job):
    return dict(CH=job['ch'], K=4, WHITE=0.4, DW=0.3, STN=1, MD=0.0, T1X=2, T1W=2.0, AUG=1, ARCH=job['arch'], L1=1e-3, TLR=10.0,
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
    Y = {}; Wh = {}; Y1 = {}
    for h in HEADS:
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

    def wloss(p, y, W): return torch.einsum('bsd,sde->bse', p - y, W).pow(2).mean(2)[:, net.act].mean(1)

    for ep in range(min(EP, job.get('maxep', EP))):
        net.train(); pm = np.random.permutation(items); tot = torch.zeros((), device=dev); tota = torch.zeros((), device=dev); na_tot = 0
        for i in range(0, len(items), 64):
            idx = pm[i:i + 64]; a = torch.tensor(idx[idx < 2748], device=dev); c = torch.tensor(idx[idx >= 2748] - 2748, device=dev)
            dy, dx = np.random.randint(-1, 2, 2)
            xb = torch.cat([X[a], XC[c]]); na = len(a); loss = 0; la = 0
            f = net.core(shift(xb, int(dy), int(dx)))
            out = torch.cat([net.readout(f[:na]), net.readout(f[na:], th_override=net.th + net.th1) + net.b1[None]]) if len(c) else net.readout(f)
            o = split(out)
            for (m, h), p in o.items():
                l0 = wloss(p[:na], Y[m, h][a], Wh[m, h]).sum(); l = l0; la = la + l0.detach() / len(o)
                if len(c): l = l + cfg['T1W'] * wloss(p[na:], Y1[m, h][c], Wh[m, h]).sum()
                loss = loss + l / (na + cfg['T1W'] * len(c))
            loss = loss / len(o); tot += loss.detach() * len(idx); tota += la; na_tot += na
            opt.zero_grad(); (loss + net.reg()).backward(); opt.step(); sched.step()
        curve.append((tot.item() / len(items), tota.item() / na_tot))
        if ep % 10 == 0 or ep == EP - 1 or ep < 3:
            ths = ' th ' + np.array2string(net.th.detach().cpu().numpy().reshape(8, -1), precision=2, separator=',').replace('\n', '') if ep % 20 == 0 or ep == EP - 1 else ''
            log(f'{job["tag"]} ep {ep} loss {curve[-1][0]:.4f} trainchar {curve[-1][1]:.4f} {time.time() - t0:.0f}s{ths}')
    net.eval(); res = {'tag': job['tag'], 'sec': time.time() - t0, 'curve': curve}
    os.makedirs(WK + 'models', exist_ok=True)
    torch.save({'cfg': cfg, 'state': {k: v.cpu() for k, v in net.state_dict().items()}, 'fold': fold, 'seed': seed, 'ep': EP, 'curve': np.array(curve), 'job': job}, WK + f'models/{job["tag"]}.pt')
    # quick report: held-out-char FEV (fold models), in-sample fit FEV / held-out-repeat FEV (all-char models)
    with torch.no_grad():
        idx = te if len(te) else np.arange(2748); own = split(net.readout(corefeat(net, X[torch.tensor(idx, device=dev)])))
    for m in MICE:
        for h in HEADS:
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
    log('RES ' + job['tag'] + f' {res["sec"]:.0f}s ' + ' | '.join(f'{k} {np.mean(v):.4f} [' + ' '.join('%.3f' % x for x in v) + ']' for k, v in res.items() if k[:3] in ('fev', 'fit', 'hor') and k.endswith('b5')))
    return res


def worker(wid, jobfile):
    jobs = json.load(open(jobfile)); ng = torch.cuda.device_count(); dev = torch.device(f'cuda:{wid % ng}' if ng else 'cpu')
    if not ng: torch.set_num_threads(int(os.environ.get('NT', '1')))
    for job in jobs:
        res = train(job, dev, log=lambda s: print(s, flush=True))
        with open(WK + f'logs/res_{wid}.jsonl', 'a') as f: f.write(json.dumps(res) + '\n')


# -------------------------------------------------------------------------------------------------------------- exports
def load_net(tag, dev):
    d = torch.load(WK + f'models/{tag}.pt', weights_only=False); n = Enc(d['cfg']); n.load_state_dict(d['state']); return n.to(dev).eval(), d


class Ens:
    """ensemble of models; each char of the 2748 train glyphs is predicted by the models whose 'te' contains it (fold models: the
    held-out fold; all-char models: every char)"""
    def __init__(s, tags, dev):
        s.dev = dev; s.tags = list(tags); FOLDS = emb()['folds'].astype(int); s.M = []
        X = torch.tensor(np.load(TMP + 'img.npy'))[:, None].to(dev); XC = torch.tensor(np.load(TMP + 'cand.npy'))[:, None].to(dev)
        for t in s.tags:
            net, d = load_net(t, dev); te = np.flatnonzero(FOLDS == d['fold']) if d['fold'] >= 0 else np.arange(2748)
            s.M.append(dict(net=net, te=torch.tensor(te, device=dev), F=corefeat(net, X[torch.tensor(te, device=dev)]), FC=corefeat(net, XC), fold=d['fold']))
        s.cnt = torch.zeros(2748, device=dev)
        for M in s.M: s.cnt[M['te']] += 1
        s.cov = (s.cnt > 0).cpu().numpy(); s.cnt = s.cnt.clamp_min(1); s.act = s.M[0]['net'].act       # cov: chars predicted by >= 1 model (all, except in smoke runs)
        s.th = np.mean([M['net'].th.detach().cpu().numpy() for M in s.M], 0)       # [mice,S,3]

    def _acc(s, fn, mice=None):
        out = None
        with torch.no_grad():
            for M in s.M:
                y = fn(M['net'], M['F'])
                if out is None: out = torch.zeros((2748,) + y.shape[1:], device=s.dev)
                out[M['te']] += y / s.cnt[M['te']].reshape(-1, 1, 1, 1)
        return {k: v.transpose(0, 1) for k, v in split(out, mice).items()}        # (m,h) -> [S or 5, 2748, D] tensor

    def own(s): return s._acc(lambda n, f: n.readout(f))

    def common(s, delta, mice=None):
        """all 5 readouts under the common transform mean_active(th_s) + delta; delta [mice,3] tensor (dx right, dy down, logscale)"""
        return s._acc(lambda n, f: n.readout(f, common_th=n.th[:, n.act].mean(1) + delta.to(s.dev), mice=mice), mice)

    def cand(s):
        with torch.no_grad():
            a = sum(M['net'].readout(M['FC']) for M in s.M) / len(s.M)
            b = sum(M['net'].readout(M['FC'], th_override=M['net'].th + M['net'].th1) + M['net'].b1[None] for M in s.M) / len(s.M)
        return {k: v.transpose(0, 1) for k, v in split(a).items()}, {k: v.transpose(0, 1) for k, v in split(b).items()}

    def shared_b5(s, mi, d):
        dl = torch.zeros(2, 3); dl[mi] = d; m = list(MICE)[mi]
        return s.common(dl, mice=[mi])[m, 'b5'][4][torch.tensor(s.cov, device=s.dev)]


def zs(Fm): return (Fm - Fm.mean((0, 1))) / (Fm.std((0, 1)) + 1e-6)


def whit(Fm, h, dev):
    C = noise_cov(Fm); Sg = torch.tensor((0.5 * C + 0.5 * np.diag(np.diag(C))) / Fm.shape[1] + np.diag(h)); ev, V = torch.linalg.eigh(Sg)
    return ((V / ev.sqrt()) @ V.T).float().to(dev)


def fit_delta(ens, mi, x, Lw, b=None, start=None, levels=3, log=''):
    """exp_enc2/mks5.fit_delta: coordinate search of delta=(dx,dy,logscale) for mouse mi maximising the label-free marginal likelihood
    of rows x [M,D] (b5, z-scored on themselves) under the ensemble SHARED readout"""
    cache = {}

    def ev(d):
        key = tuple(np.round(d.numpy(), 3))
        if key not in cache:
            Tm = ens.shared_b5(mi, d); t = Tm - Tm.mean(0)
            if b is not None: t = t * b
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


def f16(t): return t.detach().cpu().numpy().astype(np.float16)


def s5_fit(ens, mi, m, h, b, start, tagline):
    """label-free session-5 transform fit for mouse mi (+ two half-data refits for stability)"""
    dev = ens.dev; Fm = zs(feat(np.load(TMP + f't2_{m}.npy'), 'b5')); x = torch.tensor(Fm.mean(1)).to(dev); Lw = whit(Fm, h, dev)
    d = fit_delta(ens, mi, x, Lw, b, start=start, log=f' {tagline} {m} SESSION 5:')
    for hf in range(2): fit_delta(ens, mi, x[hf::2], Lw, b, start=d, levels=2, log=f'    half {hf} (started at the full fit):')
    return d


def export(cfg, dev):
    E = emb(); FOLDS = E['folds'].astype(int); jobs = cfg['jobs']; kinds = sorted({j['kind'] for j in jobs})
    for kind in kinds:
        if kind.startswith('val') or kind == 'smoke' and False: continue
        archs = sorted({j['archtag'] for j in jobs if j['kind'] == kind})
        groups = {a: [j['tag'] for j in jobs if j['kind'] == kind and j['archtag'] == a] for a in archs}
        if len(archs) > 1: groups['all'] = [j['tag'] for j in jobs if j['kind'] == kind]
        for g, tags in groups.items():
            t0 = time.time(); ens = Ens(tags, dev); own = ens.own(); ca, cb = ens.cand(); zero = ens.common(torch.zeros(2, 3))
            print(f'EXPORT {kind} group {g}: {len(tags)} models, active sessions {ens.act}', flush=True)
            for mi, m in enumerate(MICE):
                sv = {'models': np.array(tags), 'nmodels': len(tags), 'folds': FOLDS, 'active_sessions': np.array(ens.act), 'th_sessions': ens.th[mi],
                      'th_mean_active': ens.th[mi][ens.act].mean(0), 'delta_doc': 'dx right px, dy down px, log-scale; relative to the mean transform of the active sessions'}
                print(f'  {m} learned session transforms (dx,dy,logscale) rel. to mean of active:', np.round(ens.th[mi] - ens.th[mi][ens.act].mean(0), 2).tolist(), flush=True)
                Z = np.load(TMP + f'Z_{m}_b5.npy')[:, ens.cov]; P = own[m, 'b5'].cpu().numpy()[:, ens.cov]; delta = None; sv['covered'] = ens.cov
                if kind in ('cf', 'smoke'):
                    fv = [fev(P[s], Z[s], np.arange(Z.shape[1])) for s in range(S)]; print(f'  {m} cross-fitted FEV b5 {np.mean(fv):.4f} [' + ' '.join('%.3f' % v for v in fv) + ']', flush=True)
                    bs = []; hs = []
                    for s in range(S):
                        y = Z[s].mean(1); y = y - y.mean(0); nv = Z[s].var(1, ddof=1).mean(0) / 4; p = P[s] - P[s].mean(0)
                        k = 0.2 * np.median((p * p).sum(0)); b = ((p * y).sum(0) + k) / ((p * p).sum(0) + k)
                        bs.append(b); hs.append(np.maximum(((y - b * p) ** 2).mean(0) - nv, 0.01))
                    b = torch.tensor(np.mean(bs, 0).astype(np.float32)).to(dev); h = np.mean(hs, 0); sv['slope_b5'] = b.cpu().numpy(); sv['herr_b5'] = h
                    if cfg.get('fit', 1): delta = s5_fit(ens, mi, m, h, b, None, f'{kind}/{g}')
                elif kind == 'all':
                    fv = []
                    for s in range(S):
                        nv1 = Z[s].var(1, ddof=1).mean(0); sv_ = (Z[s].mean(1).var(0) - nv1 / 4).sum(); fv.append(1 - (((P[s] - Z[s].mean(1)) ** 2).mean(0) - nv1 / 4).sum() / sv_)
                    print(f'  {m} in-sample fit FEV b5 (ensemble) {np.mean(fv):.4f}', flush=True)
                    if cfg.get('fit', 1): delta = s5_fit(ens, mi, m, E[f'herr_{m}'], None, E[f'delta0_{m}'], f'{kind}/{g}')
                elif kind == 'rep3':
                    ho = []
                    for s in range(S):
                        nv1 = Z[s].var(1, ddof=1).mean(0); sv_ = (Z[s].mean(1).var(0) - nv1 / 4).sum(); ho.append(1 - (((P[s] - Z[s][:, 3]) ** 2).mean(0) - nv1).sum() / sv_)
                    print(f'  {m} held-out-repeat-3 FEV b5 (ensemble {g}) {np.mean(ho):.4f} [' + ' '.join('%.3f' % v for v in ho) + ']', flush=True); sv['heldout_repeat'] = 3; sv['horep_fev_b5'] = np.array(ho)
                for h_ in HEADS:
                    sv[f'{h_}_own'] = f16(own[m, h_]); sv[f'{h_}_zero'] = f16(zero[m, h_]); sv[f'{h_}_cand'] = f16(ca[m, h_]); sv[f'{h_}_candT1'] = f16(cb[m, h_])
                if delta is not None:
                    dl = torch.zeros(2, 3); dl[mi] = delta; fit = ens.common(dl, mice=[mi]); sv['delta_fit'] = delta.numpy()
                    for h_ in HEADS: sv[f'{h_}_fit'] = f16(fit[m, h_])
                    if cfg.get('grid_check', 0):       # one off-centre grid point for checking the locally built grids: (dy,dx)=(+2,-1), scale 0
                        dl = torch.zeros(2, 3); dl[mi, 0] = -1; dl[mi, 1] = 2; gc = ens.common(dl, mice=[mi])
                        for h_ in HEADS: sv[f'{h_}_gridcheck_dy2_dxm1'] = f16(gc[m, h_])
                np.savez(WK + f'{kind}_{g}_{m}.npz', **sv)
            print(f'  export {kind}/{g} {time.time() - t0:.0f}s', flush=True); del ens
            if dev.type == 'cuda': torch.cuda.empty_cache()


def main(cfgfile):
    cfg = json.load(open(cfgfile)); T0 = time.time(); os.makedirs(WK + 'logs', exist_ok=True); os.makedirs(TMP, exist_ok=True)
    ng = torch.cuda.device_count(); dev = torch.device('cuda:0' if ng else 'cpu')
    print('torch', torch.__version__, 'numpy', np.__version__, 'gpus', ng, [torch.cuda.get_device_name(i) for i in range(ng)], 'cpus', os.cpu_count(), flush=True)
    if ng:      # make sure the GPU really works with this torch build
        x = torch.randn(8, 1, 64, 64, device=dev); print('gpu conv check', float(nn.Conv2d(1, 4, 3).to(dev)(x).abs().mean()), flush=True)
    chk = prep(); json.dump(chk, open(WK + 'prepcheck.json', 'w'), indent=1)
    if cfg.get('export_slices'):
        np.savez(WK + 'prep_slices.npz', **{f'Z_{m}_{h}': np.load(TMP + f'Z_{m}_{h}.npy')[:, ::97, :, ::13] for m in MICE for h in HEADS},
                 **{f'stat_{m}_{h}_{k}': np.load(TMP + f'stat_{m}_{h}.npz')[k] for m in MICE for h in HEADS for k in ('mu', 'sd')},
                 **{f'T1Y_{m}_{h}': np.load(TMP + f'T1Y_{m}_{h}.npy')[::7] for m in MICE for h in HEADS},
                 **{f'Cdiag_{m}_{h}': np.stack([[np.diag(c) for c in cf] for cf in np.load(TMP + f'C_{m}_{h}.npy')]) for m in MICE for h in HEADS})
    print(f'prep done {time.time() - T0:.0f}s', flush=True)
    jobs = cfg['jobs']; npr = max(1, min(cfg.get('nproc', 1), len(jobs))); procs = []
    order = sorted(range(len(jobs)), key=lambda i: -jobs[i]['ep'] * (2 if jobs[i]['arch'] == 'b' else 1))       # long jobs first, round-robin
    for w in range(npr):
        jf = TMP + f'jobs_{w}.json'; json.dump([jobs[i] for i in order[w::npr]], open(jf, 'w'))
        procs.append(subprocess.Popen([sys.executable, HERE + 'klib.py', 'worker', str(w), jf], stdout=open(WK + f'logs/worker_{w}.log', 'w'), stderr=subprocess.STDOUT))
    seen = [0] * npr
    while True:
        alive = any(p.poll() is None for p in procs)
        for w in range(npr):
            L = open(WK + f'logs/worker_{w}.log').read().split('\n'); new = L[seen[w]:-1]; seen[w] += len(new)
            for l in new:
                if l.startswith('RES') or 'Error' in l or 'Traceback' in l or cfg.get('verbose') or ' ep 0 ' in l: print(f'[w{w}] {l[:600]}', flush=True)
        if not alive: break
        time.sleep(5)
    rc = [p.returncode for p in procs]; print(f'training done {time.time() - T0:.0f}s, return codes {rc}', flush=True)
    if any(rc):
        for w in range(npr): print(f'--- worker {w} log tail\n' + open(WK + f'logs/worker_{w}.log').read()[-3000:], flush=True)
        raise SystemExit('worker failed')
    res = [json.loads(l) for f in sorted(glob.glob(WK + 'logs/res_*.jsonl')) for l in open(f)]
    json.dump(res, open(WK + 'results.json', 'w'))
    # table: mean over models per (kind, archtag, ep)
    jt = {j['tag']: j for j in jobs}; tab = {}
    for r in res:
        j = jt[r['tag']]; key = (j['kind'], j['archtag'], j['ep'], j['fold'])
        for k, v in r.items():
            if k[:3] in ('fev', 'fit', 'hor'): tab.setdefault(key, {}).setdefault(k, []).append(np.mean(v))
        tab[key].setdefault('sec', []).append(r['sec'])
    for key in sorted(tab): print('TABLE', key, ' '.join(f'{k} {np.mean(v):.4f}' for k, v in sorted(tab[key].items())), f'n={len(tab[key]["sec"])}', flush=True)
    if cfg.get('export', 1): export(cfg, dev)
    print(f'ALL DONE {time.time() - T0:.0f}s total wall', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'main': main(sys.argv[2])
    elif sys.argv[1] == 'worker': worker(int(sys.argv[2]), sys.argv[3])
