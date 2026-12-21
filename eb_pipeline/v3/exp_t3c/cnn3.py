# T3C copy of exp_enc2/cnn2.py with REPSKIP (repeat-blind targets) and in-sample predictions for fold -1.
# ENC2 CNN glyph->response encoder. Shared core for both mice, heads w4+b5.
# usage: python cnn2.py FOLD SEED EPOCHS TAG     (FOLD 0..4 = hold out that char fold; -1 = all chars)
# env: CH(64) RK(4) WHITE(.4) DW(3) STN(0/1) MD(0=no per-session mask delta, else L2 weight) T1X(0/1) T1W(2) AUG(1) ARCH(b)
import sys, os
sys.path.insert(0, '/home/user/work/exp_enc')
from common import *
import torch.nn as nn, torch.nn.functional as F, time
OUT2 = '/home/user/work/exp_t3c/'
REPSKIP = int(os.environ.get('REPSKIP', '-1'))   # repeat index (0..3) of EVERY train session never used as a target (T3C honest proxies)
KEEP = [r for r in range(4) if r != REPSKIP]
HEADS = ['w4', 'b5']; TT = sum(NB[h] for h in HEADS); UL = list(MICE.values()); U = sum(UL); S = 4


def cfg_from_env():
    g = os.environ.get
    return dict(CH=int(g('CH', '64')), K=int(g('RK', '4')), WHITE=float(g('WHITE', '0.4')), DW=float(g('DW', '3')),
                STN=int(g('STN', '0')), MD=float(g('MD', '0')), T1X=int(g('T1X', '0')), T1W=float(g('T1W', '2')),
                AUG=int(g('AUG', '1')), ARCH=g('ARCH', 'b'), L1=float(g('L1', '1e-3')), TLR=float(g('TLR', '10')), SKIP=int(g('SKIP', '-1')))   # SKIP = session index (0..3) never used in the loss


def bn(c): return nn.BatchNorm2d(c)


class Res(nn.Module):
    def __init__(s, c):
        super().__init__(); s.a = nn.Conv2d(c, c, 3, 1, 1); s.b = nn.Conv2d(c, c, 3, 1, 1); s.n1 = bn(c); s.n2 = bn(c)

    def forward(s, x): return F.elu(x + s.n2(s.b(F.elu(s.n1(s.a(x))))))


class Enc(nn.Module):
    def __init__(s, cfg):
        super().__init__()
        s.cfg = cfg; CH = cfg['CH']; K = cfg['K']; s.act = [i for i in range(S) if i != cfg.get('SKIP', -1)]   # sessions with data
        if cfg['ARCH'] == 'a':      # round-1 core
            c1 = CH // 3; c2 = 2 * CH // 3
            s.core = nn.Sequential(nn.Conv2d(1, c1, 9, 2, 4), bn(c1), nn.ELU(), nn.Conv2d(c1, c2, 5, 1, 2), bn(c2), nn.ELU(), nn.AvgPool2d(2),
                                   nn.Conv2d(c2, CH, 5, 1, 2), bn(CH), nn.ELU(), nn.Conv2d(CH, CH, 3, 1, 1), bn(CH), nn.ELU(), Res(CH))
        else:                       # closer to the disclosed recipe: 9x9(s2) - 7x7 - pool - 5x5 - 5x5 - 2 res blocks, CH ch @16x16
            c1 = CH // 4; c2 = CH // 2
            s.core = nn.Sequential(nn.Conv2d(1, c1, 9, 2, 4), bn(c1), nn.ELU(), nn.Conv2d(c1, c2, 7, 1, 3), bn(c2), nn.ELU(), nn.AvgPool2d(2),
                                   nn.Conv2d(c2, CH, 5, 1, 2), bn(CH), nn.ELU(), nn.Conv2d(CH, CH, 5, 1, 2), bn(CH), nn.ELU(), Res(CH), Res(CH))
        s.mask = nn.Parameter(torch.randn(U, 256) * 0.03)
        s.dM = nn.Parameter(torch.zeros(S, U, 256)) if cfg['MD'] > 0 else None
        s.W = nn.Parameter(torch.randn(U, K, CH) * 0.1); s.dW = nn.Parameter(torch.zeros(S, U, K, CH))
        s.A = nn.Parameter(torch.randn(U, K, TT) * 0.3)
        s.g = nn.Parameter(torch.ones(S, U, TT)); s.b = nn.Parameter(torch.zeros(S, U, TT))
        s.b1 = nn.Parameter(torch.zeros(S, U, TT))       # extra bias of the Task-1 block domain (block drift)
        # per (mouse, session) glyph displacement in pixels (dx right, dy down) and log-scale, applied to the feature map
        # STN=2: th = 6 params of the sampling affine (I + [[a,b,tx],[c,d,ty]] in normalised coords; glyph shift px ~ -32*t)
        s.th = nn.Parameter(torch.zeros(len(UL), S, 6 if cfg['STN'] == 2 else 3)) if cfg['STN'] else None
        # Task-1 block of session s sits at its own position: extra transform offset th1 (added to th) for the T1 rows (T1X=2)
        s.th1 = nn.Parameter(torch.zeros(len(UL), S, 3)) if cfg.get('T1X', 0) == 2 else None

    def warp(s, f, th):
        """f B,C,16,16 ; th (3,) = dx,dy px, logscale -> feature map of the glyph displaced by (dx,dy) px and scaled"""
        if th.shape[0] == 6: A = torch.eye(2, 3) + th.reshape(2, 3)
        else:
            sc = torch.exp(th[2]); t = th[:2] * (2 / 64)
            A = torch.stack([torch.stack([1 / sc, th[2] * 0, -t[0] / sc]), torch.stack([th[2] * 0, 1 / sc, -t[1] / sc])])
        grid = F.affine_grid(A[None].expand(f.shape[0], 2, 3), f.shape, align_corners=False)
        return F.grid_sample(f, grid, mode='bilinear', padding_mode='border', align_corners=False)

    def forward(s, x, shared=False, th_override=None):
        """-> B,S,U,TT (shared=True: B,1,U,TT from the session-average readout)"""
        return s.readout(s.core(x), shared, th_override)

    def readout(s, f, shared=False, th_override=None, common_th=None):
        """f = core features B,C,16,16. th_override: tensor [mice,3] (shared) or [mice,S,3].
        common_th: tensor [mice,3]: ALL readouts (4 sessions + shared appended -> B,5,U,TT) use this one transform ('session 5' mode)"""
        outs = []; u0 = 0
        for mi, nu in enumerate(UL):
            sl = slice(u0, u0 + nu); u0 += nu; o = []
            if common_th is not None: ff_c = s.warp(f, common_th[mi]).flatten(2)
            for si in (list(range(S)) + [None] if common_th is not None else [None] if shared else range(S)):
                if common_th is not None: ff = ff_c
                else:
                    th = None
                    if th_override is not None: th = th_override[mi] if si is None else th_override[mi, si]
                    elif s.th is not None: th = s.th[mi, s.act].mean(0) if si is None else s.th[mi, si]
                    ff = (f if th is None else s.warp(f, th)).flatten(2)
                mk = s.mask[sl]
                if s.dM is not None: mk = mk + (s.dM[si, sl] if si is not None else s.dM[:, sl].mean(0) * 0)
                p = torch.einsum('bcp,up->buc', ff, mk)
                w = s.W[sl] if si is None else s.W[sl] + s.dW[si, sl]
                z = torch.einsum('buc,ukc->buk', p, w)
                y = torch.einsum('buk,ukt->but', z, s.A[sl])
                y = y * s.g[s.act][:, sl].mean(0) + s.b[s.act][:, sl].mean(0) if si is None else y * s.g[si, sl] + s.b[si, sl]
                o.append(y)
            outs.append(torch.stack(o, 1))
        return torch.cat(outs, 2)

    def reg(s):
        r = s.cfg['L1'] * s.mask.abs().sum(1).mean() + s.cfg['DW'] * s.dW.pow(2).sum((2, 3)).mean()
        if s.dM is not None: r = r + s.cfg['MD'] * s.dM.pow(2).sum(2).mean() + s.cfg['L1'] * (s.mask[None] + s.dM).abs().sum(2).mean()
        return r


def split(out):
    """B,S,U,TT -> dict (m,h)-> B,S,D"""
    d = {}; u0 = 0
    for m, nu in MICE.items():
        t0 = 0
        for h in HEADS:
            d[m, h] = out[:, :, u0:u0 + nu, t0:t0 + NB[h]].reshape(out.shape[0], out.shape[1], -1); t0 += NB[h]
        u0 += nu
    return d


def shift(x, dy, dx): return torch.roll(x, (dy, dx), (2, 3))   # glyph margins are 8 px, roll is exact for |d|<=8


def predict(net, Xin, dy0=0, dx0=0, tta=True, shared=False):
    """Xin n,1,64,64 float tensor -> dict (m,h)-> [S (or 1), n, D]; glyph displaced by (dy0 down, dx0 right) px; 9-shift TTA"""
    net.eval(); acc = 0; sh = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)] if tta else [(0, 0)]
    with torch.no_grad():
        for dy, dx in sh:
            acc = acc + torch.cat([net(shift(Xin[i:i + 256], dy + dy0, dx + dx0), shared=shared) for i in range(0, len(Xin), 256)])
    return {k: v.numpy().transpose(1, 0, 2).copy() for k, v in split(acc / len(sh)).items()}


def t1_targets(h):
    """Task-1 rows as extra chars: per mouse (340 cand, S, D) mean of 20 trials in the TRAIN z-space of that session,
    candidate index from exp_t1/t1_final.npz block_assign"""
    t = np.load('/home/user/work/exp_t1/t1_final.npz'); out = {}
    for mi, m in enumerate(MICE):
        st = np.load(OUT + f'zc/stat_{m}_{h}.npz'); Y = np.zeros((340, S, MICE[m] * NB[h]), np.float32)
        for s in range(S):
            d = np.load(O + f't1_{m}_{s + 1}.npz'); b = mi * 4 + s; assert (d['ids'] == t['block_ids'][b]).all()
            z = ((feat(d['X'], h) - st['mu'][s]) / st['sd'][s]).mean(1); Y[t['block_assign'][b], s] = z
        out[m] = Y
    return out


if __name__ == '__main__':
    fold = int(sys.argv[1]); seed = int(sys.argv[2]); EP = int(sys.argv[3]); tag = sys.argv[4]
    cfg = cfg_from_env(); print(cfg, flush=True); print('REPSKIP', REPSKIP, flush=True)
    tr = np.flatnonzero(FOLDS != fold); te = np.flatnonzero(FOLDS == fold)
    torch.manual_seed(seed); np.random.seed(seed)
    Y = {}; Wh = {}; Y1 = {}
    for h in HEADS:
        if cfg['T1X']: t1 = t1_targets(h)
        for m in MICE:
            Z, _, _ = load_train(m, h); Y[m, h] = torch.tensor(Z[:, :, KEEP].mean(2).transpose(1, 0, 2).copy())
            if cfg['T1X']: Y1[m, h] = torch.tensor(t1[m])
            ws = []; CC = fold_cov(m, h, fold) if 0 <= fold < 5 else np.load(OUT + f'zc/C_{m}_{h}.npy').mean(0).astype(np.float64)
            for s in range(S):
                C = CC[s]; dg = np.diag(np.diag(C)); W_ = cfg['WHITE']
                ev, V = torch.linalg.eigh(torch.tensor(W_ * C + (1 - W_) * dg)); ws.append(((V / ev.sqrt()) @ V.T).numpy())
            Wh[m, h] = torch.tensor(np.stack(ws), dtype=torch.float32); del Z
    net = Enc(cfg); X = torch.tensor(IMG)[:, None]; XC = torch.tensor(CAND)[:, None]
    # training items: train chars (index i) and, if T1X, the 340 candidates (index 2748+j)
    items = np.concatenate([tr, 2748 + np.arange(340)]) if cfg['T1X'] else tr
    nbat = (len(items) + 63) // 64
    pg = [{'params': [p for n_, p in net.named_parameters() if n_ not in ('th', 'th1')]}]; mlr = [3e-3]
    if net.th1 is not None: pg.append({'params': [net.th1], 'weight_decay': 0.0}); mlr.append(3e-3 * cfg['TLR'])
    if net.th is not None:   # th in px (STN=1) gets a larger lr; affine params (normalised units, 1px = 1/32) a smaller one
        pg.append({'params': [net.th], 'weight_decay': 0.0}); mlr.append(3e-3 * cfg['TLR'] * (1 / 32 if cfg['STN'] == 2 else 1))
    opt = torch.optim.AdamW(pg, 3e-3, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, mlr, total_steps=EP * nbat)
    t0 = time.time()

    def wloss(p, y, W):
        return torch.einsum('bsd,sde->bse', p - y, W).pow(2).mean(2)[:, net.act].mean(1)

    for ep in range(EP):
        net.train(); pm = np.random.permutation(items); tot = 0
        for i in range(0, len(items), 64):
            idx = pm[i:i + 64]; a = torch.tensor(idx[idx < 2748]); c = torch.tensor(idx[idx >= 2748] - 2748)
            dy, dx = np.random.randint(-1, 2, 2) if cfg['AUG'] else (0, 0)
            xb = torch.cat([X[a], XC[c]]); na = len(a); loss = 0
            if len(c) and net.th1 is not None:
                f = net.core(shift(xb, int(dy), int(dx)))
                out = torch.cat([net.readout(f[:na]), net.readout(f[na:], th_override=net.th + net.th1) + net.b1[None]])
            else:
                out = net(shift(xb, int(dy), int(dx)))
                if len(c): out = torch.cat([out[:na], out[na:] + net.b1[None]])
            o = split(out)
            for (m, h), p in o.items():
                l = wloss(p[:na], Y[m, h][a], Wh[m, h]).sum()
                if len(c): l = l + cfg['T1W'] * wloss(p[na:], Y1[m, h][c], Wh[m, h]).sum()
                loss = loss + l / (na + cfg['T1W'] * len(c))
            loss = loss / len(o); tot += loss.item() * len(idx)
            opt.zero_grad(); (loss + net.reg()).backward(); opt.step(); sched.step()
        if ep % 5 == 0 or ep == EP - 1:
            ths = '' if net.th is None else ' th ' + np.array2string(net.th.detach().numpy().reshape(8, -1), precision=2, separator=',').replace('\n', '')
            if net.th1 is not None: ths += ' th1 ' + np.array2string(net.th1.detach().numpy().reshape(8, -1), precision=2, separator=',').replace('\n', '')
            print(f'ep {ep} loss {tot / len(items):.4f} {time.time() - t0:.0f}s{ths}', flush=True)
    torch.save({'cfg': cfg, 'state': net.state_dict(), 'fold': fold, 'seed': seed, 'ep': EP}, OUT2 + f'models/{tag}_f{fold}_s{seed}.pt')
    sv = {'te': te}
    if fold < 0:
        pa = predict(net, X)
        for k in pa: sv[f'all_{k[0]}_{k[1]}'] = pa[k].astype(np.float32)
    if len(te):
        pt = predict(net, X[te]); psh = predict(net, X[te], shared=True)
        for k in pt: sv[f'te_{k[0]}_{k[1]}'] = pt[k].astype(np.float32); sv[f'tesh_{k[0]}_{k[1]}'] = psh[k][0].astype(np.float32)
    pc = predict(net, XC)
    for k in pc: sv[f'cand_{k[0]}_{k[1]}'] = pc[k].astype(np.float32)
    if net.th1 is not None:     # candidates as seen in the Task-1 block of each session (block transform + block bias)
        with torch.no_grad():
            acc = sum(net.readout(net.core(shift(XC, dy, dx)), th_override=net.th + net.th1) + net.b1[None] for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9
        for k, v in split(acc).items(): sv[f'candT1_{k[0]}_{k[1]}'] = v.numpy().transpose(1, 0, 2).astype(np.float32)
    np.savez(OUT2 + f'raw/{tag}_f{fold}_s{seed}.npz', **sv)
    if len(te) and fold < 5:
        ps = proxy_set(fold); loc = np.searchsorted(te, ps)
        for m in MICE:
            for h in HEADS:
                Z, _, _ = load_train(m, h)
                fvs = [fev(pt[m, h][s], Z[s], te) for s in range(S)]
                per, ph, pt1, _ = ident([pt[m, h][s][loc] for s in range(S)], [Z[s] for s in range(S)], ps, tr, 'full', 0.1, Cs=fold_cov(m, h, fold))
                print(f'EVAL {tag} f{fold} s{seed} {m} {h}: FEV {np.mean(fvs):.3f} [{" ".join("%.3f" % v for v in fvs)}] id4 {np.mean(per):.3f} [{" ".join("%.3f" % v for v in per)}] pooled16 hung {ph:.3f} top1 {pt1:.3f}', flush=True)
