# SiClink spikes -> glyph DECODER (closed-set contrastive + low-res reconstruction head). Self-contained; runs on Kaggle GPU or local CPU.
# usage: python dec.py main config.json | python dec.py worker WID config.json
import os, sys, json, time, subprocess, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = os.environ.get('SIC_DATA', '/kaggle/input/competitions/siclink-mouse-visual-reconstruction-bci-challenge/siclink_chinese_character_decoding_dataset/')
if not os.path.exists(ROOT + 'train/pictures.npz'):      # mount path differs between Kaggle sessions: search for the dataset
    _hit = [dp for dp, dn, fn in os.walk('/kaggle/input') if 'pictures.npz' in fn and os.path.basename(dp) == 'train']
    if _hit: ROOT = os.path.dirname(_hit[0]) + '/'
    else: print('DATA NOT FOUND; /kaggle/input holds:', [os.path.join(dp, d) for dp, dn, fn in os.walk('/kaggle/input') for d in dn][:60], flush=True)
WK = os.environ.get('SIC_WORK', '/kaggle/working/'); TMP = os.environ.get('SIC_TMP', '/tmp/sicdec/')
MICE = {'mice1': 134, 'mice2': 78}; N = 2748
# known per-session glyph displacement (dx right, dy down, px of 64) from FINDINGS.md, used as INIT of the learnable session transform
SHIFT = {'mice1': [(-3.18, .25), (-1.06, 1.70), (2.81, -2.19), (1.43, .24)], 'mice2': [(.72, -2.19), (-1.00, 2.46), (.27, -.46), (0., .20)]}


def load_raw(p, nu, bins=50):
    d = np.load(ROOT + p); tp = d['trial_ptr']; ss = d['spike_samples']; ui = d['unit_index']
    nt = len(tp) - 1; tr = np.repeat(np.arange(nt), np.diff(tp)); b = np.minimum(ss // (7500 // bins), bins - 1)
    X = np.zeros((nt, nu, bins), np.uint8); np.add.at(X, (tr, ui, b), 1)
    return X, (d['target'] if 'target' in d.files else None)


def prep(base=250, final=0):
    os.makedirs(TMP, exist_ok=True)
    if os.path.exists(TMP + 'done'): return
    img = (np.load(ROOT + 'train/pictures.npz')['images'] >= 128).astype(np.uint8); np.save(TMP + 'img.npy', img)
    for m, nu in MICE.items():
        Xs = []
        for s in range(1, 5):
            X, y = load_raw(f'train/{m}/session{s}.npz', nu, base); o = np.argsort(y, kind='stable')
            assert (y[o].reshape(N, 4) == np.arange(N)[:, None]).all(); Xs.append(X[o].reshape(N, 4, nu, base))
        np.save(TMP + f'X_{m}.npy', np.stack(Xs)); print('prep', m, flush=True)
        if final == 1:  # real Task-3 test rows, file row order kept
            T = []; I = []
            for s in range(1, 5):
                d = np.load(ROOT + f'test/task3/{m}/session{s}.npz'); X, _ = load_raw(f'test/task3/{m}/session{s}.npz', nu, base); assert X.shape[0] == N
                T.append(X); I.append(np.array([int(x.split('pic')[1]) for x in d['sample_ids']]))
            np.save(TMP + f'T3_{m}.npy', np.stack(T)); np.save(TMP + f'T3ids_{m}.npy', np.stack(I))
        if final == 2:  # real Task-2 session 5: 2748 rows x 4 trials, file row order kept
            d = np.load(ROOT + f'test/task2/{m}/session5.npz'); X, _ = load_raw(f'test/task2/{m}/session5.npz', nu, base); assert (np.diff(d['group_ptr']) == 4).all() and X.shape[0] == 4 * N
            np.save(TMP + f'T2_{m}.npy', X.reshape(N, 4, nu, base)); np.save(TMP + f'T2ids_{m}.npy', np.array([int(x.split('pic')[1]) for x in d['sample_ids']]))
    open(TMP + 'done', 'w').write('1')


class Data:
    """raw counts on device + multi-view binning. views = [[bin_ms, t0_ms, t1_ms], ...]; features [.., nu, F] = per-unit concat of all views,
    sqrt(count + .375), z-scored per session with statistics of the un-augmented TRAIN repeats only."""
    def __init__(s, m, c, dev):
        X = np.load(TMP + f'X_{m}.npy'); s.sess = c.get('sess', [0, 1, 2, 3]); s.X = torch.tensor(X[s.sess]).to(dev); s.base = X.shape[-1]; s.ms = 250 / s.base
        s.S = len(s.sess); s.nu = X.shape[-2]; s.dev = dev; cols = []; cen = []
        for bw, t0, t1 in c.get('views', [[10, 0, 250]]):
            nb = max(1, round((t1 - t0) / bw)); ed = np.round(np.linspace(t0, t1, nb + 1) / s.ms).astype(int)
            for a, b in zip(ed[:-1], ed[1:]):
                v = np.zeros(s.base, np.float32); v[a:b] = 1; cols.append(v); cen.append((a + b) / 2 * s.ms)
        s.P = torch.tensor(np.stack(cols, 1)).to(dev); s.cen = torch.tensor(cen).to(dev); s.F = s.P.shape[1]; s.ar = torch.arange(s.base, device=dev)
        s.tr = c['tr']; s.a = c.get('aug', {})
        s.mu = torch.zeros(s.S, s.nu, s.F, device=dev); s.sd = torch.zeros_like(s.mu)
        for si in range(s.S):
            f = [s.bin(s.X[si, :, r].float()) for r in s.tr]; m1 = sum(x.sum(0) for x in f) / (N * len(f)); m2 = sum((x * x).sum(0) for x in f) / (N * len(f))
            s.mu[si] = m1; s.sd[si] = (m2 - m1 * m1).clamp_min(0).sqrt() + 1e-3; del f

    def bin(s, x): return torch.sqrt(x @ s.P + .375)

    def feat(s, si, ch, r, aug=False):
        x = s.X[si, ch, r].float(); a = s.a if aug else {}; B = x.shape[0]
        j = int(round(a.get('jit', 0) / s.ms)); ro = int(round(a.get('roll', 0) / s.ms))
        if j > 0 or ro > 0:         # per-spike jitter (+-jit ms, uniform) and whole-trial latency shift (+-roll ms)
            off = torch.zeros(B, s.nu, s.base, dtype=torch.long, device=s.dev)
            if j > 0: off = off + torch.randint(-j, j + 1, off.shape, device=s.dev)
            if ro > 0: off = off + torch.randint(-ro, ro + 1, (B, 1, 1), device=s.dev)
            x = torch.zeros_like(x).scatter_add_(-1, (s.ar + off).clamp_(0, s.base - 1), x)
        if a.get('thin', 0) > 0:    # random thinning: each spike kept with a per-trial probability in [1-thin, 1]
            x = x * (torch.rand_like(x) < 1 - a['thin'] * torch.rand(B, 1, 1, device=s.dev))
        z = (s.bin(x) - s.mu[si]) / s.sd[si]
        if a.get('crop', 0) > 0:    # random time-window crop: features whose bin centre falls in a random 20-80 ms interval are zeroed
            t0 = torch.rand(B, 1, 1, device=s.dev) * 250; L = 20 + 60 * torch.rand(B, 1, 1, device=s.dev)
            on = (torch.rand(B, 1, 1, device=s.dev) < a['crop']); z = z * (~(on & (s.cen > t0) & (s.cen < t0 + L)))
        if a.get('udrop', 0) > 0: z = z * (torch.rand(B, s.nu, 1, device=s.dev) > a['udrop'])
        return z


class SpkEnc(nn.Module):
    def __init__(s, nu, T, c, S=4):
        super().__init__(); H = c.get('H', 1024); E = c.get('E', 256); s.kind = c.get('enc', 'mlp'); s.pin = c.get('pin', .2); p = c.get('pdrop', .3)
        s.gain = nn.Parameter(torch.ones(S, nu, 1)); s.nu = nu; s.T = T
        if s.kind == 'lin': H = nu * T          # linear spike encoder: emb = W x + session bias (Gaussian-likelihood-shaped with score='l2')
        elif s.kind == 'mlp':
            s.l1 = nn.Linear(nu * T, H); s.sb = nn.Parameter(torch.zeros(S, H))
            s.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(H), nn.GELU(), nn.Dropout(p), nn.Linear(H, H)) for _ in range(c.get('L', 2))])
            s.out = nn.Sequential(nn.LayerNorm(H), nn.GELU(), nn.Dropout(p))
        else:                       # transformer over unit tokens
            d = c.get('d', 128); s.tok = nn.Linear(T, d); s.ue = nn.Parameter(torch.randn(nu, d) * .02); s.se = nn.Parameter(torch.zeros(S, 1, d))
            s.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, p * .5, 'gelu', batch_first=True, norm_first=True), c.get('L', 3))
            s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, H), nn.GELU(), nn.Dropout(p))
        s.eb = nn.Parameter(torch.zeros(S, E)); s.emb = nn.Linear(H, E); s.rec = nn.Linear(H, c.get('rr', 16) ** 2)

    def forward(s, x, si):          # x [B,nu,T], si session index (int)
        P = lambda p: p.mean(0) if si is None else p[si]
        x = x * P(s.gain)
        if s.training and s.pin > 0: x = F.dropout(x, s.pin)
        if s.kind == 'lin': return s.emb(x.flatten(1)) + P(s.eb), s.rec(x.flatten(1))
        if s.kind == 'mlp':
            h = s.l1(x.flatten(1)) + P(s.sb)
            for b in s.blocks: h = h + b(h)
        else:
            h = s.tf(s.tok(x) + s.ue + P(s.se)).mean(1)
        h = s.out(h); return s.emb(h), s.rec(h)


class GlyEnc(nn.Module):
    def __init__(s, m, c, S=4):
        super().__init__(); ch = c.get('gch', 32); E = c.get('E', 256); sg = c.get('sign', 1.0); s.rr = c.get('rr', 16)
        th = torch.zeros(S, 3)
        if c.get('init_shift', 1): th[:, :2] = sg * torch.tensor(SHIFT[m])[c.get('sess', [0, 1, 2, 3])] if S == len(c.get('sess', [0, 1, 2, 3])) else 0
        s.th = nn.Parameter(th); g = lambda n: nn.GroupNorm(8, n)
        s.cnn = nn.Sequential(nn.Conv2d(1, ch, 3, padding=1), g(ch), nn.GELU(), nn.Conv2d(ch, ch, 3, stride=2, padding=1), g(ch), nn.GELU(),
                              nn.Conv2d(ch, 2 * ch, 3, stride=2, padding=1), g(2 * ch), nn.GELU(), nn.Conv2d(2 * ch, 4 * ch, 3, stride=2, padding=1), g(4 * ch), nn.GELU(),
                              nn.Flatten(), nn.Dropout(c.get('gdrop', .1)), nn.Linear(4 * ch * 16, E))
        s.sb = nn.Parameter(torch.zeros(S, E)); s.res = nn.Parameter(torch.zeros(N, E)) if c.get('res', 0) else None; s.pres = c.get('pres', .5)
        s.jit = c.get('aug', {}).get('gjit', 0.)

    def warp(s, img, si, th=None):  # img [n,1,64,64] -> retinal image [n,1,64,64] under session transform
        th = s.th[si] if th is None else th; n = img.shape[0]; th = th.expand(n, 3)
        if s.training and s.jit > 0: th = th + torch.cat([(torch.rand(n, 2, device=img.device) - .5) * 2 * s.jit, torch.zeros(n, 1, device=img.device)], 1)
        isc = torch.exp(-th[:, 2] * .1); A = torch.zeros(n, 2, 3, device=img.device)       # log-scale stored x10 for conditioning
        A[:, 0, 0] = isc; A[:, 1, 1] = isc; A[:, 0, 2] = -th[:, 0] * isc / 32; A[:, 1, 2] = -th[:, 1] * isc / 32
        return F.grid_sample(img, F.affine_grid(A, img.shape, align_corners=False), align_corners=False)

    def forward(s, img, si, idx=None, th=None):
        w = s.warp(img, si, th); e = s.cnn(F.avg_pool2d(w, 2)) + (s.sb.mean(0) if si is None else s.sb[si])
        if s.res is not None: r = s.res if idx is None else s.res[idx]; e = e + (F.dropout(r, s.pres) if s.training else r)
        return e, F.adaptive_avg_pool2d(w, s.rr).flatten(1)


def scores(fe, ge, ls, mode='cos'):
    if mode == 'l2': return -ls.exp() * torch.cdist(fe, ge).pow(2) / fe.shape[1]
    return ls.exp() * F.normalize(fe, dim=1) @ F.normalize(ge, dim=1).T


def evaluate(spk, gly, ls, D, img, c, reps):
    """returns per-session log-softmax contrastive scores and recon scores [S,N,N] for the mean over `reps` trial outputs (single rep = single trial)"""
    spk.eval(); gly.eval(); C = []; R = []
    with torch.no_grad():
        for si in range(D.S):
            ge, tg = gly(img, si); lo = 0; rc = 0
            for r in reps:
                fe, rl = spk(D.feat(si, slice(None), r), si); lo = lo + scores(fe, ge, ls, c.get('score', 'cos')) / len(reps); rc = rc + (rl @ tg.T - F.softplus(rl).sum(1, keepdim=True)) / len(reps)
            C.append(torch.log_softmax(lo, 1)); R.append(rc - rc.mean(0, keepdim=True))     # recon score column-centred over the (unlabelled) test trials
    return torch.stack(C), torch.stack(R)


def eval_hold(spk, gly, ls, D, img, c, dev):
    """Task-2-style: session c['hold'] was never seen. Its features are z-scored with its own (label-free) statistics; per-session parameters = mean of the
    trained sessions; glyph position scanned label-free (objective = mean max log-posterior of the 4-trial score). Returns log-softmax [N,N] at the label-free
    position and at the known position (reference only), plus the scan."""
    spk.eval(); gly.eval(); m = c['mouse']; Xh = torch.tensor(np.load(TMP + f'X_{m}.npy')[c['hold']]).to(dev); mode = c.get('score', 'cos')
    with torch.no_grad():
        f = torch.stack([D.bin(Xh[:, r].float()) for r in range(4)]); mu = f.mean((0, 1)); sd = f.std((0, 1)) + 1e-3; f = (f - mu) / sd
        fe = [spk(f[r], None)[0].float() for r in range(4)]; sc0 = gly.th[:, 2].mean().item()
        def sc(dx, dy):
            ge = gly(img, None, None, torch.tensor([dx, dy, sc0], device=dev))[0].float(); return torch.log_softmax(sum(scores(e, ge, ls, mode) for e in fe) / 4 * c.get('hold_T', 2.), 1)
        obj = lambda L: L.max(1).values.mean().item(); ar = torch.arange(N, device=dev); acc = lambda L: (L.argmax(1) == ar).float().mean().item()
        grid = {}; best = None
        for dx in range(-5, 6):
            for dy in range(-5, 6): grid[(dx, dy)] = obj(sc(float(dx), float(dy)))
        b = max(grid, key=grid.get); bx, by = float(b[0]), float(b[1])
        for step in (.5, .25):
            cands = [(bx + i * step, by + j * step) for i in (-1, 0, 1) for j in (-1, 0, 1)]; v = [obj(sc(*p)) for p in cands]; bx, by = cands[int(np.argmax(v))]
        Lf = sc(bx, by); ox, oy = SHIFT[m][c['hold']]; Lo = sc(ox, oy)
        info = dict(fit=[bx, by], known=[ox, oy], top1_fit=round(acc(Lf), 4), top1_known=round(acc(Lo), 4), obj_fit=round(obj(Lf), 4), obj_known=round(obj(Lo), 4),
                    single_top1_known=round(float(np.mean([acc(scores(e, gly(img, None, None, torch.tensor([ox, oy, sc0], device=dev))[0].float(), ls, mode)) for e in fe])), 4))
    return Lf, Lo, info


def metr(Sc):
    ar = torch.arange(N, device=Sc.device); ls = torch.log_softmax(Sc.float(), -1)
    return [round((Sc[s].argmax(1) == ar).float().mean().item(), 4) for s in range(Sc.shape[0])], [round(-ls[s][ar, ar].mean().item(), 3) for s in range(Sc.shape[0])]


def train(c, dev, log=print):
    torch.manual_seed(c['seed']); np.random.seed(c['seed']); m = c['mouse']; nu = MICE[m]
    D = Data(m, c, dev); S = D.S; T = D.F
    img = torch.tensor(np.load(TMP + 'img.npy')).float()[:, None].to(dev)
    spk = SpkEnc(nu, T, c, S).to(dev); gly = GlyEnc(m, c, S).to(dev); ls = nn.Parameter(torch.tensor(math.log(c.get('ls0', 10.))).to(dev))
    tr = c['tr']; B = c.get('B', 256); ep = c['ep']; steps = S * (N * len(tr) // B); lr = c.get('lr', 1e-3); wd = c.get('wd', .05)
    dec = [p for n, p in list(spk.named_parameters()) + list(gly.named_parameters()) if p.ndim > 1 and n not in ('th', 'res')]
    nod = [p for n, p in list(spk.named_parameters()) + list(gly.named_parameters()) if p.ndim <= 1 and n != 'th'] + [ls]
    groups = [dict(params=dec, weight_decay=wd), dict(params=nod, weight_decay=0), dict(params=[gly.th], weight_decay=0, lr=lr * c.get('thlr', 3.))]
    if gly.res is not None: groups.append(dict(params=[gly.res], weight_decay=c.get('reswd', .05)))
    opt = torch.optim.AdamW(groups, lr); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [g.get('lr', lr) for g in groups], total_steps=ep * steps, pct_start=.15)
    lrec = c.get('lrec', .5); pm = D.a.get('mix', 0.); noise = D.a.get('noise', 0.); mxs = c.get('maxsteps', 0); K = c.get('ncand', 0); smooth = c.get('smooth', 0.); trt = torch.tensor(tr, device=dev)
    hist = []; t0 = time.time(); amp = bool(dev.type == 'cuda' and c.get('amp', 1))
    for e in range(ep):
        spk.train(); gly.train(); tl = 0; tc = 0
        order = torch.cat([torch.full((N * len(tr) // B,), s) for s in range(S)])[torch.randperm(steps)]
        perms = [torch.randperm(N * len(tr), device=dev) for _ in range(S)]; ptr = [0] * S
        for it, si in enumerate(order.tolist()):
            if mxs and it >= mxs: break
            ix = perms[si][ptr[si]:ptr[si] + B]; ptr[si] += B; ch = ix // len(tr); r = trt[ix % len(tr)]
            x = D.feat(si, ch, r, True)
            if pm > 0 and len(tr) > 1:      # trial mixing: average with another (independently augmented) train trial of the same char
                r2 = trt[(ix % len(tr) + 1 + torch.randint(0, len(tr) - 1, ix.shape, device=dev)) % len(tr)]
                mk = (torch.rand(len(ix), 1, 1, device=dev) < pm).float(); x = x * (1 - mk) + mk * .5 * (x + D.feat(si, ch, r2, True))
            if noise > 0: x = x + noise * torch.randn_like(x)
            with torch.autocast('cuda', enabled=amp):
                if K and K < N:      # candidate subsampling: the batch's own glyphs + random negatives
                    cand = torch.unique(torch.cat([ch, torch.randperm(N, device=dev)[:K]])); lab = torch.searchsorted(cand, ch)
                else: cand = torch.arange(N, device=dev); lab = ch
                fe, rl = spk(x, si); ge, tg = gly(img[cand], si, cand)
                lo = scores(fe.float(), ge.float(), ls, c.get('score', 'cos')); l1 = F.cross_entropy(lo, lab, label_smoothing=smooth)
                l2 = F.binary_cross_entropy_with_logits(rl.float(), tg.detach()[lab].float())
                loss = l1 + lrec * l2 * 10
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(dec, 5.); opt.step(); sch.step()
            with torch.no_grad(): ls.clamp_(0, math.log(100.))
            tl += l1.item(); tc += l2.item()
        if c.get('save', 0):
            if e + 1 == ep: hist.append(dict(ep=ep, ce=round(tl / steps, 3), t=round(time.time() - t0), th=gly.th.tolist())); log(c['tag'], json.dumps(hist[-1]))
            continue
        if 'hold' in c:
            if (e + 1) % c.get('ev', 10) == 0 or e + 1 == ep:
                Lf, Lo, info = eval_hold(spk, gly, ls, D, img, c, dev); info.update(ep=e + 1, ce=round(tl / steps, 3), t=round(time.time() - t0)); hist.append(info); log(c['tag'], json.dumps(info))
            continue
        if (e + 1) % c.get('ev', 10) == 0 or e + 1 == ep:
            Cs, Rs = evaluate(spk, gly, ls, D, img, c, [c['te']]); a, n = metr(Cs); ra, rn = metr(Rs)
            h = dict(ep=e + 1, ce=round(tl / steps, 3), bce=round(tc / steps, 4), top1=a, nll=n, rtop1=ra, ls=round(ls.exp().item(), 2), th=[[round(v, 2) for v in t] for t in gly.th.tolist()], t=round(time.time() - t0))
            hist.append(h); log(c['tag'], json.dumps(h))
    if c.get('save', 0):
        torch.save(dict(spk=spk.state_dict(), gly=gly.state_dict(), ls=ls.detach().cpu(), F=D.F, P=D.P.cpu()), TMP + f"M_{c['tag']}.pt"); return None, None, hist
    if 'hold' in c: return torch.stack([Lf, Lo]), None, hist
    if c.get('final', 0):       # score the real Task-3 test rows with each session's train statistics and session parameters
        T3 = torch.tensor(np.load(TMP + f'T3_{m}.npy')).to(dev); out = []; spk.eval(); gly.eval()
        with torch.no_grad():
            for si in range(S):
                z = (D.bin(T3[si].float()) - D.mu[si]) / D.sd[si]; out.append(torch.log_softmax(scores(spk(z, si)[0].float(), gly(img, si)[0].float(), ls, c.get('score', 'cos')), 1))
        return torch.stack(out), None, hist
    Cs, Rs = evaluate(spk, gly, ls, D, img, c, [c['te']])
    return Cs, Rs, hist


def sinkL(L, it=10):
    L = L.double()
    for _ in range(it): L = L - torch.logsumexp(L, 0, keepdim=True); L = L - torch.logsumexp(L, 1, keepdim=True)
    return L.float()


def fit_group(cfgs, X4, dev, known=None, win=3.0):
    """ENSEMBLE-level label-free position fit for an unseen session. X4 [N,4,nu,base] raw counts. Every model scores the 4-trial mean (x hold_T) at glyph position
    (its own mean trained transform + a common offset delta); ensemble = mean of the models' log-softmax. delta is searched coarse-to-fine inside +-win px;
    objective = mean max log-posterior after 10 Sinkhorn iterations (each glyph is shown once in the session); the plain objective is reported too.
    Returns dict of score matrices (log-softmax [N,N]) and info."""
    img = torch.tensor(np.load(TMP + 'img.npy')).float()[:, None].to(dev); X4 = X4.to(dev); mods = []; m = cfgs[0]['mouse']
    with torch.no_grad():
        for c in cfgs:
            ck = torch.load(TMP + f"M_{c['tag']}.pt", map_location=dev); S = len(c.get('sess', [0, 1, 2, 3])); spk = SpkEnc(MICE[m], ck['F'], c, S).to(dev); gly = GlyEnc(m, c, S).to(dev)
            spk.load_state_dict(ck['spk']); gly.load_state_dict(ck['gly']); spk.eval(); gly.eval(); P = ck['P'].to(dev)
            f = torch.stack([torch.sqrt(X4[:, r].float() @ P + .375) for r in range(4)]); f = (f - f.mean((0, 1))) / (f.std((0, 1)) + 1e-3)
            mods.append(dict(gly=gly, fe=[spk(f[r], None)[0].float() for r in range(4)], ls=ck['ls'].to(dev), cen=gly.th.mean(0), mode=c.get('score', 'cos'), T=c.get('hold_T', 2.)))
        def sc(dx, dy, absolute=False):
            acc = 0
            for k in mods:
                th = torch.tensor([dx, dy, k['cen'][2].item()], device=dev) if absolute else k['cen'] + torch.tensor([dx, dy, 0.], device=dev)
                ge = k['gly'](img, None, None, th)[0].float(); acc = acc + torch.log_softmax(sum(scores(e, ge, k['ls'], k['mode']) for e in k['fe']) / 4 * k['T'], 1) / len(mods)
            return torch.log_softmax(acc, 1)
        op = lambda L: L.max(1).values.mean().item(); os_ = lambda L: sinkL(L).max(1).values.mean().item()
        grid = {}
        for dx in range(-int(win), int(win) + 1):
            for dy in range(-int(win), int(win) + 1): L = sc(float(dx), float(dy)); grid[(dx, dy)] = (os_(L), op(L))
        fits = {}
        for j, nm in enumerate(('sink', 'plain')):
            b = max(grid, key=lambda q: grid[q][j]); bx, by = float(b[0]), float(b[1]); f_ = (os_, op)[j]
            for step in (.5, .25):
                cands = [(min(max(bx + i * step, -win), win), min(max(by + jj * step, -win), win)) for i in (-1, 0, 1) for jj in (-1, 0, 1)]; v = [f_(sc(*p)) for p in cands]; bx, by = cands[int(np.argmax(v))]
            fits[nm] = (bx, by)
        out = dict(fit=sc(*fits['sink']), mean=sc(0., 0.)); Lp = sc(*fits['plain'])
        cen = torch.stack([k['cen'] for k in mods]).mean(0).tolist()
        info = dict(n=len(mods), fit_sink_delta=list(fits['sink']), fit_plain_delta=list(fits['plain']), mean_transform=[round(v, 3) for v in cen], fit_sink_abs=[round(cen[0] + fits['sink'][0], 3), round(cen[1] + fits['sink'][1], 3)],
                    obj_sink={'fit': round(os_(out['fit']), 4), 'mean': round(os_(out['mean']), 4)}, obj_plain={'fit': round(op(out['fit']), 4), 'mean': round(op(out['mean']), 4), 'plainfit': round(op(Lp), 4)},
                    grid_sink=[[round(grid[(dx, dy)][0], 3) for dx in range(-int(win), int(win) + 1)] for dy in range(-int(win), int(win) + 1)],
                    uniq_argmax_frac={k: round(len(torch.unique(v.argmax(1))) / N, 4) for k, v in out.items()}, mean_maxlogp={k: round(op(v), 3) for k, v in out.items()})
        if known is not None:
            out['known'] = sc(known[0], known[1], True); ar = torch.arange(N, device=dev); acc = lambda L: round((L.argmax(1) == ar).float().mean().item(), 4)
            sacc = lambda L: round((sinkL(L, 50).argmax(1) == ar).float().mean().item(), 4)
            info.update(known=list(known), top1_fit=acc(out['fit']), top1_plainfit=acc(Lp), top1_mean=acc(out['mean']), top1_known=acc(out['known']),
                        sink_top1_fit=sacc(out['fit']), sink_top1_known=sacc(out['known']), sink_top1_mean=sacc(out['mean']), obj_sink_known=round(os_(out['known']), 4))
    return out, info


def worker(wid, cfg):
    dev = torch.device('cuda:%d' % (wid % torch.cuda.device_count()) if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(int(os.environ.get('SIC_THREADS', 2)))
    for c in cfg['jobs'][wid::cfg['nproc']]:
        out = TMP + f"res_{c['tag']}.json"
        if os.path.exists(out): continue
        Cs, Rs, hist = train(c, dev, log=lambda *a: print(*a, flush=True))
        if c.get('save', 0): pass
        elif 'hold' in c or c.get('final', 0): np.save(TMP + f"C_{c['tag']}.npy", Cs.cpu().numpy().astype(np.float16))
        elif cfg.get('export', 0):
            es = cfg.get('exp_sess', [0, 3]); np.save(TMP + f"C_{c['tag']}.npy", Cs[es].cpu().numpy().astype(np.float16)); np.save(TMP + f"R_{c['tag']}.npy", (Rs - Rs.mean(-1, keepdim=True))[es].cpu().numpy().astype(np.float16))
        json.dump(dict(cfg=c, hist=hist), open(out, 'w'))


def main(cfgp):
    cfg = json.load(open(cfgp)); t0 = time.time(); prep(cfg.get('base', 250), cfg.get('final', 0)); print('prep done %.0fs' % (time.time() - t0), 'gpus', torch.cuda.device_count(), flush=True)
    ps = [subprocess.Popen([sys.executable, os.path.abspath(__file__), 'worker', str(w), cfgp]) for w in range(cfg['nproc'])]
    rc = [p.wait() for p in ps]; print('workers', rc, '%.0fs' % (time.time() - t0), flush=True)
    res = {}; groups = {}
    for c in cfg['jobs']:
        p = TMP + f"res_{c['tag']}.json"
        if os.path.exists(p): res[c['tag']] = json.load(open(p)); [groups.setdefault((g, c['mouse']), []).append(c['tag']) for g in c['groups']]
    summ = {}
    for (g, m), tags in groups.items():
        fin = [res[t]['hist'][-1] for t in tags]
        if res[tags[0]]['cfg'].get('save', 0):     # Task-2: ensemble-level position fit on the unseen session (proxy: train session `hold`; real: session 5)
            c0 = res[tags[0]]['cfg']; dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'); cfgs = [res[t]['cfg'] for t in tags]
            if 'hold' in c0:
                out, info = fit_group(cfgs, torch.tensor(np.load(TMP + f'X_{m}.npy')[c0['hold']]), dev, known=SHIFT[m][c0['hold']], win=c0.get('fit_win', 3.0)); keys = ['fit', 'mean', 'known']; fn = f'Hp_{m}.npy'
            else:
                out, info = fit_group(cfgs, torch.tensor(np.load(TMP + f'T2_{m}.npy')), dev, win=c0.get('fit_win', 3.0)); keys = ['fit', 'mean']; fn = f'H5_{m}.npy'; np.save(WK + f'ids5_{m}.npy', np.load(TMP + f'T2ids_{m}.npy'))
            np.save(WK + fn, torch.stack([out[k] for k in keys]).cpu().numpy().astype(np.float16)); summ[f'{g}_{m}'] = info; print('SUMMARY', g, m, json.dumps(info), flush=True); continue
        if res[tags[0]]['cfg'].get('final', 0):
            C = 0
            for t in tags: C = C + torch.tensor(np.load(TMP + f'C_{t}.npy')).float() / len(tags)
            C = torch.log_softmax(C, -1); am = C.argmax(-1); ids = np.load(TMP + f'T3ids_{m}.npy'); assert C.shape == (4, N, N) and ids.shape == (4, N)
            summ[f'{g}_{m}'] = dict(n=len(tags), insample_rep0_top1=np.mean([h['top1'] for h in fin], 0).round(4).tolist(), uniq_argmax_frac=[round(len(torch.unique(am[s])) / N, 4) for s in range(4)],
                                    mean_maxlogp=[round(C[s].max(1).values.mean().item(), 3) for s in range(4)], mean_entropy=[round(-(C[s].exp() * C[s]).sum(1).mean().item(), 3) for s in range(4)])
            np.save(WK + f'C_{g}_{m}.npy', C.numpy().astype(np.float16)); np.save(WK + f'ids_{g}_{m}.npy', ids); print('SUMMARY', g, m, json.dumps(summ[f'{g}_{m}']), flush=True); continue
        if 'hold' in res[tags[0]]['cfg']:
            C = sum(torch.tensor(np.load(TMP + f'C_{t}.npy')).float() for t in tags) / len(tags); ar = torch.arange(N)
            summ[f'{g}_{m}'] = dict(n=len(tags), fits=[h['fit'] for h in fin], top1_fit=[h['top1_fit'] for h in fin], top1_known=[h['top1_known'] for h in fin],
                                    ens_top1_fit=round((C[0].argmax(1) == ar).float().mean().item(), 4), ens_top1_known=round((C[1].argmax(1) == ar).float().mean().item(), 4))
            np.save(WK + f'H_{g}_{m}.npy', torch.log_softmax(C, -1).numpy().astype(np.float16)); print('SUMMARY', g, m, json.dumps(summ[f'{g}_{m}']), flush=True); continue
        if cfg.get('export', 0):
            C = sum(torch.tensor(np.load(TMP + f'C_{t}.npy')).float() for t in tags) / len(tags); R = sum(torch.tensor(np.load(TMP + f'R_{t}.npy')).float() for t in tags) / len(tags)
            a, n = metr(C); ra, rn = metr(R); summ[f'{g}_{m}'].update(ens_top1=a, ens_nll=n, ens_rtop1=ra, ens_rnll=rn)
            np.save(WK + f'C_{g}_{m}.npy', torch.log_softmax(C, -1).numpy().astype(np.float16))
            if g in cfg.get('exp_R', []): np.save(WK + f'R_{g}_{m}.npy', R.numpy().astype(np.float16))
        print('SUMMARY', g, m, json.dumps(summ[f'{g}_{m}']), flush=True)
    json.dump(dict(summary=summ, res=res, secs=time.time() - t0), open(WK + 'results.json', 'w'))
    if any(rc): raise SystemExit(1)


if __name__ == '__main__':
    if sys.argv[1] == 'main': main(sys.argv[2])
    else: worker(int(sys.argv[2]), json.load(open(sys.argv[3])))
