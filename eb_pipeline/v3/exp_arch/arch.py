# SiClink spikes -> glyph decoder ARCHITECTURE BAKE-OFF. Data prep / augmentation / glyph encoder / metrics copied from exp_dec/dec.py (fin1) so numbers are comparable.
# usage: python arch.py main config.json | python arch.py worker WID config.json.   Exports ONLY results.json.
import os, sys, json, time, subprocess, math, traceback
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = os.environ.get('SIC_DATA', '/kaggle/input/competitions/siclink-mouse-visual-reconstruction-bci-challenge/siclink_chinese_character_decoding_dataset/')
if not os.path.exists(ROOT + 'train/pictures.npz'):     # the mount point differs between Kaggle accounts / image versions: locate the dataset under /kaggle/input
    for _dp, _dn, _fn in os.walk('/kaggle/input'):
        if 'pictures.npz' in _fn and os.path.basename(_dp) == 'train' and os.path.isdir(os.path.dirname(_dp) + '/train/mice1'): ROOT = os.path.dirname(_dp) + '/'; break
WK = os.environ.get('SIC_WORK', '/kaggle/working/'); TMP = os.environ.get('SIC_TMP', '/tmp/sicarch/')
MICE = {'mice1': 134, 'mice2': 78}; NALL = 2748; N = NALL
SHIFT = {'mice1': [(-3.18, .25), (-1.06, 1.70), (2.81, -2.19), (1.43, .24)], 'mice2': [(.72, -2.19), (-1.00, 2.46), (.27, -.46), (0., .20)]}


def load_raw(p, nu, bins=50):
    d = np.load(ROOT + p); tp = d['trial_ptr']; ss = d['spike_samples']; ui = d['unit_index']
    nt = len(tp) - 1; tr = np.repeat(np.arange(nt), np.diff(tp)); b = np.minimum(ss // (7500 // bins), bins - 1)
    X = np.zeros((nt, nu, bins), np.uint8); np.add.at(X, (tr, ui, b), 1)
    return X, (d['target'] if 'target' in d.files else None)


def prep(base, mice):
    os.makedirs(TMP, exist_ok=True)
    if os.path.exists(TMP + 'done'): return
    img = (np.load(ROOT + 'train/pictures.npz')['images'] >= 128).astype(np.uint8); np.save(TMP + 'img.npy', img[:N])
    for m in mice:
        nu = MICE[m]; Xs = []
        for s in range(1, 5):
            X, y = load_raw(f'train/{m}/session{s}.npz', nu, base); o = np.argsort(y, kind='stable')
            assert (y[o].reshape(NALL, 4) == np.arange(NALL)[:, None]).all(); Xs.append(X[o].reshape(NALL, 4, nu, base)[:N])
        np.save(TMP + f'X_{m}.npy', np.stack(Xs)); print('prep', m, flush=True)
    open(TMP + 'done', 'w').write('1')


class Data:
    """raw counts on device + multi-view binning (identical to dec.py). features [.., nu, F], sqrt(count + .375), z-scored per session with TRAIN-repeat statistics."""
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
        s.Z = None      # template arms: clean z-features of the TRAIN repeats [S, N, len(tr), nu, F], cached once (templates never contain the test repeat)
        if (c.get('tmpl', '') or c.get('proto', 0) or c.get('xproto', 0)) and c.get('taug', 'cache') == 'cache':
            s.Z = torch.stack([torch.stack([(s.bin(s.X[si, :, r].float()) - s.mu[si]) / s.sd[si] for r in s.tr], 1) for si in range(s.S)])

    def bin(s, x): return torch.sqrt(x @ s.P + .375)

    def feat(s, si, ch, r, aug=False):
        x = s.X[si, ch, r].float(); a = s.a if aug else {}; B = x.shape[0]
        j = int(round(a.get('jit', 0) / s.ms)); ro = int(round(a.get('roll', 0) / s.ms))
        if j > 0 or ro > 0:
            off = torch.zeros(B, s.nu, s.base, dtype=torch.long, device=s.dev)
            if j > 0: off = off + torch.randint(-j, j + 1, off.shape, device=s.dev)
            if ro > 0: off = off + torch.randint(-ro, ro + 1, (B, 1, 1), device=s.dev)
            x = torch.zeros_like(x).scatter_add_(-1, (s.ar + off).clamp_(0, s.base - 1), x)
        if a.get('thin', 0) > 0:
            x = x * (torch.rand_like(x) < 1 - a['thin'] * torch.rand(B, 1, 1, device=s.dev))
        return s.zaug((s.bin(x) - s.mu[si]) / s.sd[si], a)

    def zaug(s, z, a):              # z-space part of the augmentation: random time-window crop + unit dropout
        B = z.shape[0]
        if a.get('crop', 0) > 0:
            t0 = torch.rand(B, 1, 1, device=s.dev) * 250; L = 20 + 60 * torch.rand(B, 1, 1, device=s.dev)
            on = (torch.rand(B, 1, 1, device=s.dev) < a['crop']); z = z * (~(on & (s.cen > t0) & (s.cen < t0 + L)))
        if a.get('udrop', 0) > 0: z = z * (torch.rand(B, s.nu, 1, device=s.dev) > a['udrop'])
        return z

    def tfeat(s, si, ch, ri, aug=False):    # template trial features; ri = index INTO the train-repeat list (tensor per row or int)
        if s.Z is None: return s.feat(si, ch, torch.tensor(s.tr, device=s.dev)[ri] if torch.is_tensor(ri) else s.tr[ri], aug)   # taug='full': full spike-level augmentation (slow)
        z = s.Z[si, ch, ri]; return s.zaug(z, s.a) if aug else z                                       # default: cached clean features + z-space augmentation only (cheap)


class SpkEnc(nn.Module):
    """kinds: lin | mlp (dec.py reference) | fac (low-rank unit x time) | tcn (conv over time, units = channels) | tf (unit-token transformer)."""
    def __init__(s, nu, T, c, S=4):
        super().__init__(); H = c.get('H', 1024); E = c.get('E', 256); s.kind = c.get('enc', 'mlp'); s.pin = c.get('pin', .2); p = c.get('pdrop', .3)
        s.gain = nn.Parameter(torch.ones(S, nu, 1)); s.nu = nu; s.T = T
        blocks = lambda L: nn.ModuleList([nn.Sequential(nn.LayerNorm(H), nn.GELU(), nn.Dropout(p), nn.Linear(H, H)) for _ in range(L)])
        if s.kind == 'lin': H = nu * T
        elif s.kind == 'mlp':
            s.l1 = nn.Linear(nu * T, H); s.sb = nn.Parameter(torch.zeros(S, H)); s.blocks = blocks(c.get('L', 2)); s.out = nn.Sequential(nn.LayerNorm(H), nn.GELU(), nn.Dropout(p))
        elif s.kind == 'fac':       # shared temporal basis (K) -> per-unit temporal kernels (Q per unit, mixtures of the basis) -> rank-R linear map -> residual MLP
            K = c.get('K', 8); Q = c.get('Q', 4); R = c.get('R', 128)
            s.tb = nn.Linear(T, K, bias=False); s.uk = nn.Parameter(torch.randn(nu, K, Q) / math.sqrt(K)); s.lr = nn.Linear(nu * Q, R, bias=False)
            s.l1 = nn.Linear(R, H); s.sb = nn.Parameter(torch.zeros(S, H)); s.blocks = blocks(c.get('L', 2)); s.out = nn.Sequential(nn.LayerNorm(H), nn.GELU(), nn.Dropout(p))
        elif s.kind == 'tcn':       # units as channels, dilated residual convs over time, learned temporal attention pooling (4 heads) + max pooling
            C = c.get('C', 192); g = lambda: nn.GroupNorm(8, C)
            s.c1 = nn.Conv1d(nu, C, 5, padding=2); s.sb = nn.Parameter(torch.zeros(S, C, 1))
            s.blocks = nn.ModuleList([nn.Sequential(g(), nn.GELU(), nn.Dropout(p * .5), nn.Conv1d(C, C, 3, padding=d, dilation=d)) for d in c.get('dil', [1, 2, 4])])
            s.pw = nn.Parameter(torch.zeros(4, T)); s.out = nn.Sequential(nn.LayerNorm(5 * C), nn.Linear(5 * C, H), nn.GELU(), nn.Dropout(p))
        else:                       # transformer over unit tokens; utok=1: per-unit tokenizer (each unit has its own T->d map), else shared tokenizer + unit embedding
            d = c.get('d', 128); s.utok = c.get('utok', 0); s.ue = nn.Parameter(torch.randn(nu, d) * .02); s.se = nn.Parameter(torch.zeros(S, 1, d)); s.cls = nn.Parameter(torch.randn(1, 1, d) * .02)
            if s.utok: s.wu = nn.Parameter(torch.randn(nu, T, d) / math.sqrt(T))
            else: s.tok = nn.Linear(T, d)
            s.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, c.get('ff', 4) * d, c.get('tdrop', .1), 'gelu', batch_first=True, norm_first=True), c.get('L', 3), enable_nested_tensor=False)
            s.out = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, H), nn.GELU(), nn.Dropout(p))
        s.eb = nn.Parameter(torch.zeros(S, E)); s.emb = nn.Linear(H, E); s.rec = nn.Linear(H, c.get('rr', 16) ** 2)
        if c.get('tmpl', '') == 'head': s.temb = nn.Linear(H, E); nn.init.zeros_(s.temb.weight)   # siamese template branch, zero-init: starts as the plain decoder
        if c.get('tmpl', '') == 'same': s.alpha = nn.Parameter(torch.ones(()))  # centroid shrinkage factor (lin encoder = arm F)
        if c.get('proto', 0):       # extra logit: -|L x - alpha L template|^2 (learned linear metric on the raw features, same-session train-trial template)
            s.pl = nn.Linear(nu * T, E, bias=False); s.alpha = nn.Parameter(torch.ones(())); s.ls2 = nn.Parameter(torch.tensor(math.log(10.)))
        if c.get('xproto', 0):      # same with the candidate's templates from the OTHER sessions
            s.plx = nn.Linear(nu * T, E, bias=False); s.alphax = nn.Parameter(torch.ones(())); s.ls3 = nn.Parameter(torch.tensor(math.log(10.)))
        if c.get('pair', 0): s.pp = nn.Sequential(nn.Linear(E, E), nn.GELU(), nn.Linear(E, 128))   # projection head of the trial-pair loss

    def pq(s, x, si, k=0):          # linear prototype-space projection of raw features
        x = x * s.gain[si]
        if s.training and s.pin > 0: x = F.dropout(x, s.pin)
        return (s.plx if k else s.pl)(x.flatten(1)).float()

    def forward(s, x, si):          # x [B,nu,T] -> emb [B,E], recon logits, hidden h
        x = x * s.gain[si]
        if s.training and s.pin > 0: x = F.dropout(x, s.pin)
        if s.kind == 'lin': h = x.flatten(1); return s.emb(h) + s.eb[si], s.rec(h), h
        if s.kind in ('mlp', 'fac'):
            if s.kind == 'fac': x = s.tb(x); x = s.lr(torch.einsum('buk,ukq->buq', x, s.uk.to(x.dtype)).flatten(1))
            else: x = x.flatten(1)
            h = s.l1(x) + s.sb[si]
            for b in s.blocks: h = h + b(h)
        elif s.kind == 'tcn':
            h = s.c1(x) + s.sb[si]
            for b in s.blocks: h = h + b(h)
            h = torch.cat([torch.einsum('bct,kt->bck', h, torch.softmax(s.pw, 1).to(h.dtype)).flatten(1), h.amax(2)], 1)
        else:
            t = (torch.einsum('but,utd->bud', x, s.wu.to(x.dtype)) if s.utok else s.tok(x)) + s.ue + s.se[si]
            t = s.tf(torch.cat([s.cls.expand(len(t), 1, -1).to(t.dtype), t], 1)); h = torch.cat([t[:, 0], t[:, 1:].mean(1)], 1)
        h = s.out(h); return (s.emb(h) if s.kind == 'mlp' else s.emb(h) + s.eb[si]), s.rec(h), h     # mlp: no session bias on the embedding, exactly as dec.py


class GlyEnc(nn.Module):            # identical to dec.py
    def __init__(s, m, c, S=4):
        super().__init__(); ch = c.get('gch', 32); E = c.get('E', 256); sg = c.get('sign', 1.0); s.rr = c.get('rr', 16)
        th = torch.zeros(S, 3)
        if c.get('init_shift', 1): th[:, :2] = sg * torch.tensor(SHIFT[m])[c.get('sess', [0, 1, 2, 3])] if S == len(c.get('sess', [0, 1, 2, 3])) else 0
        s.th = nn.Parameter(th); g = lambda n: nn.GroupNorm(8, n)
        s.cnn = nn.Sequential(nn.Conv2d(1, ch, 3, padding=1), g(ch), nn.GELU(), nn.Conv2d(ch, ch, 3, stride=2, padding=1), g(ch), nn.GELU(),
                              nn.Conv2d(ch, 2 * ch, 3, stride=2, padding=1), g(2 * ch), nn.GELU(), nn.Conv2d(2 * ch, 4 * ch, 3, stride=2, padding=1), g(4 * ch), nn.GELU(),
                              nn.Flatten(), nn.Dropout(c.get('gdrop', .1)), nn.Linear(4 * ch * 16, E))
        s.sb = nn.Parameter(torch.zeros(S, E)); s.jit = c.get('aug', {}).get('gjit', 0.)

    def warp(s, img, si):
        th = s.th[si]; n = img.shape[0]; th = th.expand(n, 3)
        if s.training and s.jit > 0: th = th + torch.cat([(torch.rand(n, 2, device=img.device) - .5) * 2 * s.jit, torch.zeros(n, 1, device=img.device)], 1)
        isc = torch.exp(-th[:, 2] * .1); A = torch.zeros(n, 2, 3, device=img.device)
        A[:, 0, 0] = isc; A[:, 1, 1] = isc; A[:, 0, 2] = -th[:, 0] * isc / 32; A[:, 1, 2] = -th[:, 1] * isc / 32
        return F.grid_sample(img, F.affine_grid(A, img.shape, align_corners=False), align_corners=False)

    def forward(s, img, si):
        w = s.warp(img, si); return s.cnn(F.avg_pool2d(w, 2)) + s.sb[si], F.adaptive_avg_pool2d(w, s.rr).flatten(1)


def scores(fe, ge, ls, mode='cos'):
    if mode == 'l2': return -ls.exp() * torch.cdist(fe, ge).pow(2) / fe.shape[1]
    return ls.exp() * F.normalize(fe, dim=1) @ F.normalize(ge, dim=1).T


def cands(spk, gly, D, img, c, si, cand, ex=None, train=True):
    """candidate side: (embedding [n,E] or None, recon targets, dict of prototype projections).
    Templates = mean TRAIN-repeat response of the candidate. Same session (tmpl / proto): train = mean of the 2 train repeats != ex, so the query trial is
    never inside its own template and positives / negatives have the same noise level; test = mean of all 3 train repeats.
    Other sessions (xproto): all train repeats (no leak possible); train = one random other session, test = mean over the other sessions."""
    e = None; tg = None; P = {}; tr = D.tr; trt = torch.tensor(tr, device=D.dev); tm = c.get('tmpl', '')
    if not c.get('nogly', 0): e, tg = gly(img[cand], si); e = e.float()
    if tm or c.get('proto', 0):
        if train: t = .5 * (D.tfeat(si, cand, (ex + 1) % 3, True) + D.tfeat(si, cand, (ex + 2) % 3, True))
        else: t = sum(D.tfeat(si, cand, k) for k in range(len(tr))) / len(tr)
        if tm: te, _, ht = spk(t, si); te = spk.alpha * te.float() if tm == 'same' else spk.temb(ht).float(); e = te if e is None else e + te
        if c.get('proto', 0): P['p'] = spk.alpha * spk.pq(t, si, 0)
    if c.get('xproto', 0) and D.S > 1:
        oth = [s2 for s2 in range(D.S) if s2 != si]
        if train: oth = [oth[np.random.randint(len(oth))]]
        P['px'] = spk.alphax * sum(spk.pq(sum(D.tfeat(s2, cand, k, train) for k in range(len(tr))) / len(tr), s2, 1) for s2 in oth) / len(oth)
    return e, tg, P


def logit(spk, fe, x, si, ce, P, ls, mode):
    lo = scores(fe.float(), ce.float(), ls, mode)
    if 'p' in P: q = spk.pq(x, si, 0); lo = lo - spk.ls2.exp() * torch.cdist(q, P['p']).pow(2) / q.shape[1]
    if 'px' in P: q = spk.pq(x, si, 1); lo = lo - spk.ls3.exp() * torch.cdist(q, P['px']).pow(2) / q.shape[1]
    return lo


def evaluate(spk, gly, ls, D, img, c, te):
    spk.eval(); gly.eval(); C = []; allc = torch.arange(N, device=D.dev)
    with torch.no_grad():
        for si in range(D.S):
            ce, _, P = cands(spk, gly, D, img, c, si, allc, train=False); x = D.feat(si, allc, te)
            C.append(torch.log_softmax(logit(spk, spk(x, si)[0], x, si, ce, P, ls, c.get('score', 'cos')), 1))
    return torch.stack(C)


def metr(Sc):
    ar = torch.arange(N, device=Sc.device); k = min(5, N)
    return ([round((Sc[s].argmax(1) == ar).float().mean().item(), 4) for s in range(Sc.shape[0])], [round(-Sc[s][ar, ar].mean().item(), 3) for s in range(Sc.shape[0])],
            [round((Sc[s].topk(k, 1).indices == ar[:, None]).any(1).float().mean().item(), 4) for s in range(Sc.shape[0])])


def train(c, dev, log=print, t_end=1e18):
    torch.manual_seed(c['seed']); np.random.seed(c['seed']); m = c['mouse']; nu = MICE[m]
    D = Data(m, c, dev); S = D.S; T = D.F
    img = torch.tensor(np.load(TMP + 'img.npy')).float()[:, None].to(dev)
    spk = SpkEnc(nu, T, c, S).to(dev); gly = GlyEnc(m, c, S).to(dev); ls = nn.Parameter(torch.tensor(math.log(c.get('ls0', 10.))).to(dev))
    tr = c['tr']; B = c.get('B', 256); ep = c['ep']; steps = S * (N * len(tr) // B); lr = c.get('lr', 1e-3); wd = c.get('wd', .05)
    named = list(spk.named_parameters()) + list(gly.named_parameters())
    dec = [p for n, p in named if p.ndim > 1 and n != 'th']; nod = [p for n, p in named if p.ndim <= 1 and n != 'th'] + [ls]
    groups = [dict(params=dec, weight_decay=wd), dict(params=nod, weight_decay=0), dict(params=[gly.th], weight_decay=0, lr=lr * c.get('thlr', 3.))]
    opt = torch.optim.AdamW(groups, lr); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [g.get('lr', lr) for g in groups], total_steps=ep * steps, pct_start=c.get('warm', .15))
    lrec = c.get('lrec', .5); pm = D.a.get('mix', 0.); noise = D.a.get('noise', 0.); mxs = c.get('maxsteps', 0); K = c.get('ncand', 0); trt = torch.tensor(tr, device=dev); nt = len(tr)
    tm = c.get('tmpl', ''); pair = c.get('pair', 0); tau = c.get('tau', .1); mode = c.get('score', 'cos')
    if tm or c.get('proto', 0): assert nt == 3 and pm == 0, 'template arms need 3 train repeats and no trial mixing (the mix partner would be inside the template)'
    hist = []; t0 = time.time(); amp = bool(dev.type == 'cuda' and c.get('amp', 1)); npar = 0; trunc = False
    for e in range(ep):
        spk.train(); gly.train(); tl = 0; tp = 0
        order = torch.cat([torch.full((N * nt // B,), s) for s in range(S)])[torch.randperm(steps)]
        perms = [torch.randperm(N * nt, device=dev) for _ in range(S)]; ptr = [0] * S
        for it, si in enumerate(order.tolist()):
            if mxs and it >= mxs: break
            ix = perms[si][ptr[si]:ptr[si] + B]; ptr[si] += B; ch = ix // nt; ri = ix % nt; nb = len(ix)
            ri2 = (ri + 1 + torch.randint(0, max(nt - 1, 1), ix.shape, device=dev)) % nt      # another train repeat of the same glyph
            x = D.feat(si, ch, trt[ri], True)
            if pm > 0 and nt > 1:       # trial mixing (dec.py)
                mk = (torch.rand(nb, 1, 1, device=dev) < pm).float(); x = x * (1 - mk) + mk * .5 * (x + D.feat(si, ch, trt[ri2], True))
            if noise > 0: x = x + noise * torch.randn_like(x)
            if pair:                    # second trial of the same glyphs: the third repeat of the same session (never the query or its mix partner) or any train repeat of another session
                if S == 1 or np.random.rand() < .5: si2 = si; ri3 = (3 - ri - ri2) if nt == 3 else ri2
                else: si2 = [s2 for s2 in range(S) if s2 != si][np.random.randint(S - 1)]; ri3 = torch.randint(0, nt, ix.shape, device=dev)
                x2 = D.feat(si2, ch, trt[ri3], True)
                if noise > 0: x2 = x2 + noise * torch.randn_like(x2)
            with torch.autocast('cuda', enabled=amp):
                if K and K < N: cand = torch.unique(torch.cat([ch, torch.randperm(N, device=dev)[:K]])); lab = torch.searchsorted(cand, ch)
                else: cand = torch.arange(N, device=dev); lab = ch
                ex = None; valid = torch.ones(nb, dtype=torch.bool, device=dev)
                if tm or c.get('proto', 0): ex = torch.randint(0, 3, cand.shape, device=dev); ex[lab] = ri; valid = ex[lab] == ri     # duplicates of a glyph in the batch: keep only the consistent query
                fe, rl, h = spk(x, si); ce, tg, P = cands(spk, gly, D, img, c, si, cand, ex, True)
                l1 = F.cross_entropy(logit(spk, fe, x, si, ce, P, ls, mode)[valid], lab[valid]); loss = l1
                if tg is not None and lrec > 0: loss = loss + lrec * 10 * F.binary_cross_entropy_with_logits(rl.float(), tg.detach()[lab].float())
                if pair:
                    fe2, rl2, _ = spk(x2, si2); ce2, tg2, _ = cands(spk, gly, D, img, c, si2, cand, None, True)
                    l1b = F.cross_entropy(scores(fe2.float(), ce2.float(), ls, mode), lab); loss = .5 * (loss + l1b + lrec * 10 * F.binary_cross_entropy_with_logits(rl2.float(), tg2.detach()[lab].float()))
                    z1 = F.normalize(spk.pp(fe).float(), dim=1); z2 = F.normalize(spk.pp(fe2).float(), dim=1); lg = z1 @ z2.T / tau; M = (ch[:, None] == ch[None]).float(); M = M / M.sum(1, keepdim=True)
                    lp = -.5 * ((M * torch.log_softmax(lg, 1)).sum(1).mean() + (M * torch.log_softmax(lg.T, 1)).sum(1).mean()); loss = loss + pair * lp; tp += lp.item()
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(dec, 5.)
            if not npar: npar = int(sum(p.numel() for n, p in named if p.grad is not None))
            opt.step(); sch.step()
            with torch.no_grad(): ls.clamp_(0, math.log(100.))
            tl += l1.item()
        late = time.time() > t_end
        if (e + 1) % c.get('ev', 10) == 0 or e + 1 == ep or late:
            a, n, a5 = metr(evaluate(spk, gly, ls, D, img, c, c['te']))
            hh = dict(ep=e + 1, ce=round(tl / steps, 3), top1=a, nll=n, top5=a5, ls=round(ls.exp().item(), 2), t=round(time.time() - t0))
            if pair: hh['lpair'] = round(tp / steps, 3)
            hist.append(hh); log(c['tag'], json.dumps(hh))
        if late: trunc = True; break
    return hist, npar, trunc


def worker(wid, cfg):
    global N
    N = cfg.get('nsub', NALL)
    dev = torch.device('cuda:%d' % (wid % torch.cuda.device_count()) if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(int(os.environ.get('SIC_THREADS', 2))); T0 = cfg['t0']
    for c in cfg['jobs'][wid::cfg['nproc']]:
        out = TMP + f"res_{c['tag']}.json"; t1 = time.time(); r = dict(arm=c['arm'], mouse=c['mouse'], seed=c['seed'], hist=[], params=0, err='')
        if os.path.exists(out): continue        # finished, or started in an earlier pass and the process died (placeholder below)
        json.dump(dict(r, err='not finished: still running, or the worker process died in this job'), open(out, 'w'))
        try:
            if time.time() - T0 > cfg.get('skip_after', 1e18): r['err'] = 'skipped: time budget'
            else:
                r['hist'], r['params'], tru = train(c, dev, log=lambda *a: print(*a, flush=True), t_end=T0 + cfg.get('stop_after', 1e18))
                if tru: r['err'] = 'truncated: time budget'
        except Exception:
            r['err'] = traceback.format_exc()[-1500:]; print('ERROR', c['tag'], r['err'], flush=True)
            if dev.type == 'cuda': torch.cuda.empty_cache()
        r['secs'] = round(time.time() - t1); json.dump(r, open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)


def collect(cfg, t0, status):
    jobs = {}; arms = {}
    for c in cfg['jobs']:
        p = TMP + f"res_{c['tag']}.json"
        if os.path.exists(p): jobs[c['tag']] = json.load(open(p))
    for c in cfg['jobs']:
        a = arms.setdefault(c['arm'], dict(desc=c.get('desc', ''), cfg={k: v for k, v in c.items() if k not in ('tag', 'arm', 'desc', 'mouse', 'seed')}))
        r = jobs.get(c['tag']); d = a.setdefault(c['mouse'], dict(n_ok=0, params=0, secs=[], errors=[], by_epoch=[]))
        if r is None: continue
        d['secs'].append(r.get('secs', -1))
        if r['err']: d['errors'].append(f"seed{r['seed']}: " + r['err'])
        if r['hist']: d['n_ok'] += 1; d['params'] = r['params']; d.setdefault('_h', []).append(r['hist'])
    for an, a in arms.items():
        for m in MICE:
            d = a.get(m)
            if not d or '_h' not in d: continue
            hs = d.pop('_h')
            for epv in sorted({h['ep'] for hh in hs for h in hh}):
                rows = [h for hh in hs for h in hh if h['ep'] == epv]; mean = lambda k: np.mean([h[k] for h in rows], 0).round(4).tolist()
                t1 = mean('top1'); nl = mean('nll'); t5 = mean('top5')
                d['by_epoch'].append(dict(ep=epv, n_seeds=len(rows), top1_per_session=t1, nll_per_session=nl, top5_per_session=t5, top1_mean=round(float(np.mean(t1)), 4), nll_mean=round(float(np.mean(nl)), 3),
                                          top5_mean=round(float(np.mean(t5)), 4), top1_per_seed=[round(float(np.mean(h['top1'])), 4) for h in rows]))
    res = dict(status=status, protocol='train repeats 0,1,2 -> single trials of repeat 3; top-1 / top-5 / NLL out of %d glyphs; mean over seeds; per session s1..s4' % N, secs=round(time.time() - t0),
               n_jobs=len(cfg['jobs']), n_done=sum('secs' in r for r in jobs.values()), data_root=ROOT, arms=arms, jobs=jobs)
    json.dump(res, open(WK + 'results.json.tmp', 'w')); os.replace(WK + 'results.json.tmp', WK + 'results.json'); return res


def main(cfgp):
    global N
    cfg = json.load(open(cfgp)); N = cfg.get('nsub', NALL); t0 = time.time(); cfg['t0'] = t0; json.dump(cfg, open(cfgp, 'w'))
    prep(cfg.get('base', 250), sorted({c['mouse'] for c in cfg['jobs']})); print('prep done %.0fs' % (time.time() - t0), 'gpus', torch.cuda.device_count(), flush=True)
    ps = [subprocess.Popen([sys.executable, os.path.abspath(__file__), 'worker', str(w), cfgp]) for w in range(cfg['nproc'])]; last = 0
    rcs = []
    for pas in range(2):        # pass 2 only if a worker process died (hard crash): the remaining jobs of that worker are run, the job it died in is not retried
        if pas: ps = [subprocess.Popen([sys.executable, os.path.abspath(__file__), 'worker', str(w), cfgp]) for w in range(cfg['nproc']) if rcs[0][w]]
        while any(p.poll() is None for p in ps):
            time.sleep(5)
            if time.time() - last > 120: collect(cfg, t0, 'running'); last = time.time()
        rcs.append([p.returncode for p in ps]); print('workers pass', pas, rcs[-1], '%.0fs' % (time.time() - t0), flush=True)
        if not any(rcs[0]): break
    res = collect(cfg, t0, 'complete' if not any(rcs[0]) else 'complete with worker crashes, exit codes per pass %s' % rcs)
    for an, a in res['arms'].items():
        for m in MICE:
            d = a.get(m)
            if not d: continue
            for b in d['by_epoch']: print('SUMMARY', an, m, 'ep', b['ep'], 'top1', b['top1_mean'], 'nll', b['nll_mean'], 'top5', b['top5_mean'], 'per_session_top1', b['top1_per_session'], 'seeds', b['top1_per_seed'], 'params', d['params'], 'secs', d['secs'], flush=True)
            for er in d['errors']: print('SUMMARY-ERROR', an, m, er.strip().splitlines()[-1][:300], flush=True)
    for f in os.listdir(WK):
        if f != 'results.json' and os.path.isfile(WK + f) and f.endswith(('.npy', '.tmp')): os.remove(WK + f)


if __name__ == '__main__':
    if sys.argv[1] == 'main': main(sys.argv[2])
    else: worker(int(sys.argv[2]), json.load(open(sys.argv[3])))
