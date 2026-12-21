# Session-5 readout slot, self-trained on unlabeled rows with soft Sinkhorn responsibilities (ENC3 step 3).
# usage: python slot.py fake MOUSE [model files...]   (session-4-blind models; fake session 5 = train session 4; prints top-1)
#        python slot.py real MOUSE                    (all-char models of USE[MOUSE]; writes s5slot keys into s5in_{mouse}.npz)
# env: LAM (ridge tie to init, relative), PTEMP (posterior temperature), ROUNDS
# Slot = per (model, unit) linear map from the pooled core features of a glyph (frozen core, frozen spatial mask, transform fixed at the
# label-free fit) to the 9 response features; initialised from the trained session readouts (weights ~ 1/gap^2), then refitted by
# responsibility-weighted ridge regression tied to the init (closed form M-step of the EM; equivalent to the weighted-MSE slot training).
from lib3 import *
LAM = float(os.environ.get('LAM', '1')); TEMP = float(os.environ.get('PTEMP', '4')); ROUNDS = int(os.environ.get('ROUNDS', '5')); SLOT = os.environ.get('SLOT', 'full')


def pooled(net, F_, mi, th):
    u0 = sum(UL[:mi]); sl = slice(u0, u0 + UL[mi])
    with torch.no_grad(): return (net.warp(F_, th).flatten(2) @ net.mask[sl].T).transpose(1, 2).contiguous()     # 2748,U,C


def init_slot(net, mi, tgt):
    """B0 [U,C,9], b0 [U,9]: gap-weighted combination of the trained session readouts (tgt = index of the new session, e.g. 4)"""
    u0 = sum(UL[:mi]); sl = slice(u0, u0 + UL[mi]); act = net.act
    w = torch.tensor([1.0 / (tgt - s) ** 2 for s in act]); w = w / w.sum()
    with torch.no_grad():
        B0 = sum(wi * torch.einsum('ukc,ukt->uct', net.W[sl] + net.dW[s, sl], net.A[sl]) * net.g[s, sl][:, None, :] for wi, s in zip(w, act))
        b0 = sum(wi * net.b[s, sl] for wi, s in zip(w, act))
    return B0, b0


def pred(P, B, b): return torch.einsum('nuc,uct->nut', P, B) + b[None]      # 2748,U,9


def tosets(y): return {'w4': y[..., :4].reshape(len(y), -1), 'b5': y[..., 4:].reshape(len(y), -1)}


def loglik(T, x, Lw):
    t = (T - T.mean(0)) @ Lw; xw = x @ Lw
    return xw @ t.T - 0.5 * (t ** 2).sum(1)[None]


def sinkhorn(LL, temp, it=30):
    a = (LL / temp).double()
    for _ in range(it): a = a - torch.logsumexp(a, 1, keepdim=True); a = a - torch.logsumexp(a, 0, keepdim=True)
    return (a - torch.logsumexp(a, 1, keepdim=True)).exp().float()


def mstep(P, B0, b0, r, xu, lam):
    """r [rows,chars] responsibilities, xu [rows,U,9] row means. weighted ridge per unit tied to (B0,b0). -> B,b"""
    n = r.sum(0); M = torch.einsum('ic,iut->cut', r, xu) / n.clamp_min(1e-6)[:, None, None]       # chars,U,9
    if SLOT == 'gain':      # only a per-(unit,feature) gain and offset of the init prediction, gain shrunk to 1 (lam relative)
        y0 = pred(P, B0, b0); w = n[:, None, None]; ym = (w * y0).sum(0) / n.sum(); mm = (w * M).sum(0) / n.sum()
        sxx = (w * (y0 - ym) ** 2).sum(0); sxy = (w * (y0 - ym) * (M - mm)).sum(0); a_ = (sxy + lam * sxx) / (sxx + lam * sxx + 1e-9)
        return B0 * a_[:, None, :], (b0 - ym) * a_ + mm
    res = M - pred(P, B0, b0)                                                                      # fit the correction to the init
    Pa = torch.cat([P, torch.ones(P.shape[0], P.shape[1], 1)], 2)                                  # + bias column
    G = torch.einsum('c,cua,cub->uab', n, Pa, Pa); rhs = torch.einsum('c,cua,cut->uat', n, Pa, res)
    dg = torch.diagonal(G, dim1=1, dim2=2)[:, :-1].mean(1)                                         # per-unit scale
    reg = torch.diag_embed(torch.cat([lam * dg[:, None].expand(-1, P.shape[2]), 1e-3 * dg[:, None]], 1))
    D = torch.linalg.solve((G + reg).double(), rhs.double()).float()
    return B0 + D[:, :-1], b0 + D[:, -1]


def chain(Ps, inits, rows, C1, h, lam, temp, rounds, eval_cb=None, tag=''):
    """rows {fs: [N,r,D]} (z-scored block trials used by this chain). returns final templates {fs: [2748,D]} (ensemble mean)"""
    n = rows['b5'].shape[1]; x = {fs: torch.tensor(v.mean(1)) for fs, v in rows.items()}; Lw = whit(C1, n, h)
    xu = torch.cat([x['w4'].reshape(len(x['w4']), -1, 4), x['b5'].reshape(len(x['b5']), -1, 5)], 2)
    cur = list(inits); hist = []
    for rd in range(rounds + 1):
        y = sum(pred(P, B, b) for P, (B, b) in zip(Ps, cur)) / len(Ps); T = tosets(y); hist.append(T)
        if eval_cb is not None: eval_cb(rd, T, tag)
        if rd == rounds: break
        r = sinkhorn(loglik(T['b5'], x['b5'], Lw), temp)
        cur = [mstep(P, B0, b0, r, xu, lam) for P, (B0, b0) in zip(Ps, inits)]
    return hist


if __name__ == '__main__':
    mode, m = sys.argv[1], sys.argv[2]; mi = list(MICE).index(m)
    if mode == 'fake':
        fl = sys.argv[3:] or model_files('nos4', m); d = np.load(O + f'train_{m}_4.npz'); o = np.argsort(d['y'], kind='stable')
        F = {fs: zs(feat(d['X'][o], fs).reshape(2748, 4, -1)) for fs in HEADS}; perm = np.random.default_rng(3).permutation(2748); F = {k: v[perm] for k, v in F.items()}; tgt = 3
    else:
        fl = model_files('all', m); d = np.load(O + f't2_{m}_5.npz'); F = {fs: zs(feat(d['X'], fs)) for fs in HEADS}; perm = None; tgt = 4
    print(mode, m, 'models', [os.path.basename(f) for f in fl], 'LAM', LAM, 'TEMP', TEMP, flush=True)
    models = []
    for f in fl: n_ = load(f); models.append((n_, corefeat(n_)))
    act = models[0][0].act; h = herr(m, act); C1 = noise_cov(F['b5']); x4 = torch.tensor(F['b5'].mean(1)); Lw4 = whit(C1, 4, h)
    if mode == 'fake': delta = fit_delta(models, mi, x4, Lw4, np.zeros(3, np.float32), labels=perm, log=f' {m} fake-s5 label-free fit:')
    else: delta = torch.tensor(np.load(OUT3 + f's5in_{m}.npz')['delta_fit'])
    Ps = [pooled(n_, F_, mi, n_.th[mi, n_.act].mean(0).detach() + delta) for n_, F_ in models]; inits = [init_slot(n_, mi, tgt) for n_, _ in models]
    sh = sum(readout_common(n_, F_, mi, n_.th[mi, n_.act].mean(0).detach() + delta)[:, 4] for n_, F_ in models) / len(models); Tsh = tosets(sh)
    del models

    def top1(LL): return float((LL.argmax(1).numpy() == perm).mean()), float((sinkhorn(LL, 1.0).argmax(1).numpy() == perm).mean())
    if perm is not None: print(' shared readout at fit: top1 %.3f sinkhorn-argmax %.3f' % top1(loglik(Tsh['b5'], x4, Lw4)), flush=True)
    cb = (lambda rd, T, tag: print(f'  [{tag}] round {rd}: 4-trial top1 %.3f sink %.3f (round 0 = gap-weighted init; later rounds are SELF-CONFIRMING: rows trained on)' % top1(loglik(T['b5'], x4, Lw4)), flush=True)) if perm is not None else None
    if os.environ.get('SWEEP'):      # quick tuning: full-4 chains only (self-confirming numbers), configs "lam:temp,lam:temp"
        for c in os.environ['SWEEP'].split(','):
            l_, t_ = map(float, c.split(':')); chain(Ps, inits, F, C1, h, l_, t_, ROUNDS, cb, f'full-4 LAM {l_} T {t_}')
        sys.exit()
    full = chain(Ps, inits, F, C1, h, LAM, TEMP, ROUNDS, cb, 'full-4')
    # leave-one-trial-out chains: chain j never sees trial j; trial j is scored by chain j's templates (single-trial noise)
    Lw1 = whit(C1, 1, h); loto = []; LLr = [0] * (ROUNDS + 1)
    for j in range(4):
        keep = [k for k in range(4) if k != j]; hist = chain(Ps, inits, {fs: v[:, keep] for fs, v in F.items()}, C1, h, LAM, TEMP, ROUNDS); loto.append(hist[-1])
        xj = torch.tensor(F['b5'][:, j])
        for rd in range(ROUNDS + 1): LLr[rd] = LLr[rd] + loglik(hist[rd]['b5'], xj, Lw1)
    if perm is not None:
        for rd in range(ROUNDS + 1): print(f'  [LOTO honest] round {rd}: sum of 4 single-trial LLs, each under the chain that never saw it: top1 %.3f sink %.3f' % top1(LLr[rd]), flush=True)
        LLs = sum(loglik(Tsh['b5'], torch.tensor(F['b5'][:, j]), Lw1) for j in range(4)); print('  [same scoring, shared readout] top1 %.3f sink %.3f' % top1(LLs), flush=True)
    if mode == 'real':
        f = OUT3 + f's5in_{m}.npz'; o = np.load(f); assert not any(k.startswith('s5slot') for k in o.files); sv = {'s5slot_models': o['models']}; o.close()
        for fs in HEADS:
            sv[f's5slot_{fs}'] = full[-1][fs].numpy().astype(np.float32); sv[f's5slot_{fs}_init'] = full[0][fs].numpy().astype(np.float32)
            sv[f's5slot_{fs}_loto'] = np.stack([l[fs].numpy() for l in loto]).astype(np.float32)
        sv['s5slot_doc'] = f'LAM {LAM} TEMP {TEMP} ROUNDS {ROUNDS}; _loto[j] = slot trained without trial j of every session-5 row'
        np.savez(OUT3 + f's5slot_{m}.npz', **sv); npz_append(f, sv, OUT3 + f'tmp/s5in_tmp_{m}.npz'); print('saved slot keys', flush=True)
