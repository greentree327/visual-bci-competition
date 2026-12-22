# Transductive in-network self-training (EM) of a readout slot for an UNLABELED session (Task 2).  exp_gpu2
#   proxy: session-4-blind models (kind nos4), unlabeled session = train session 4 (rows shuffled, labels only used for reporting)
#   real : all-session models (kind all), unlabeled session = test session 5
# E: ensemble-mean slot templates -> Gaussian LL (shrunk full noise covariance + model error) rows x 2748 chars -> Sinkhorn targets
# M: fine-tune slot (dW,g,b[,th][,dM,dA]) [+ shared readout params][+ core] of every model on the soft targets (weighted whitened MSE)
# usage: python st.py main config.json | python st.py worker WID runs.json
import copy
import klib
from klib import *

MDIR = TMP + 'mdl/'


def sinkhorn(LL, temp, it=30):
    a = (LL / temp).double()
    for _ in range(it): a = a - torch.logsumexp(a, 1, keepdim=True); a = a - torch.logsumexp(a, 0, keepdim=True)
    return (a - torch.logsumexp(a, 1, keepdim=True)).exp().float()


def whitm(C, n, h, dev):
    Sg = torch.tensor((0.5 * C + 0.5 * np.diag(np.diag(C))) / n + np.diag(h)); ev, V = torch.linalg.eigh(Sg)
    return ((V / ev.sqrt()) @ V.T).float().to(dev)


def loglik(T, x, Lw):
    t = (T - T.mean(0)) @ Lw; xw = x @ Lw
    return xw @ t.T - 0.5 * (t ** 2).sum(1)[None]


class Slot(nn.Module):
    def __init__(s, net, tgt, th0, init='gap', extra=0):
        super().__init__(); act = net.act
        w = torch.tensor([1.0 / (tgt - a) ** 2 if init == 'gap' else 1.0 for a in act]); w = (w / w.sum()).to(net.dW.device)
        with torch.no_grad():
            s.dW = nn.Parameter(torch.einsum('s,sukc->ukc', w, net.dW[act])); s.g = nn.Parameter(torch.einsum('s,sut->ut', w, net.g[act]))
            s.b = nn.Parameter(torch.einsum('s,sut->ut', w, net.b[act])); s.th = nn.Parameter(th0.clone().to(net.dW.device))
        s.extra = extra
        s.dM = nn.Parameter(torch.zeros_like(net.mask.data), requires_grad=bool(extra)); s.dA = nn.Parameter(torch.zeros_like(net.A.data), requires_grad=bool(extra))


def readout_u(net, sl_, f):
    """slot readout: f core features B,C,16,16 -> B,1,U,TT"""
    outs = []; u0 = 0
    for mi, nu in enumerate(UL):
        sl = slice(u0, u0 + nu); u0 += nu
        ff = net.warp(f, sl_.th[mi]).flatten(2)
        p = torch.einsum('bcp,up->buc', ff, net.mask[sl] + sl_.dM[sl])
        z = torch.einsum('buc,ukc->buk', p, net.W[sl] + sl_.dW[sl])
        outs.append(torch.einsum('buk,ukt->but', z, net.A[sl] + sl_.dA[sl]) * sl_.g[sl] + sl_.b[sl])
    return torch.cat(outs, 1)[:, None]


def load_unlabeled(mode):
    """-> F {(m,h): [2748,4,D] f32 z-scored}, truth [2748] or None, ids"""
    F_ = {}; truth = None; ids = None
    if mode == 'proxy':
        truth = np.random.default_rng(3).permutation(2748)
        for m in MICE:
            for h in HEADS: F_[m, h] = np.load(TMP + f'Z_{m}_{h}.npy')[3][truth]
    else:
        ids = {}
        for m, nu in MICE.items():
            X = np.load(TMP + f't2_{m}.npy')
            for h in HEADS: F_[m, h] = zs(feat(X, h)).astype(np.float32)
            d = np.load(ROOT + f'test/task2/{m}/session5.npz'); assert (d['group_ptr'] == np.arange(2749) * 4).all()
            ids[m] = np.array([int(s.split('pic')[1]) for s in d['sample_ids']])
    return F_, truth, ids


def herr(m, h, hscale=1.0):
    e = emb()[f'herr_{m}'].astype(np.float64)
    if h == 'w4': e = np.repeat(e.reshape(-1, 5).mean(1), 4)
    return e * hscale


def fit_deltas(mode, tags, dev):
    """label-free transform of the unlabeled session (per mouse) with the shared readout of the ensemble (klib.fit_delta)"""
    klib.WK = TMP + 'mdlwk/'; ens = Ens(tags, dev); F_, truth, _ = load_unlabeled(mode); out = {}
    for mi, m in enumerate(MICE):
        Fm = F_[m, 'b5']; x = torch.tensor(Fm.mean(1)).to(dev); Lw = whit(Fm, herr(m, 'b5'), dev)
        d = fit_delta(ens, mi, x, Lw, None, start=None, log=f' [{mode}] {m} label-free fit:'); out[m] = [float(v) for v in d]
    return out


def run(rc, dev, log=print):
    """rc: name mode(proxy|real) tags rounds ep temp unfreeze(slot|slot+th|shared|core) target(soft|conf|hard|curr) chain(full|loto) ..."""
    t00 = time.time(); mode = rc['mode']; tags = rc['tags']; R = rc.get('rounds', 10); EPR = rc.get('ep', 20); TEMP = rc.get('temp', 1.0)
    unf = rc.get('unfreeze', 'slot+th'); target = rc.get('target', 'soft'); lr = rc.get('lr', 1e-3); bs = rc.get('bs', 128); hs = rc.get('hscale', 1.0)
    tgt = 3 if mode == 'proxy' else 4; EH = rc.get('ehead', 'b5'); name = rc['name']
    torch.manual_seed(rc.get('seed', 0)); np.random.seed(rc.get('seed', 0))
    F_, truth, ids = load_unlabeled(mode); tr_t = torch.tensor(truth, device=dev) if truth is not None else None
    X = torch.tensor(np.load(TMP + 'img.npy'))[:, None].to(dev)
    delta = rc.get('delta') or json.load(open(TMP + f'delta_{mode}.json'))
    Cn = {k: noise_cov(v) for k, v in F_.items()}
    Whu = {}
    for k, C in Cn.items():
        ev, V = torch.linalg.eigh(torch.tensor(0.4 * C + 0.6 * np.diag(np.diag(C)))); Whu[k] = ((V / ev.sqrt()) @ V.T).float().to(dev)
    Ft = {k: torch.tensor(v).to(dev) for k, v in F_.items()}
    need_lab = unf in ('shared', 'core'); Y = {}; Wh = {}
    if need_lab:
        for h in HEADS:
            for m in MICE:
                Z = np.load(TMP + f'Z_{m}_{h}.npy'); Y[m, h] = torch.tensor(Z.mean(2).transpose(1, 0, 2).copy()).to(dev); CC = np.load(TMP + f'C_{m}_{h}.npy').mean(0).astype(np.float64); ws = []
                for s in range(S):
                    C = CC[s]; ev, V = torch.linalg.eigh(torch.tensor(0.4 * C + 0.6 * np.diag(np.diag(C)))); ws.append(((V / ev.sqrt()) @ V.T).numpy())
                Wh[m, h] = torch.tensor(np.stack(ws), dtype=torch.float32).to(dev); del Z
    klib.WK = TMP + 'mdlwk/'
    chains = [[0, 1, 2, 3]] if rc.get('chain', 'full') == 'full' else [[k for k in range(4) if k != j] for j in range(4)]
    XF = rc.get('xfit', 0); rfold = torch.tensor(np.random.default_rng(11).permutation(2748) % max(XF, 1), device=dev)     # row cross-fitting folds
    if XF: chains = [[0, 1, 2, 3]] * XF
    res = {'name': name, 'rc': rc, 'delta': delta, 'rounds': [], 'chains': []}
    LLsum = None; Tsave = {}; final = {}

    def templates(nets, slots, Fs):
        with torch.no_grad():
            acc = 0
            for net, sl_, f in zip(nets, slots, Fs): acc = acc + torch.cat([readout_u(net, sl_, f[i:i + 512]) for i in range(0, 2748, 512)])
            return {k: v[:, 0] for k, v in split(acc / len(nets)).items()}

    def metrics(LLm, prev=None):
        """LLm {mouse: LL [rows,chars]} -> dict"""
        o = {}
        for m, LL in LLm.items():
            am = LL.argmax(1); P1 = sinkhorn(LL, 1.0); sa = P1.argmax(1); d = {'uniq': int(len(torch.unique(am))), 'maxp': float(P1.max(1).values.mean())}
            if prev is not None: d['agree'] = float((sa == prev[m]).float().mean())
            if tr_t is not None:
                P15 = sinkhorn(LL, 1.5); r_ = torch.arange(len(LL), device=LL.device)
                d.update(top1=float((am == tr_t).float().mean()), sk=float((sa == tr_t).float().mean()), sk15=float((P15.argmax(1) == tr_t).float().mean()),
                         nll15=float(-torch.log(P15[r_, tr_t].clamp_min(1e-30)).mean()), ptrue=float(P1[r_, tr_t].mean()))
            d['_sa'] = sa; o[m] = d
        return o

    def fmt(o): return ' | '.join(f'{m} ' + ' '.join(f'{k} {v:.4f}' if isinstance(v, float) else f'{k} {v}' for k, v in d.items() if k != '_sa') for m, d in o.items())

    for ci, keep in enumerate(chains):
        nets = [load_net(t, dev)[0] for t in tags]; hold = [j for j in range(4) if j not in keep]
        th0 = [torch.stack([n.th[mi, n.act].mean(0).detach() + torch.tensor(delta[m], device=dev) for mi, m in enumerate(MICE)]) for n in nets]
        slots = [Slot(n, tgt, t0, rc.get('init', 'gap'), rc.get('extra', 0)).to(dev) for n, t0 in zip(nets, th0)]
        Fs = [corefeat(n, X) for n in nets]
        x = {k: v[:, keep].mean(1) for k, v in Ft.items()}
        rmask = (rfold != ci).float() if XF else torch.ones(2748, device=dev)      # rows whose trials may enter the M-step targets of this chain
        Lw = {m: whitm(Cn[m, EH], len(keep), herr(m, EH, hs), dev) for m in MICE}
        Lw1 = {m: whitm(Cn[m, EH], 1, herr(m, EH, hs), dev) for m in MICE}
        prev = None; chist = []; prevsc = None
        if LLsum is None: LLsum = [{m: 0 for m in MICE} for _ in range(R + 1)]
        for rd in range(R + 1):
            T = templates(nets, slots, Fs); LL = {m: loglik(T[m, EH], x[m, EH], Lw[m]) for m in MICE}
            mt = metrics(LL, prev); prev = {m: d.pop('_sa') for m, d in mt.items()}
            for mi, m in enumerate(MICE):
                mt[m]['th'] = [round(float(v), 3) for v in (sum(s_.th[mi] for s_ in slots) / len(slots)).detach().cpu()]
                if truth is not None:
                    Yt = Ft[m, EH].mean(1)[torch.argsort(tr_t)]; t_ = T[m, EH]; mt[m]['tmse'] = float(((t_ - t_.mean(0) - Yt + Yt.mean(0)) ** 2).mean())
            log(f'[{name}] chain {ci} keep {keep} round {rd} ({time.time() - t00:.0f}s): ' + fmt(mt)); chist.append(mt)
            if hold:
                for m in MICE: LLsum[rd][m] = LLsum[rd][m] + loglik(T[m, EH], Ft[m, EH][:, hold[0]], Lw1[m]).cpu()
            elif XF:
                for m in MICE: LLsum[rd][m] = LLsum[rd][m] + (LL[m] * (1 - rmask)[:, None]).cpu()
            else:
                for m in MICE: LLsum[rd][m] = LL[m].cpu()
            for key in (['w4_0'] if rd == 0 else []) + (['LLw4'] if rd == R else []):
                for m in MICE:       # second view (w4), scored like the b5 view of this chain type
                    if hold: l_ = loglik(T[m, 'w4'], Ft[m, 'w4'][:, hold[0]], whitm(Cn[m, 'w4'], 1, herr(m, 'w4', hs), dev))
                    else: l_ = loglik(T[m, 'w4'], x[m, 'w4'], whitm(Cn[m, 'w4'], 4, herr(m, 'w4', hs), dev)) * ((1 - rmask)[:, None] if XF else 1.0)
                    final.setdefault(key, {}); final[key][m] = final[key].get(m, 0) + l_.cpu()
            if rd == R: break
            # ---------------- E: targets
            M = {}; wgt = {}
            for m in MICE:
                P = sinkhorn(LL[m], TEMP) * rmask[:, None]
                if target == 'oracle': P = torch.zeros_like(P); P[torch.arange(2748, device=dev), tr_t] = rmask       # ceiling diagnostic (proxy only)
                if target in ('hard', 'curr'):
                    frac = rc.get('topk', 0.5) if target == 'hard' else min(1.0, rc.get('topk', 0.2) + (1 - rc.get('topk', 0.2)) * rd / max(1, R - 2))
                    cm, ai = P.max(0); thr = torch.quantile(cm, 1 - frac) if frac < 1 else -1.0; w = (cm >= thr).float()
                    for h in HEADS: M[m, h] = x[m, h][ai]
                else:
                    n = P.sum(0).clamp_min(1e-6); w = n.clone()
                    if target == 'conf': w = n * (P.max(0).values / n) ** rc.get('kappa', 1.0)
                    for h in HEADS: M[m, h] = (P.T @ x[m, h]) / n[:, None]
                wgt[m] = w / w.mean()
            # ---------------- M: fine-tune every model on the shared targets
            for k_, (net, sl_) in enumerate(zip(nets, slots)):
                if rc.get('restart', 0):
                    net = nets[k_] = load_net(tags[k_], dev)[0]; sl_ = slots[k_] = Slot(net, tgt, th0[k_], rc.get('init', 'gap'), rc.get('extra', 0)).to(dev)
                pg = [{'params': [sl_.dW, sl_.g, sl_.b] + ([sl_.dM, sl_.dA] if sl_.extra else []), 'lr': lr}]
                if unf != 'slot': pg.append({'params': [sl_.th], 'lr': lr * rc.get('tlr', 10.0), 'weight_decay': 0.0})
                if need_lab:
                    pg.append({'params': [net.mask, net.W, net.A, net.dW, net.g, net.b], 'lr': rc.get('lr_sh', 3e-4)}); pg.append({'params': [net.th], 'lr': rc.get('lr_sh', 3e-4) * 10, 'weight_decay': 0.0})
                if unf == 'core': pg.append({'params': list(net.core.parameters()), 'lr': rc.get('lr_core', 1e-4)})
                for p in net.parameters(): p.requires_grad_(False)
                for g_ in pg[1 if unf == 'slot' else 2:]:
                    for p in g_['params']: p.requires_grad_(True)
                opt = torch.optim.AdamW(pg, lr, weight_decay=1e-4); nst = EPR * ((2748 + bs - 1) // bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g_['lr'] for g_ in pg], total_steps=nst, pct_start=0.2)
                net.eval(); lu_tot = 0.0; nb_ = 0
                for ep in range(EPR):
                    pm = torch.randperm(2748, device=dev)
                    for i in range(0, 2748, bs):
                        idx = pm[i:i + bs]
                        if unf == 'core':
                            dy, dx = np.random.randint(-1, 2, 2); f = net.core(shift(X[idx], int(dy), int(dx)))
                        else: f = Fs[k_][idx]
                        o = split(readout_u(net, sl_, f)); loss = 0
                        for (m, h), p in o.items():
                            loss = loss + (((p[:, 0] - M[m, h][idx]) @ Whu[m, h]).pow(2).mean(1) * wgt[m][idx]).mean()
                        loss = loss / len(o); lu = loss.detach()
                        loss = rc.get('lam_u', 1.0) * loss + net.cfg['DW'] * sl_.dW.pow(2).sum((1, 2)).mean()
                        if sl_.extra: loss = loss + rc.get('dmx', 1.0) * (sl_.dM.pow(2).sum(1).mean() + sl_.dA.pow(2).sum((1, 2)).mean())
                        if need_lab:
                            ol = split(net.readout(f)); ll = 0
                            for (m, h), p in ol.items(): ll = ll + torch.einsum('bsd,sde->bse', p - Y[m, h][idx], Wh[m, h]).pow(2).mean(2)[:, net.act].mean()
                            loss = loss + ll / len(ol) + net.reg()
                        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); lu_tot += float(lu); nb_ += 1
                if unf == 'core': Fs[k_] = corefeat(net, X)
            log(f'[{name}]   M-step round {rd}: last-model mean unlabeled loss {lu_tot / max(nb_, 1):.4f} ({time.time() - t00:.0f}s)')
        res['chains'].append(chist)
        # keep final templates of this chain (ensemble mean)
        for k, v in T.items(): Tsave.setdefault(k, []).append(f16(v))
        del nets, slots, Fs
        if dev.type == 'cuda': torch.cuda.empty_cache()
    # ------------- final scoring (full: 4-trial LL of the single chain; loto: sum of held-out single-trial LLs)
    prev = None
    for rd in range(R + 1):
        mt = metrics({m: LLsum[rd][m].to(dev) for m in MICE}, prev); prev = {m: d.pop('_sa') for m, d in mt.items()}
        res['rounds'].append(mt); log(f'[{name}] SCORE round {rd}: ' + fmt(mt))
    for key, rd, lab in (('w4_0', 0, 'round0_b5w4'), ('LLw4', R, 'final_b5w4')):
        mt = metrics({m: (LLsum[rd][m] + final[key][m]).to(dev) / 2 for m in MICE}); [d.pop('_sa') for d in mt.values()]; res[lab] = mt; log(f'[{name}] SCORE {lab} mean(b5,w4): ' + fmt(mt))
    res['sec'] = time.time() - t00
    if rc.get('save', 0):
        sv = {'doc': 'LL_{m}: [rows, 2748 chars] b5 log-likelihood minus row max (f16); rows = t2 file order (real; ids_{m}) or shuffled session-4 chars (proxy; truth). LL0 = round 0. T_{m}_{h}: [chains, 2748 chars, D] slot templates', 'rc': json.dumps(rc)}
        if truth is not None: sv['truth'] = truth
        for m in MICE:
            for key, rd in (('LL', R), ('LL0', 0)):
                L_ = LLsum[rd][m]; sv[f'{key}_{m}'] = (L_ - L_.max(1, keepdim=True).values).numpy().astype(np.float16)
            L_ = final['LLw4'][m]; sv[f'LLw4_{m}'] = (L_ - L_.max(1, keepdim=True).values).numpy().astype(np.float16)
            if ids is not None: sv[f'ids_{m}'] = ids[m]
            for h in HEADS: sv[f'T_{m}_{h}'] = np.stack(Tsave[m, h])
        np.savez_compressed(WK + f'st_{name}.npz', **sv)
    return res


def worker(wid, runfile):
    runs = json.load(open(runfile)); ng = torch.cuda.device_count(); dev = torch.device(f'cuda:{wid % ng}' if ng else 'cpu')
    if not ng: torch.set_num_threads(int(os.environ.get('NT', '1')))
    for rc in runs:
        res = run(rc, dev, log=lambda s: print(s, flush=True))
        with open(WK + f'logs/res_{wid}.jsonl', 'a') as f: f.write(json.dumps(res) + '\n')


def main(cfgfile):
    cfg = json.load(open(cfgfile)); T0 = time.time(); os.makedirs(WK + 'logs', exist_ok=True); os.makedirs(TMP, exist_ok=True)
    ng = torch.cuda.device_count(); dev = torch.device('cuda:0' if ng else 'cpu')
    if not ng: torch.set_num_threads(int(os.environ.get('NT', '1')))
    print('torch', torch.__version__, 'gpus', ng, [torch.cuda.get_device_name(i) for i in range(ng)], 'cpus', os.cpu_count(), flush=True)
    if not cfg.get('skip_prep'):
        chk = prep(); json.dump(chk, open(WK + 'prepcheck.json', 'w'), indent=1)
    print(f'prep done {time.time() - T0:.0f}s', flush=True)
    runs = cfg['runs']; tags = sorted({t for r in runs for t in r['tags']}); os.makedirs(TMP + 'mdlwk/models', exist_ok=True)
    for t in tags:        # locate the trained base models (outputs of the earlier private kernels, attached as kernel data sources)
        dst = TMP + f'mdlwk/models/{t}.pt'
        if os.path.exists(dst): continue
        c = glob.glob(cfg.get('model_glob', '/kaggle/input/**/') + f'{t}.pt', recursive=True)
        if not c:
            print('MODEL NOT FOUND', t, 'input tree:', [p for p in glob.glob('/kaggle/input/*/*/*')][:40], flush=True); raise SystemExit('missing model')
        os.symlink(c[0], dst)
    print('models', len(tags), 'from', os.path.dirname(os.path.realpath(TMP + f'mdlwk/models/{tags[0]}.pt')), flush=True)
    for mode in sorted({r['mode'] for r in runs}):
        f = TMP + f'delta_{mode}.json'
        if cfg.get('delta', {}).get(mode): json.dump(cfg['delta'][mode], open(f, 'w'))
        elif not os.path.exists(f):
            ft = cfg.get('fit_tags', {}).get(mode) or sorted({t for r in runs if r['mode'] == mode for t in r['tags']}); json.dump(fit_deltas(mode, ft, dev), open(f, 'w'))
        print('delta', mode, json.load(open(f)), f'{time.time() - T0:.0f}s', flush=True)
    if dev.type == 'cuda': torch.cuda.empty_cache()
    npr = max(1, min(cfg.get('nproc', 1), len(runs))); procs = []
    for w in range(npr):
        jf = TMP + f'runs_{w}.json'; json.dump(runs[w::npr], open(jf, 'w'))
        procs.append(subprocess.Popen([sys.executable, HERE + 'st.py', 'worker', str(w), jf], stdout=open(WK + f'logs/worker_{w}.log', 'w'), stderr=subprocess.STDOUT))
    seen = [0] * npr
    while True:
        alive = any(p.poll() is None for p in procs)
        for w in range(npr):
            L = open(WK + f'logs/worker_{w}.log').read().split('\n'); new = L[seen[w]:-1]; seen[w] += len(new)
            for l in new:
                if 'SCORE' in l or 'Error' in l or 'Traceback' in l or cfg.get('verbose') or 'chain 0' in l: print(f'[w{w}] {l[:900]}', flush=True)
        if not alive: break
        time.sleep(5)
    rc = [p.returncode for p in procs]; print(f'runs done {time.time() - T0:.0f}s, return codes {rc}', flush=True)
    res = [json.loads(l) for f in sorted(glob.glob(WK + 'logs/res_*.jsonl')) for l in open(f)]; json.dump(res, open(WK + 'results.json', 'w'))
    if any(rc):
        for w in range(npr): print(f'--- worker {w} log tail\n' + open(WK + f'logs/worker_{w}.log').read()[-3000:], flush=True)
        raise SystemExit('worker failed')
    print(f'ALL DONE {time.time() - T0:.0f}s total wall', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'main': main(sys.argv[2])
    elif sys.argv[1] == 'worker': worker(int(sys.argv[2]), sys.argv[3])
