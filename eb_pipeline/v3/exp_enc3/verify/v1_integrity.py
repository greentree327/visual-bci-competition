# verifier: deliverable integrity (shapes, finiteness, files <-> models <-> each other). Read-only on deliverables.
import sys, os; os.environ['NT'] = '1'; sys.path.insert(0, '/home/user/work/exp_enc3')
from lib3 import *
torch.set_num_threads(1)
from slot import pooled, init_slot, pred, tosets
D3 = OUT3
def md(a, b): return float(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32)).max())
nets = {}
def get(name):
    if name not in nets: n = load(D3 + f'models/{name}.pt'); nets[name] = (n, corefeat(n))
    return nets[name]
# 0. model blindness evidence from the weights
for name in sorted(os.path.basename(f)[:-3] for f in glob.glob(D3 + 'models/*.pt')):
    d = torch.load(D3 + f'models/{name}.pt', weights_only=False); st = d['state']
    print(f'MODEL {name}: cfg SKIP {d["cfg"].get("SKIP")} REPX {d["cfg"].get("REPX")} ep {d.get("ep")} seed {d.get("seed")} fold {d.get("fold")} | '
          f's4 params: |dW[3]| {st["dW"][3].abs().max():.2e} |b[3]| {st["b"][3].abs().max():.2e} |g[3]-1| {(st["g"][3]-1).abs().max():.2e} |b1[3]| {st["b1"][3].abs().max():.2e} |th[:,3]| {st["th"][:,3].abs().max():.2e} |th1[:,3]| {st["th1"][:,3].abs().max():.2e}'
          f' ; for comparison s3: |dW[2]| {st["dW"][2].abs().max():.2e} |b[2]| {st["b"][2].abs().max():.2e}', flush=True)
# 1. raw <-> model
for name in ['all_a48_s0', 'all_a48_s100', 'all_b64_s1', 'rep3_a48_s0', 'rep3_b64_s0', 'nos4_a48_s0']:
    n, F_ = get(name); r = np.load(D3 + f'raw/{name}.npz')
    with torch.no_grad(): own = split(n.readout(F_))
    print(f'RAW {name}: max|raw - regenerated| ' + ' '.join(f'{m}/{h} {md(r[f"{m}_{h}_in"], v.numpy().transpose(1, 0, 2)):.1e}' for (m, h), v in own.items()), flush=True)
    if not name.startswith('all'): del nets[name]
for mi, m in enumerate(MICE):
    nu = UL[mi]; a = np.load(D3 + f'in_{m}.npz'); names = [str(x) for x in a['models']]; print(m, 'in_ models', names)
    for fs in HEADS:
        x = a[f'{fs}_in']; ref = np.mean([np.load(D3 + f'raw/{k}.npz')[f'{m}_{fs}_in'] for k in names], 0)
        print(f' in_{m} {fs}_in shape {x.shape} finite {np.isfinite(x).all()} max|in - mean raw| {md(x, ref):.1e} absmean {np.abs(x).mean():.3f}')
    rb = np.load(D3 + f'rep3blind_{m}.npz'); rn = [str(x) for x in rb['models']]
    for fs in HEADS:
        x = rb[f'{fs}_in']; ref = np.mean([np.load(D3 + f'raw/{k}.npz')[f'{m}_{fs}_in'] for k in rn], 0)
        print(f' rep3blind_{m} {fs}_in {x.shape} finite {np.isfinite(x).all()} models {rn} heldout {int(rb["heldout_repeat"])} max|file - mean raw| {md(x, ref):.1e}')
    for pf in ['s5in', 's4blind']:
        o = np.load(D3 + f'{pf}_{m}.npz'); names = [str(x) for x in o['models']]; models = [get(k) if k.startswith('all') else (load(D3 + f'models/{k}.pt'),) for k in names]
        models = [(t[0], t[1] if len(t) > 1 else corefeat(t[0])) for t in models]; act = models[0][0].act; dl = torch.tensor(o['delta_fit'])
        print(f' {pf}_{m}: models {names} active {o["active_sessions"].tolist()} delta_fit {o["delta_fit"].tolist()} th_sessions-mean {np.round(o["th_sessions"] - o["th_mean_active"], 2).tolist()}')
        thm = np.mean([n.th.detach().numpy()[mi] for n, _ in models], 0); print(f'   th_sessions vs models {md(thm, o["th_sessions"]):.1e}')
        y = sum(readout_common(n, F_, mi, n.th[mi, n.act].mean(0).detach() + dl) for n, F_ in models) / len(models)
        for fs, v in heads(y, mi).items():
            f = o[f'{fs}_fit']; g = o[f'{fs}_shift']; D = nu * NB[fs]
            msg = f'   {fs}: fit {f.shape} finite {np.isfinite(f).all()} max|fit - regenerated| {md(f, v.numpy()):.1e}; shift {g.shape} {g.dtype} finite {np.isfinite(g).all()}'
            for (dy, dx) in [(0, 0), (2, -1), (-3, 3)]:
                yy = sum(readout_common(n, F_, mi, n.th[mi, n.act].mean(0).detach() + torch.tensor([dx, dy, 0.0])) for n, F_ in models) / len(models)
                msg += f' | grid[{dy},{dx}] vs regen {md(g[dy + 3, dx + 3], heads(yy, mi)[fs].numpy()):.1e}'
            own = o[f'{fs}_own']; msg += f' | own finite {np.isfinite(own).all()}'
            if pf == 's5in': msg += f' own==in_ {md(own, a[f"{fs}_in"]):.1e}'
            print(msg, flush=True); del g
        if pf == 's5in':
            sl = np.load(D3 + f's5slot_{m}.npz')
            for k in sl.files:
                if sl[k].dtype.kind == 'f': print(f'   {k} {sl[k].shape} finite {np.isfinite(sl[k]).all()} s5in==s5slot file {md(sl[k], o[k]):.1e}')
                else: print(f'   {k}: {sl[k]} | s5in: {o[k]}')
            # slot init regenerates from the models (label-free, no session-5 data involved at all)
            Ps = [pooled(n, F_, mi, n.th[mi, n.act].mean(0).detach() + dl) for n, F_ in models]; ini = [init_slot(n, mi, 4) for n, _ in models]
            T0 = tosets(sum(pred(P, B, b) for P, (B, b) in zip(Ps, ini)) / len(Ps))
            for fs in HEADS: print(f'   s5slot_{fs}_init vs regenerated {md(T0[fs].numpy(), o[f"s5slot_{fs}_init"]):.1e}; |slot - init| rms {np.sqrt(((o[f"s5slot_{fs}"] - o[f"s5slot_{fs}_init"]) ** 2).mean()):.3f}', flush=True)
            del Ps
        o.close()
print('done')
