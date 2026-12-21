# Assemble ENC3 deliverables. usage: python mk3.py all|nos4|rep3   (see lib3.py)
from lib3 import *
mode = sys.argv[1]
if mode == 'rep3':
    for m in MICE:
        fl = sorted(glob.glob(OUT3 + 'raw/rep3_*_s*.npz')); Z, _, _ = load_train(m, 'b5'); raws = {os.path.basename(f)[:-4]: np.load(f) for f in fl}
        def hfev(P):
            o = []
            for s in range(S):
                nv1 = Z[s].var(1, ddof=1).mean(0); sv = (Z[s].mean(1).var(0) - nv1 / 4).sum(); o.append(1 - (((P[s] - Z[s][:, 3]) ** 2).mean(0) - nv1).sum() / sv)
            return f'{np.mean(o):.4f} [' + ' '.join('%.3f' % v for v in o) + ']'
        for k, r in raws.items(): print(f'{m} held-out-repeat-3 FEV (b5) {k}: {hfev(r[f"{m}_b5_in"])}')
        print(f'{m} held-out-repeat-3 FEV (b5) mean of all {len(raws)}: {hfev(np.mean([r[f"{m}_b5_in"] for r in raws.values()], 0))}')
        print(f'{m} reference: mean of the 3 kept repeats as predictor: {hfev(Z[:, :, :3].mean(2))};  exp_enc2 cross-fitted cnn2: {hfev(np.load(f"/home/user/work/exp_enc2/pred_{m}.npz")["b5_cnn2_cf"])}')
        use = [k for k in raws if k.split('_')[1] in USE[m]]
        np.savez(OUT3 + f'rep3blind_{m}.npz', models=np.array(use), nmodels=len(use), heldout_repeat=3,
                 **{f'{fs}_in': np.mean([raws[k][f'{m}_{fs}_in'] for k in use], 0).astype(np.float32) for fs in HEADS})
    sys.exit()
kind = 'all' if mode == 'all' else 'nos4'; cache = {}
for mi, m in enumerate(MICE):
    if os.environ.get('ONLY', m) != m: continue
    fl = model_files(kind, m); names = [os.path.basename(f)[:-3] for f in fl]; print(m, kind, 'models', names, flush=True)
    for f in fl:
        if f not in cache: n = load(f); cache[f] = (n, corefeat(n))
    models = [cache[f] for f in fl]; act = models[0][0].act
    own = np.mean([np.load(OUT3 + f'raw/{k}.npz')[f'{m}_{fs}_in'] for k in names for fs in ['w4']], 0)   # sanity only
    extra = dict(models=np.array(names), nmodels=len(names), active_sessions=np.array(act))
    ins = {fs: np.mean([np.load(OUT3 + f'raw/{k}.npz')[f'{m}_{fs}_in'] for k in names], 0).astype(np.float32) for fs in HEADS}
    for fs in HEADS: extra[f'{fs}_own'] = ins[fs]
    thm = np.mean([n.th.detach().numpy()[mi] for n, _ in models], 0); extra['th_sessions'] = thm; extra['th_mean_active'] = thm[act].mean(0)
    print(f' {m} learned session transforms rel. to mean of active:', np.round(thm - thm[act].mean(0), 2).tolist())
    if mode == 'all':
        np.savez(OUT3 + f'tmp/in_{m}.npz', models=np.array(names), nmodels=len(names), **{f'{fs}_in': ins[fs] for fs in HEADS}); os.replace(OUT3 + f'tmp/in_{m}.npz', OUT3 + f'in_{m}.npz')
        d = np.load(O + f't2_{m}_5.npz'); F = zs(feat(d['X'], 'b5')); x = torch.tensor(F.mean(1)); Lw = whit(noise_cov(F), 4, herr(m, act))
        st = np.load(f'/home/user/work/exp_enc2/s5_{m}.npz')['delta_fit']
        if os.environ.get('FIXD'): dl = torch.tensor([float(v) for v in os.environ['FIXD'].split(',')]); print(' fixed delta (from an earlier fit, see README)', dl.tolist())
        else:
            if os.environ.get('START'): st = np.array([float(v) for v in os.environ['START'].split(',')], np.float32)
            dl = fit_delta(models, mi, x, Lw, st, log=f' {m} SESSION 5 label-free fit (start {st.tolist()}):')
            if not os.environ.get('NOHALF'):
                for hf in range(2): fit_delta(models, mi, x[hf::2], Lw, dl, log=f'   half {hf}:')
        y = sum(readout_common(n, F_, mi, n.th[mi, n.act].mean(0).detach() + dl) for n, F_ in models) / len(models)
        for fs, v in heads(y, mi).items(): extra[f'{fs}_fit'] = v.numpy().astype(np.float32)
        extra['delta_fit'] = dl.numpy(); extra['delta_doc'] = 'dx right px, dy down px, log-scale; relative to the mean session transform'
        old = OUT3 + f's5in_{m}.npz'
        if os.path.exists(old):      # keep slot keys of a previous run only if the model set is unchanged
            o = np.load(old)
            if list(o['models']) == names: extra.update({k: o[k] for k in o.files if k.startswith('s5slot')})
        grid_files(models, mi, m, 's5in', extra)
    else:
        grid_files(models, mi, m, 's4blind', extra)
print('done')
