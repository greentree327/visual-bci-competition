# Build / push the single self-contained Kaggle script kernel of exp_aug (klib.py + embedded label arrays + job config).
# usage: python gen.py NAME [local|push]   NAME in configs(); writes build/NAME.py + build/push_NAME.json (local: build/local_NAME/)
import sys, os, json, base64, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
USER = 'heyyousum'; COMP = 'siclink-mouse-visual-reconstruction-bci-challenge'
ARCH = {'a48': ('a', 48), 'b64': ('b', 64)}; EP = {'a48': 120, 'b64': 60}        # the validated exp_gpu ensemble recipe
SNAP = [0.7, 0.8, 0.9]
# arm -> (training flags, seeds, phase).  Priority order = order of this dict; the last ones are dropped first by the time guard.
ARMS = {
    'ref':     ({'ema': 0.1, 'swa': 0.25, 'snap': SNAP}, (0, 1), 0),   # (1) reference recipe; EMA / SWA / snapshots saved on the side (no effect on training)
    'augA':    ({'aug': ['inv', 1.5, 0.05]}, (0, 1), 0),                # (2) sub-pixel shift +-1.5 px, scale +-5 %, target unchanged
    'augE':    ({'aug': ['eq', 3.0, 0.08]}, (0, 1), 0),                 # (2) shift +-3 px, scale +-8 %, session transform compensated (equivariance)
    'tmix':    ({'tmix': 1.0}, (0, 1), 0),                              # (3) Dirichlet(1) convex mix of the 4 trials as target
    'mixup':   ({'mixup': 0.2}, (0, 1), 0),                             # (3) mixup of (image, response), Beta(0.2, 0.2)
    'sdrop':   ({'sdrop': 0.3}, (0, 1), 0),                             # (4) session-readout dropout: leave-session-out readout mix with prob 0.3
    'gjit':    ({'gjit': 0.1}, (0, 1), 0),                              # (4) per-unit gain / offset jitter of the targets, sigma 0.1
    'huber':   ({'loss': 'huber'}, (0, 1), 0),                          # (5) Huber on whitened residuals
    'pois':    ({'loss': 'pois'}, (0, 1), 0),                           # (5) 0.5 whitened MSE + 0.5 Poisson deviance on counts
    'drop':    ({'drop': 0.1}, (0, 1), 0),                              # (7) channel dropout of the core feature map
    'refB':    ({}, (2, 3), 0),                                         # reference recipe, other seeds: seed-noise yardstick
    'combo':   ({'aug': ['eq', 3.0, 0.08], 'sdrop': 0.3, 'ema': 0.1}, (0, 1), 0),   # (9) 2 + 4 + 6
    'distill': ({'distill': 0.5}, (0, 1), 1),                           # (8) targets = 0.5 data + 0.5 reference-ensemble prediction
}


def arm_jobs(arm, cores=('a48', 'b64'), ep=None, start_before=None, **kw):
    tr, seeds, phase = ARMS[arm]; out = []
    for at in cores:
        for sd in seeds:
            a, ch = ARCH[at]
            out.append(dict(arm=arm, kind='nos4', archtag=at, arch=a, ch=ch, fold=-1, seed=sd, ep=ep or EP[at], heads=['w4', 'b5'], k=4, skip=3, tr=tr, phase=phase, w=len(out),
                            tag=f'{arm}_{at}_s{sd}', **({'start_before': start_before[phase]} if start_before else {}), **kw))
    return out


def evals(jobs, snap):
    t = lambda arm: [j['tag'] for j in jobs if j['arm'] == arm]; E = []
    for arm in ARMS:
        if not t(arm): continue
        E.append([arm, t(arm)])
        if arm == 'ref':
            E += [['ref_ema', [x + '@ema' for x in t(arm)]], ['ref_swa', [x + '@swa' for x in t(arm)]],
                  ['ref_snap', [x + f'@snap{i}' for x in t(arm) for i in range(len(snap))] + t(arm)]]
        if arm == 'refB': E.append(['ref8', t('ref') + t('refB')])
        if arm == 'combo': E.append(['combo_ema', [x + '@ema' for x in t(arm)]])
    return E


def configs():
    global ARMS
    C = {}
    # 13 trained arms x 4 session-4-blind models (a48 s0,s1 x 120 ep + b64 s0,s1 x 60 ep) = 52 models, about 9.5 min per arm on 2 x T4
    jobs = [j for arm in ARMS for j in arm_jobs(arm, start_before=(7500, 7800))]
    C['siclink-enc-aug-1'] = dict(jobs=jobs, evals=evals(jobs, SNAP), nproc=4, lean_after=9300)
    full = ARMS; ARMS = {k: (dict(v[0], **({'snap': [0.5]} if 'snap' in v[0] else {})), v[1][:1], v[2]) for k, v in ARMS.items()}
    jobs = [j for arm in ARMS for j in arm_jobs(arm, cores=('a48',), ep=30, maxep=2)]
    for i, j in enumerate([j for j in jobs if j['phase'] == 0]): j['w'] = i
    C['smoke'] = dict(jobs=jobs, evals=evals(jobs, [0.5]), nproc=2, verbose=1, sink_it=3, fit_levels=1)
    jobs = [j for arm in ('ref', 'pois', 'refB', 'distill') for j in arm_jobs(arm, cores=('a48',), ep=30, maxep=1)]
    for i, j in enumerate(jobs): j['w'] = 0
    C['smoke2'] = dict(jobs=jobs, evals=[e for e in evals(jobs, [0.5]) if e[0] in ('ref', 'pois', 'ref8', 'distill')], nproc=2, verbose=1, sink_it=3, fit_levels=1, hv=['emb'])
    ARMS = full
    return C


BOOT = '''# SiClink encoder training-robustness sweep (private). Self-contained: writes the embedded library + label arrays to /tmp and runs it.
# Output: /kaggle/working/results.json only. No competition submission is made.
import base64, os, sys, json, subprocess
D = '/tmp/sicsrc/'; os.makedirs(D, exist_ok=True)
open(D + 'klib.py', 'wb').write(base64.b64decode(KLIB)); open(D + 'emb.npz', 'wb').write(base64.b64decode(EMB))
json.dump(CONFIG, open(D + 'config.json', 'w'))
r = subprocess.run([sys.executable, D + 'klib.py', 'main', D + 'config.json'])
if r.returncode: raise SystemExit(r.returncode)
'''

if __name__ == '__main__':
    name = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else ''; cfg = configs()[name]
    os.makedirs(HERE + 'build', exist_ok=True); eb = open(HERE + 'emb.npz', 'rb').read()
    if mode == 'local':
        d = HERE + f'build/local_{name}/'; os.makedirs(d, exist_ok=True)
        open(d + 'klib.py', 'w').write(open(HERE + 'klib.py').read()); open(d + 'emb.npz', 'wb').write(eb); json.dump(cfg, open(d + 'config.json', 'w'))
        print('local build', d, 'jobs', len(cfg['jobs']), 'evals', [e[0] for e in cfg['evals']]); sys.exit()
    src = 'import json\n' + f'KLIB = "{base64.b64encode(open(HERE + "klib.py", "rb").read()).decode()}"\nEMB = "{base64.b64encode(eb).decode()}"\nCONFIG = json.loads({json.dumps(cfg)!r})\n' + BOOT
    open(HERE + f'build/{name}.py', 'w').write(src)
    push = {"slug": f"{USER}/{name}", "newTitle": name, "text": src, "language": "python", "kernelType": "script", "isPrivate": True, "enableGpu": True,
            "enableInternet": False, "datasetDataSources": [], "competitionDataSources": [COMP], "kernelDataSources": [], "categoryIds": []}
    assert name.startswith('siclink-enc-aug') and push['isPrivate'] and not push['enableInternet']
    json.dump(push, open(HERE + f'build/push_{name}.json', 'w'))
    print('built', name, 'script bytes', len(src), 'jobs', len(cfg['jobs']), 'evals', [e[0] for e in cfg['evals']])
    if mode == 'push':
        r = subprocess.run(['curl', '-s', '-m', '120', '-X', 'POST', '-H', 'Content-Type: application/json', '--data', '@' + HERE + f'build/push_{name}.json', 'https://www.kaggle.com/api/v1/kernels/push'], capture_output=True, text=True)
        print(r.stdout[:1000], r.stderr[:500])
