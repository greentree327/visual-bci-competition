# Build the single self-contained Kaggle script kernel of exp_b10 (klib.py + embedded label arrays + job config). Never pushes.
# usage: python gen.py NAME [local]   NAME in configs() below; writes build/NAME.py (local: build/local_NAME/{klib.py,emb.npz,config.json})
import sys, os, io, json, base64, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + '/'; W = '/home/user/work/'
ARCH = {'a48': ('a', 48), 'b64': ('b', 64)}; EP = {'a48': 120, 'b64': 60}        # the validated exp_gpu ensemble recipe
ARMS = {'ref': (['w4', 'b5'], 4), 'b10': (['w4', 'b10'], 4), 'b5b10': (['w4', 'b5', 'b10'], 4), 'b10k8': (['w4', 'b10'], 8)}


def J(arm, kind, at, fold, seed, ep, **kw):
    a, ch = ARCH[at]; heads, k = ARMS[arm]
    return dict(arm=arm, kind=kind, archtag=at, arch=a, ch=ch, fold=fold, seed=seed, ep=ep, heads=heads, k=k, tag=f'{arm}_{kind}_{at}_f{fold}_s{seed}', **kw)


def arm_jobs(arm, seeds=(0, 1), ep=None, cores=('a48', 'b64'), rep3=True, **kw):
    e = lambda at: ep or EP[at]
    return ([J(arm, 'nos4', at, -1, sd, e(at), skip=3, **kw) for at in cores for sd in seeds] + [J(arm, 'rep3', at, -1, sd, e(at), repx=3, **kw) for at in cores for sd in seeds if rep3]
            + [J(arm, 'val', at, 0, 0, e(at), **kw) for at in cores])


def configs():
    C = {}
    # ref, b10, b5b10: 4 session-4-blind + 4 repeat-3-blind + 2 fold-0 validation models each; b10k8 (K=8 control): 4 session-4-blind + 2 validation.
    # 36 models; seeds/cores = the 4-model set of exp_gpu2 (a48 s0,s1 x 120 ep + b64 s0,s1 x 60 ep)
    C['siclink-enc-b10-val'] = dict(jobs=[j for arm in ARMS for j in arm_jobs(arm, rep3=arm != 'b10k8')], nproc=4, vgrid=1, lean_after=5700)
    sm = dict(seeds=(0,), ep=30, cores=('a48',), maxep=2)
    C['smoke'] = dict(jobs=arm_jobs('ref', **sm) + arm_jobs('b10', **sm)[:1] + arm_jobs('b10k8', rep3=False, **sm) + arm_jobs('b5b10', **sm)[:2],
                      nproc=2, verbose=1, vgrid='smoke', sink_it=3, fit_levels=1, lean_after=600)
    return C


def emb_bytes():
    """exp_gpu/emb.npz (folds, T1 block labels, candidate bitmaps, b5/w4 reference checksums, herr) + b10 reference checksums from exp_enc/zc"""
    e = np.load(W + 'exp_gpu/emb.npz'); sv = {k: e[k] for k in e.files if not k.startswith('ref_X_t2') and not k.startswith('delta0')}
    for m in ('mice1', 'mice2'):
        Z = np.load(W + f'exp_enc/zc/Z_{m}_b10.npy', mmap_mode='r'); sv[f'zslice_{m}_b10'] = np.array(Z[:, ::97, :, ::13])
        sv[f'ref_Z_{m}_b10_sum'] = float(np.asarray(Z, np.float64).sum()); sv[f'ref_Z_{m}_b10_abs'] = float(np.abs(np.asarray(Z, np.float64)).sum())
        sv[f'ref_C_{m}_b10_abs'] = float(np.abs(np.load(W + f'exp_enc/zc/C_{m}_b10.npy')).astype(np.float64).sum())
    b = io.BytesIO(); np.savez_compressed(b, **sv); return b.getvalue()


BOOT = '''# SiClink encoder feature test b5 vs b10 (private). Self-contained: writes the embedded library + label arrays to /tmp and runs it.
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
    os.makedirs(HERE + 'build', exist_ok=True)
    if not os.path.exists(HERE + 'emb.npz'): open(HERE + 'emb.npz', 'wb').write(emb_bytes())
    eb = open(HERE + 'emb.npz', 'rb').read()
    if mode == 'local':
        d = HERE + f'build/local_{name}/'; os.makedirs(d, exist_ok=True)
        open(d + 'klib.py', 'w').write(open(HERE + 'klib.py').read()); open(d + 'emb.npz', 'wb').write(eb); json.dump(cfg, open(d + 'config.json', 'w'))
        print('local build', d, 'jobs', len(cfg['jobs'])); sys.exit()
    src = 'import json\n' + f'KLIB = "{base64.b64encode(open(HERE + "klib.py", "rb").read()).decode()}"\nEMB = "{base64.b64encode(eb).decode()}"\nCONFIG = json.loads({json.dumps(cfg)!r})\n' + BOOT
    open(HERE + f'build/{name}.py', 'w').write(src)
    print('built', HERE + f'build/{name}.py', 'script bytes', len(src), 'jobs', len(cfg['jobs']))
