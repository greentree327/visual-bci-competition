# Build a single self-contained Kaggle script kernel (klib.py + embedded label arrays + job config) and optionally push it.
# usage: python gen.py NAME [push]      NAME in CONFIGS below; writes build/NAME.py and build/push_NAME.json
#        python gen.py NAME local       writes build/local_NAME/{klib.py,emb.npz,config.json} for a local CPU run
import sys, os, io, json, base64, subprocess, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + '/'; W = '/home/user/work/'
USER = 'heyyousum'; COMP = 'siclink-mouse-visual-reconstruction-bci-challenge'
MICE = {'mice1': 134, 'mice2': 78}; HEADS = ['w4', 'b5']
ARCH = {'a48': ('a', 48), 'b64': ('b', 64)}


def sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def J(kind, at, fold, seed, ep, **kw):
    a, ch = ARCH[at]; return dict(kind=kind, archtag=at, arch=a, ch=ch, fold=fold, seed=seed, ep=ep, tag=f'{kind}_{at}_f{fold}_s{seed}' + (f'_e{ep}' if kind.startswith('val') else ''), **kw)


def configs():
    C = {}
    C['siclink-enc-smoke'] = dict(jobs=[J('smoke', 'a48', 0, 0, 2)], nproc=1, verbose=1, export_slices=1, fit=1, grid_check=1)
    C['siclink-enc-smoke30'] = dict(jobs=[J('smoke', 'a48', 0, 0, 30, maxep=1)], nproc=1, verbose=1, export=0)      # local only: ep-0 loss vs exp_enc2 log
    # epoch selection on held-out folds 0 and 1 (single seed), both cores
    C['siclink-enc-val'] = dict(jobs=[J('val', at, f, 0, ep) for at in ARCH for f in (0, 1) for ep in (30, 60, 120)], nproc=4, export=0)
    EP = json.load(open(HERE + 'configs/ep.json')) if os.path.exists(HERE + 'configs/ep.json') else {'a48': 120, 'b64': 60}      # chosen on the val kernels
    # (b) cross-fitted fold models: 5 folds x 4 seeds x 2 cores
    C['siclink-enc-cf'] = dict(jobs=[J('cf', at, f, sd, EP[at]) for at in ARCH for f in range(5) for sd in range(4)], nproc=4, fit=1, grid_check=1)
    # (a) all-char in-sample models: 10 seeds x 2 cores
    C['siclink-enc-all'] = dict(jobs=[J('all', at, -1, sd, EP[at]) for at in ARCH for sd in range(10)], nproc=4, fit=1, grid_check=1)
    # (c) honest-validation all-char models: session-4-blind and repeat-3-blind, 4 seeds x 2 cores each
    C['siclink-enc-blind'] = dict(jobs=[J('nos4', at, -1, sd, EP[at], skip=3) for at in ARCH for sd in range(4)] + [J('rep3', at, -1, sd, EP[at], repx=3) for at in ARCH for sd in range(4)], nproc=4)
    C['siclink-enc-val2'] = dict(jobs=[J('val', 'a48', f, 0, 180) for f in (0, 1)] + [J('val', 'b64', f, 0, ep) for f in (0, 1) for ep in (45, 90)], nproc=4, export=0)
    return C


def emb_bytes():
    t = np.load(W + 'exp_t1/t1_final.npz'); d = np.load(W + 'cache/dict340.npz'); cand = (d['img'] >= 128) if d['img'].max() > 1 else d['img'].astype(bool)
    folds = np.load(W + 'exp_enc/pred_mice1.npz')['folds']; PERM = np.random.default_rng(0).permutation(2748); F2 = np.zeros(2748, int); F2[PERM] = np.arange(2748) % 5
    assert (folds == F2).all() and (folds == np.load(W + 'exp_enc2/pred_mice2.npz')['folds']).all()
    sv = dict(folds=folds.astype(np.int8), block_assign=t['block_assign'].astype(np.int16), block_ids=t['block_ids'].astype(np.int32),
              cand_bits=np.packbits(cand.astype(np.uint8)))
    sv['ref_cand_sha'] = sha(cand.astype(np.uint8))
    img = (np.load('/home/user/data/official/train/pictures.npz')['images'] >= 128).astype(np.uint8); sv['ref_img_sha'] = sha(img)
    for m in MICE:
        for s in range(1, 5):
            sv[f'ref_X_train_{m}_{s}_sha'] = sha(np.load(W + f'cache/train_{m}_{s}.npz')['X'])
            x = np.load(W + f'cache/t1_{m}_{s}.npz')['X']; sv[f'ref_X_t1_{m}_{s}_sha'] = sha(x.reshape(-1, *x.shape[2:]))
        x = np.load(W + f'cache/t2_{m}_5.npz')['X']; sv[f'ref_X_t2_{m}_sha'] = sha(x.reshape(-1, *x.shape[2:]))
        for h in HEADS:
            Z = np.load(W + f'exp_enc/zc/Z_{m}_{h}.npy'); sv[f'zslice_{m}_{h}'] = Z[:, ::97, :, ::13]
            sv[f'ref_Z_{m}_{h}_sum'] = float(Z.astype(np.float64).sum()); sv[f'ref_Z_{m}_{h}_abs'] = float(np.abs(Z).astype(np.float64).sum())
            sv[f'ref_C_{m}_{h}_abs'] = float(np.abs(np.load(W + f'exp_enc/zc/C_{m}_{h}.npy')).astype(np.float64).sum())
        # model-error variance scale for the label-free session-5 fit of in-sample models (as exp_enc3/lib3.herr) and its start value
        Z = np.load(W + f'exp_enc/zc/Z_{m}_b5.npy'); cfp = np.load(W + f'exp_enc2/pred_{m}.npz')['b5_cnn2_cf']
        sv[f'herr_{m}'] = np.maximum(np.mean([((Z[s].mean(1) - cfp[s]) ** 2).mean(0) - Z[s].var(1, ddof=1).mean(0) / 4 for s in range(4)], 0), 0.01)
        sv[f'delta0_{m}'] = np.load(W + f'exp_enc2/s5_{m}.npz')['delta_fit']
    b = io.BytesIO(); np.savez_compressed(b, **sv); return b.getvalue()


BOOT = '''# SiClink encoder training (private). Self-contained: writes the embedded library + label arrays to /tmp and runs it.
import base64, os, sys, json, subprocess
D = '/tmp/sicsrc/'; os.makedirs(D, exist_ok=True)
open(D + 'klib.py', 'wb').write(base64.b64decode(KLIB)); open(D + 'emb.npz', 'wb').write(base64.b64decode(EMB))
json.dump(CONFIG, open(D + 'config.json', 'w'))
r = subprocess.run([sys.executable, D + 'klib.py', 'main', D + 'config.json'])
if r.returncode: raise SystemExit(r.returncode)
'''

if __name__ == '__main__':
    name = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else ''
    cfg = configs()[name] if name in configs() else json.load(open(HERE + f'configs/{name}.json'))
    os.makedirs(HERE + 'build', exist_ok=True); eb = emb_bytes()
    if mode == 'local':
        d = HERE + f'build/local_{name}/'; os.makedirs(d, exist_ok=True)
        open(d + 'klib.py', 'w').write(open(HERE + 'klib.py').read()); open(d + 'emb.npz', 'wb').write(eb); json.dump(cfg, open(d + 'config.json', 'w'))
        print('local build', d); sys.exit()
    src = f'KLIB = "{base64.b64encode(open(HERE + "klib.py", "rb").read()).decode()}"\nEMB = "{base64.b64encode(eb).decode()}"\nCONFIG = json_loads = None\n'
    src = 'import json\n' + src.replace('CONFIG = json_loads = None', 'CONFIG = json.loads(' + repr(json.dumps(cfg)) + ')') + BOOT
    open(HERE + f'build/{name}.py', 'w').write(src)
    push = {"slug": f"{USER}/{name}", "newTitle": name, "text": src, "language": "python", "kernelType": "script", "isPrivate": True, "enableGpu": True,
            "enableInternet": False, "datasetDataSources": [], "competitionDataSources": [COMP], "kernelDataSources": cfg.get('kernel_sources', []), "categoryIds": []}
    assert name.startswith('siclink-enc-') and push['isPrivate']
    json.dump(push, open(HERE + f'build/push_{name}.json', 'w'))
    print('built', name, 'script bytes', len(src), 'jobs', len(cfg['jobs']))
    if mode == 'push':
        r = subprocess.run(['curl', '-s', '-X', 'POST', '-H', 'Content-Type: application/json', '--data', '@' + HERE + f'build/push_{name}.json', 'https://www.kaggle.com/api/v1/kernels/push'], capture_output=True, text=True)
        print(r.stdout[:1000], r.stderr[:500])
