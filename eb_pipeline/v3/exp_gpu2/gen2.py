# Build a self-contained Kaggle script kernel (klib.py + st.py + emb.npz + config) and optionally push it.
# usage: python gen2.py NAME [push|local]   (config = configs/NAME.json: {runs: [...], nproc, kernel_sources: [...]})
import sys, os, json, base64, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)) + '/'; USER = 'heyyousum'; COMP = 'siclink-mouse-visual-reconstruction-bci-challenge'
BOOT = '''# SiClink transductive readout self-training (private). Self-contained: writes the embedded library + label arrays to /tmp and runs it.
import base64, os, sys, json, subprocess
D = '/tmp/sicsrc/'; os.makedirs(D, exist_ok=True)
open(D + 'klib.py', 'wb').write(base64.b64decode(KLIB)); open(D + 'st.py', 'wb').write(base64.b64decode(ST)); open(D + 'emb.npz', 'wb').write(base64.b64decode(EMB))
json.dump(CONFIG, open(D + 'config.json', 'w'))
r = subprocess.run([sys.executable, D + 'st.py', 'main', D + 'config.json'])
if r.returncode: raise SystemExit(r.returncode)
'''
name = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else ''
cfg = json.load(open(HERE + f'configs/{name}.json'))
b64 = lambda f: base64.b64encode(open(HERE + f, 'rb').read()).decode()
src = 'import json\n' + f'KLIB = "{b64("klib.py")}"\nST = "{b64("st.py")}"\nEMB = "{b64("emb.npz")}"\nCONFIG = json.loads({json.dumps(cfg)!r})\n' + BOOT
open(HERE + f'build/{name}.py', 'w').write(src)
push = {"slug": f"{USER}/{name}", "newTitle": name, "text": src, "language": "python", "kernelType": "script", "isPrivate": True, "enableGpu": True,
        "enableInternet": False, "datasetDataSources": [], "competitionDataSources": [COMP], "kernelDataSources": cfg.get('kernel_sources', []), "categoryIds": []}
assert name.startswith('siclink-enc-') and push['isPrivate'] and not push['enableInternet']
json.dump(push, open(HERE + f'build/push_{name}.json', 'w')); print('built', name, 'bytes', len(src), 'runs', len(cfg['runs']))
if mode == 'push':
    r = subprocess.run(['curl', '-s', '-X', 'POST', '-H', 'Content-Type: application/json', '--data', '@' + HERE + f'build/push_{name}.json', 'https://www.kaggle.com/api/v1/kernels/push'], capture_output=True, text=True)
    print(r.stdout[:1000], r.stderr[:500])
