# usage: python gen.py NAME [push]   config = configs/NAME.json {jobs:[...], nproc, export}
import sys, os, json, base64, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)) + '/'; USER = 'heyyousum'; COMP = 'siclink-mouse-visual-reconstruction-bci-challenge'
BOOT = '''# SiClink spike->glyph decoder training (private). Self-contained.
import base64, os, sys, json, subprocess
D = '/tmp/sicsrc/'; os.makedirs(D, exist_ok=True)
open(D + 'dec.py', 'wb').write(base64.b64decode(DEC)); json.dump(CONFIG, open(D + 'config.json', 'w'))
r = subprocess.run([sys.executable, D + 'dec.py', 'main', D + 'config.json'])
if r.returncode: raise SystemExit(r.returncode)
'''
name = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else ''
cfg = json.load(open(HERE + f'configs/{name}.json'))
src = 'import json\n' + f'DEC = "{base64.b64encode(open(HERE + "dec.py", "rb").read()).decode()}"\nCONFIG = json.loads({json.dumps(cfg)!r})\n' + BOOT
open(HERE + f'build/{name}.py', 'w').write(src)
push = {"slug": f"{USER}/{name}", "newTitle": name, "text": src, "language": "python", "kernelType": "script", "isPrivate": True, "enableGpu": True,
        "enableInternet": False, "datasetDataSources": [], "competitionDataSources": [COMP], "kernelDataSources": [], "categoryIds": []}
assert name.startswith('siclink-enc-dec-') and push['isPrivate'] and not push['enableInternet']
json.dump(push, open(HERE + f'build/push_{name}.json', 'w')); print('built', name, 'bytes', len(src), 'jobs', len(cfg['jobs']))
if mode == 'push':
    r = subprocess.run(['curl', '-s', '-X', 'POST', '-H', 'Content-Type: application/json', '--data', '@' + HERE + f'build/push_{name}.json', 'https://www.kaggle.com/api/v1/kernels/push'], capture_output=True, text=True)
    print(r.stdout[:1000], r.stderr[:500])
