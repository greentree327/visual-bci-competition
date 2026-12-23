# usage: python build.py data [push] | main [push]
# Kaggle limits kernel source to 1 MB, so the 3.9 MB job file travels as NP private CPU "data" kernels (each writes one chunk to its
# output); the GPU kernel siclink-enc-img-gpu mounts them as kernelDataSources, reassembles and checks the sha256.
import sys, os, json, base64, subprocess, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)) + '/'; USER = 'heyyousum'; NAME = 'siclink-enc-img-v12t3'; COMP = 'siclink-mouse-visual-reconstruction-bci-challenge'
JOBS = open('/home/user/work/v12/jobs9_t3.npz', 'rb').read(); NP = -(-len(JOBS) // 760000); SHA = hashlib.sha256(JOBS).hexdigest(); CH = -(-len(JOBS) // NP)
DNAME = lambda i: f'siclink-enc-img-v12t3d{i}'
os.makedirs(HERE + 'build', exist_ok=True)
def emit(name, src, gpu, comp, ksrc, push):
    open(HERE + f'build/{name}.py', 'w').write(src)
    p = {"slug": f"{USER}/{name}", "newTitle": name, "text": src, "language": "python", "kernelType": "script", "isPrivate": True, "enableGpu": gpu,
         "enableInternet": False, "datasetDataSources": [], "competitionDataSources": comp, "kernelDataSources": ksrc, "categoryIds": []}
    assert p['isPrivate'] and not p['enableInternet'] and len(src) < 990000
    json.dump(p, open(HERE + f'build/push_{name}.json', 'w')); print('built', name, 'bytes', len(src), flush=True)
    if push:
        r = subprocess.run(['curl', '-s', '-X', 'POST', '-H', 'Content-Type: application/json', '--data', '@' + HERE + f'build/push_{name}.json', 'https://www.kaggle.com/api/v1/kernels/push'], capture_output=True, text=True)
        print(r.stdout[:1000], r.stderr[:500], flush=True)
push = len(sys.argv) > 2 and sys.argv[2] == 'push'
if sys.argv[1] == 'data':
    for i in range(NP):
        if len(sys.argv) > 3 and str(i) not in sys.argv[3:]: continue
        d = base64.b85encode(JOBS[i * CH:(i + 1) * CH]).decode()
        emit(DNAME(i), f'# job-list chunk {i} of {NP} for siclink-enc-img-gpu (private)\nimport base64\nD = {d!r}\nopen("/kaggle/working/jobs_part_{i}.bin", "wb").write(base64.b85decode(D)); print("wrote chunk {i}")\n', False, [], [], push)
else:
    BOOT = f'''# SiClink Task-3 image rendering on GPU (private). Batched optimiser embedded; job list comes from the siclink-enc-img-data* kernels.
import base64, os, sys, subprocess, hashlib
D = '/tmp/sicsrc/'; os.makedirs(D, exist_ok=True); open(D + 'imggpu.py', 'wb').write(base64.b64decode(LIB))
parts = {{}}
for root, _, files in os.walk('/kaggle/input'):
    for f in files:
        if f.startswith('jobs_part_') and f.endswith('.bin'): parts[int(f[10:-4])] = os.path.join(root, f)
print('job chunks:', parts, flush=True); assert sorted(parts) == list(range({NP})), 'missing job chunks'
J = b''.join(open(parts[i], 'rb').read() for i in range({NP})); assert hashlib.sha256(J).hexdigest() == '{SHA}', 'job file hash mismatch'
open(D + 'jobs_t3.npz', 'wb').write(J); del J
r = subprocess.run([sys.executable, D + 'imggpu.py', 'main', D + 'jobs_t3.npz', '/kaggle/working'])
if r.returncode: raise SystemExit(r.returncode)
'''
    emit(NAME, f'LIB = "{base64.b64encode(open(HERE + "img9.py", "rb").read()).decode()}"\n' + BOOT, True, [COMP], [f'{USER}/{DNAME(i)}' for i in range(NP)], push)
