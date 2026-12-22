# Builds siclink_colab_encoders.ipynb: self-contained Colab notebook that trains wider encoder cores with exp_gpu/klib.py.
import json, base64, sys
sys.path.insert(0, '/home/user/work/exp_gpu'); import gen
KLIB = base64.b64encode(open('/home/user/work/exp_gpu/klib.py', 'rb').read()).decode(); EMB = base64.b64encode(gen.emb_bytes()).decode()
ARCH = {'a48': ('a', 48), 'a96': ('a', 96), 'a128': ('a', 128), 'b128': ('b', 128)}
def J(kind, at, fold, seed, ep, **kw):
    a, ch = ARCH[at]; return dict(kind=kind, archtag=at, arch=a, ch=ch, fold=fold, seed=seed, ep=ep, tag=f'{kind}_{at}_f{fold}_s{seed}' + (f'_e{ep}' if kind.startswith('val') else ''), **kw)
VAL = [J('val', 'a48', 0, 0, 120), J('val', 'a96', 0, 0, 90), J('val', 'a96', 0, 0, 120), J('val', 'a128', 0, 0, 120), J('val', 'b128', 0, 0, 45), J('val', 'b128', 0, 0, 60)]
NOS4 = [J('nos4', at, -1, sd, ep, skip=3) for at, ep in (('a96', 120), ('b128', 60)) for sd in range(4)]
ALL = [J('all', at, -1, sd, ep) for at, ep in (('a96', 120), ('b128', 60)) for sd in range(6)]
SMOKE = [J('val', 'a96', 0, 0, 1), J('nos4', 'b128', -1, 0, 1, skip=3), J('all', 'a96', -1, 0, 1)]
STAGES = dict(quick=VAL, full=VAL + NOS4 + ALL, smoke=SMOKE)

c1 = '''# 1. Settings. Runtime > Change runtime type > GPU first (A100 best, L4 good, T4 works but slow).
import os, torch
STAGE = os.environ.get('SIC_STAGE', 'full')   # 'quick' = 6 models (does a wider network help?), 'full' = 26 models
ng = torch.cuda.device_count(); name = torch.cuda.get_device_name(0) if ng else 'NO GPU'
print('GPU:', name, '| stage:', STAGE)
assert ng or STAGE == 'smoke', 'No GPU: set Runtime > Change runtime type > GPU, then run again'
NPROC = int(os.environ.get('SIC_NPROC', 2 if 'T4' in name else 4))
'''
c2 = '''# 2. Competition data. Upload your own kaggle.json when asked (Kaggle > Settings > API > Create New Token).
#    The file stays in this Colab session only.
import glob, subprocess, sys
DATA = os.environ.get('SIC_DATA', '')
if not DATA:
    if not os.path.exists(os.path.expanduser('~/.kaggle/kaggle.json')):
        from google.colab import files
        up = files.upload(); os.makedirs(os.path.expanduser('~/.kaggle'), exist_ok=True)
        open(os.path.expanduser('~/.kaggle/kaggle.json'), 'wb').write(up['kaggle.json']); os.chmod(os.path.expanduser('~/.kaggle/kaggle.json'), 0o600)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'kaggle'], check=True)
    os.makedirs('/content/data', exist_ok=True)
    subprocess.run(['kaggle', 'competitions', 'download', '-c', 'siclink-mouse-visual-reconstruction-bci-challenge', '-p', '/content/data'], check=True)
    for z in glob.glob('/content/data/*.zip'): subprocess.run(['unzip', '-q', '-o', z, '-d', '/content/data'], check=True); os.remove(z)
    hits = glob.glob('/content/data/**/train/pictures.npz', recursive=True); assert hits, 'pictures.npz not found after download'
    DATA = hits[0][:-len('train/pictures.npz')]
print('data folder:', DATA, sorted(os.listdir(DATA))[:8])
'''
c3 = 'KLIB = "' + KLIB + '"\nEMB = "' + EMB + '"\nSTAGES = ' + repr(STAGES) + '\n'
c4 = '''# 4. Train. Progress lines start with RES (one per finished model) and TABLE (summary).
import base64, json
OUT = os.environ.get('SIC_OUT', '/content/out/'); SRC = OUT + 'src/'; os.makedirs(SRC, exist_ok=True)
open(SRC + 'klib.py', 'wb').write(base64.b64decode(KLIB)); open(SRC + 'emb.npz', 'wb').write(base64.b64decode(EMB))
json.dump(dict(jobs=STAGES[STAGE], nproc=NPROC, export=0), open(SRC + 'config.json', 'w'))
env = dict(os.environ, SIC_DATA=DATA, SIC_WORK=OUT, SIC_TMP=os.environ.get('SIC_TMP', '/content/tmp/'))
p = subprocess.Popen([sys.executable, '-u', SRC + 'klib.py', 'main', SRC + 'config.json'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
log = open(OUT + 'run.log', 'w')
for line in p.stdout: print(line, end=''); log.write(line); log.flush()
assert p.wait() == 0, 'training failed, send run.log back'
'''
c5 = '''# 5. Pack the results (trained models + logs, no competition data) and download the zip. Send that zip back.
import shutil
for d in ('src',): shutil.rmtree(OUT + d, ignore_errors=True)
ZIP = shutil.make_archive(os.environ.get('SIC_ZIP', '/content/siclink_colab_out_' + STAGE), 'zip', OUT)
print(ZIP, round(os.path.getsize(ZIP) / 1e6, 1), 'MB')
try:
    from google.colab import files; files.download(ZIP)
except ImportError: pass
'''
c6 = '''# 6. Optional: also store the zip as a PRIVATE dataset on your Kaggle account (lets the results be fetched without re-uploading).
os.makedirs('/content/ds', exist_ok=True); shutil.copy(ZIP, '/content/ds/')
user = json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username']
json.dump(dict(title='siclink-enc-colab-out', id=user + '/siclink-enc-colab-out', licenses=[dict(name='CC0-1.0')]), open('/content/ds/dataset-metadata.json', 'w'))
r = subprocess.run(['kaggle', 'datasets', 'create', '-p', '/content/ds'], capture_output=True, text=True)   # private by default
if r.returncode or 'already exists' in r.stdout: r = subprocess.run(['kaggle', 'datasets', 'version', '-p', '/content/ds', '-m', STAGE], capture_output=True, text=True)
print(r.stdout[-500:], r.stderr[-500:])
'''
md = '''# SiClink: wider response-prediction networks (Colab)
Run all cells top to bottom (Runtime > Run all). Cell 2 asks for your `kaggle.json` to download the competition data.
At the end a zip with the trained models downloads; send it back. Nothing is submitted to the competition.'''
def code(s): return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.splitlines(True))
nb = dict(cells=[dict(cell_type='markdown', metadata={}, source=md.splitlines(True)), code(c1), code(c2), code('# 3. Embedded training code and label arrays (do not edit).\n' + c3), code(c4), code(c5), code(c6)],
          metadata=dict(accelerator='GPU', colab=dict(gpuType='A100'), kernelspec=dict(name='python3', display_name='Python 3')), nbformat=4, nbformat_minor=0)
json.dump(nb, open('siclink_colab_encoders.ipynb', 'w'))
open('smoke.py', 'w').write('\n'.join([c1, c2, c3, c4, c5]))
print('ok', len(json.dumps(nb)) // 1024, 'kB')
