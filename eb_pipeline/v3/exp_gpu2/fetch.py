# Download a kernel's outputs + log.  usage: python fetch.py NAME   -> dl/NAME/...
import sys, os, json, subprocess, collections
name = sys.argv[1]; D = f'/home/user/work/exp_gpu2/dl/{name}/'; os.makedirs(D, exist_ok=True)
r = subprocess.run(['curl', '-s', f'https://www.kaggle.com/api/v1/kernels/output?userName=heyyousum&kernelSlug={name}'], capture_output=True, text=True)
d = json.loads(r.stdout); log = d.get('log', '')
try: log = ''.join(x.get('data', '') for x in json.loads(log))
except Exception: pass
open(D + 'kernel.log', 'w').write(log); hosts = collections.Counter(); bad = []
tok = d.get('nextPageToken')
files = d.get('files', [])
while tok:
    r = subprocess.run(['curl', '-s', f'https://www.kaggle.com/api/v1/kernels/output?userName=heyyousum&kernelSlug={name}&pageToken={tok}'], capture_output=True, text=True)
    d2 = json.loads(r.stdout); files += d2.get('files', []); tok = d2.get('nextPageToken')
for f in files:
    p = D + f['fileName']; os.makedirs(os.path.dirname(p), exist_ok=True); hosts[f['url'].split('/')[2]] += 1
    rr = subprocess.run(['curl', '-s', '-L', '-o', p, '-w', '%{http_code} %{size_download} %{url_effective}', f['url']], capture_output=True, text=True)
    code = rr.stdout.split(' ')[0]
    if code != '200': bad.append((f['fileName'], code, rr.stdout.split(' ')[-1].split('/')[2] if '/' in rr.stdout else '', rr.stderr[-200:]))
print(name, 'files', len(files), 'hosts', dict(hosts), 'failed', bad)
