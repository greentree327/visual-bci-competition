import json,subprocess
d=json.load(open('out.json')); l=d['log']; print([f['fileName'] for f in d['files']])
try: l=''.join(x['data'] for x in json.loads(l))
except Exception: pass
open('render.log','w').write(l); print(l[-1200:]); n=[f for f in d['files'] if f['fileName'].endswith('.npz') and 'part' not in f['fileName']]; assert len(n)==1
print(n[0]['fileName'],subprocess.run(['curl','-s','-L','-m','200','-o','out_t2.npz','-w','%{http_code}',n[0]['url']],capture_output=True,text=True).stdout)
