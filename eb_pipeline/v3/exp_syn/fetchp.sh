cd /home/user/work/exp_syn; U="https://www.kaggle.com/api/v1/kernels"; Q="userName=heyyousum&kernelSlug=siclink-enc-pair-1"
for i in $(seq 1 100); do s=$(curl -s -m 30 "$U/status?$Q" | grep -o '"status":"[A-Za-z]*"'); case "$s" in *complete*|*error*|*cancel*) break;; esac; sleep 60; done; echo "$(date -u +%H:%M) $s"
for i in $(seq 1 40); do c=$(curl -s -m 100 -o outp.json -w '%{http_code}' "$U/output?$Q"); [ "$c" = 200 ] && break; sleep 120; done; echo http $c
python3 -I - <<'E'
import json,subprocess,os
d=json.load(open('outp.json')); l=d['log']
try: l=''.join(x['data'] for x in json.loads(l))
except Exception: pass
open('kernelp.log','w').write(l); print('\n'.join(x[:300] for x in l.split('\n') if any(k in x for k in('SUMMARY','FEV','gpus','Error','error var','rc ','DONE','step 512','/ 516'))))
os.makedirs('dlp',exist_ok=True)
for f in d['files']:
    if f['fileName'].endswith('.npy'): print(f['fileName'],subprocess.run(['curl','-s','-L','-m','200','-o','dlp/'+os.path.basename(f['fileName']),'-w','%{http_code}',f['url']],capture_output=True,text=True).stdout)
E
