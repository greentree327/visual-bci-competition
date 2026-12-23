cd /home/user/work/v9; K=siclink-enc-img-$1; U="https://www.kaggle.com/api/v1/kernels"; Q="userName=heyyousum&kernelSlug=$K"
for i in $(seq 1 300); do s=$(curl -s -m 30 "$U/status?$Q" | grep -o '"status":"[A-Za-z]*"'); case "$s" in *complete*|*error*|*cancel*) break;; esac; sleep 60; done; echo "$(date -u +%H:%M) $s"
for i in $(seq 1 60); do c=$(curl -s -m 100 -o o_$1.json -w '%{http_code}' "$U/output?$Q"); [ "$c" = 200 ] && break; sleep 120; done; echo http $c
python3 -I - $1 <<'P'
import json,subprocess,sys
t=sys.argv[1]; d=json.load(open(f'o_{t}.json')); l=d['log']
try: l=''.join(x['data'] for x in json.loads(l))
except Exception: pass
print('\n'.join(x[:250] for x in l.split('\n') if any(k in x for k in('checkpoint','finished','SELFCHECK summary','Error')))[-1500:])
for f in d['files']:
    if f['fileName'].endswith('out_v9.npz'): print(subprocess.run(['curl','-s','-L','-m','300','-o',f'out_{t}.npz','-w','%{http_code}',f['url']],capture_output=True,text=True).stdout)
P
