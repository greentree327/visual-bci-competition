# wait for the v10 image jobs, then one download attempt per 30 minutes
cd /home/user/work/v11; B="https://www.kaggle.com/api/v1/kernels"; for n in $(seq 1 14); do for t in v11t2 v10t3; do [ -s out_$t.npz ] && continue
 s=$(curl -s -m 30 "$B/status?userName=heyyousum&kernelSlug=siclink-enc-img-$t" | grep -o '"status":"[A-Za-z]*"'); echo "$(date -u +%H:%M) $t $s"; case "$s" in *complete*) ;; *) continue;; esac
 c=$(curl -s -m 200 -o o_$t.json -w '%{http_code}' "$B/output?userName=heyyousum&kernelSlug=siclink-enc-img-$t"); echo "$(date -u +%H:%M) $t output http $c"
 [ "$c" = 200 ] && python3 -I -c "
import json,subprocess,sys
d=json.load(open('o_$t.json'))
for f in d['files']:
    if f['fileName'].endswith('out_v9.npz'): print(subprocess.run(['curl','-s','-L','-m','300','-o','out_$t.npz','-w','%{http_code}',f['url']],capture_output=True,text=True).stdout)"; done; [ -s out_v11t2.npz ] && [ -s out_v10t3.npz ] && break; sleep 1800; done
