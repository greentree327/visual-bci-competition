# one polite downloader: Task-3 images first, then the network variants. Waits Retry-After, else 15 min.
U="https://www.kaggle.com/api/v1/kernels/output?userName=heyyousum&kernelSlug"
get(){ for i in $(seq 1 3); do c=$(curl -s -m 200 -D /tmp/h_$$ -o "$2" -w '%{http_code}' "$U=$1"); ra=$(grep -i '^retry-after:' /tmp/h_$$ | tr -dc 0-9); echo "$(date -u +%H:%M) $1 http $c retry-after ${ra:-none}"; [ "$c" = 200 ] && return 0; sleep 1800; done; return 1; }
cd /home/user/work/v9; [ -s out_v9t3.npz ] || { get siclink-enc-img-v9t3 o_v9t3.json && sed -n "/^python3 -I - \$1/,/^P\$/p" fetch9.sh > /home/user/work/p9.sh && bash /home/user/work/p9.sh v9t3; }
cd /home/user/work/exp_nc3; get siclink-enc-nc-a1 out_a1.json && sed -n '/^python3 -I - <<E/,/^E$/p' fetch3.sh > /home/user/work/p3.sh && bash /home/user/work/p3.sh a1
