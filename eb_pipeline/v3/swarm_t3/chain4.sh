export MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=1000000 MALLOC_TRIM_THRESHOLD_=1000000 OMP_NUM_THREADS=1
cd /home/user/work/swarm/f
eval "$(grep '^s[23]()' chain3.sh)"
while pgrep -f chain3.sh >/dev/null; do sleep 5; done
for q in "mice1 3 0" "mice1 2 1" "mice2 3 0" "mice2 2 1"; do set -- $q; python3 real2.py $q 2>&1 | grep -v "late term"; L=""; for i in $(seq 1 $2); do L="$L ours$i=/dev/shm/f_r2_$1_$3_$i.npy:0,1 joint$i=/dev/shm/f_r2_$1_$3_$i.npy:2"; done; python3 blend2.py $1 4 $L | sed "s/^/REAL T2 ctl $3: /"; done
bash four.sh
s3 mice1 a 30 2.9 7; s3 mice1 a 0 2.9 5; s3 mice1 a 1.5 2.9 4; s3 mice1 a 30 3.6 5
echo CHAIN4DONE
