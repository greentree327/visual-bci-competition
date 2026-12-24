export MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=1000000 MALLOC_TRIM_THRESHOLD_=1000000 OMP_NUM_THREADS=1
cd /home/user/work/swarm/f
while pgrep -f chain1.sh >/dev/null; do sleep 5; done
python3 simj.py c 2.9 1.6 mice2
s3(){ python3 sim3.py $1 $2 $3 $4 0 $5 4 | grep -v peak\ GB\ .*$'\n'; T=$1_$2_$3_$4_4; python3 blend.py $1 4 oursAB=/dev/shm/f_so_$T.npy:0,1 joint=/dev/shm/f_so_$T.npy:2 BP=/dev/shm/f_sb_$T.npy | sed "s/^/T3 add $3 mu $4: /"; rm -f /dev/shm/f_so_$T.npy /dev/shm/f_sb_$T.npy; }
s2(){ python3 sim2.py $1 $2 $3 $4 0 $5; T=$1_$2_$3_$4; L=""; for i in $(seq 1 $5); do L="$L ours$i=/dev/shm/f_s2_${T}_$i.npy:0,1 joint$i=/dev/shm/f_s2_${T}_$i.npy:2"; done; python3 blend2.py $1 4 $L | sed "s/^/T2 add $3 mu $4: /"; rm -f /dev/shm/f_s2_${T}_*.npy; }
for ad in 0 3 6 10 30; do s3 mice1 a $ad 2.9 2; done
for ad in 0 3 6 10 30; do s2 mice1 a $ad 2.9 2; s2 mice2 c $ad 1.6 2; done
for ad in 0 3 6 10 30; do s3 mice2 c $ad 1.6 2; done
echo CHAIN2DONE
