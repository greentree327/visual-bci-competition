export MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=1000000 MALLOC_TRIM_THRESHOLD_=1000000 OMP_NUM_THREADS=1
cd /home/user/work/swarm/f
s3(){ python3 sim3.py $1 $2 $3 $4 0 $5 4; T=$1_$2_$3_$4_4; python3 blend.py $1 4 oursAB=/dev/shm/f_so_$T.npy:0,1 joint=/dev/shm/f_so_$T.npy:2 BP=/dev/shm/f_sb_$T.npy | sed "s/^/T3 add $3 mu $4: /"; rm -f /dev/shm/f_so_$T.npy /dev/shm/f_sb_$T.npy; }
s2(){ python3 sim2.py $1 $2 $3 $4 0 $5; T=$1_$2_$3_$4; L=""; for i in $(seq 1 $5); do L="$L ours$i=/dev/shm/f_s2_${T}_$i.npy:0,1 joint$i=/dev/shm/f_s2_${T}_$i.npy:2"; done; python3 blend2.py $1 4 $L | sed "s/^/T2 add $3 mu $4: /"; rm -f /dev/shm/f_s2_${T}_*.npy; }
bash epsblend.sh
for q in "mice1 1 3 0" "mice2 1 3 0"; do set -- $q; python3 real3.py $q; python3 blend.py $1 $2 oursAB=/dev/shm/f_ours_$1_$2_$4.npy:0,1 joint=/dev/shm/f_ours_$1_$2_$4.npy:2 BP2=/dev/shm/f_bp_$1_$2_$4_2.npy BP3=/dev/shm/f_bp_$1_$2_$4_3.npy; done
s2 mice1 a 0 2.9 2; s2 mice2 c 0 1.6 2
for ad in 3 6 10 30; do s3 mice1 a $ad 2.9 2; done
for ad in 3 6 10 30; do s2 mice1 a $ad 2.9 2; s2 mice2 c $ad 1.6 2; done
for ad in 0 6 30; do s3 mice2 c $ad 1.6 2; done
echo CHAIN3DONE
