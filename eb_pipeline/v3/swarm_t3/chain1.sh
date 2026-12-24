export MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=1000000 MALLOC_TRIM_THRESHOLD_=1000000 OMP_NUM_THREADS=1
cd /home/user/work/swarm/f
for q in "mice1 4 4 0" "mice2 4 4 0" "mice1 4 3 1" "mice2 4 3 1"; do set -- $q
python3 real3.py $q; L=""; for i in $(seq 1 $3); do L="$L BP$i=/dev/shm/f_bp_$1_$2_$4_$i.npy"; done
python3 blend.py $1 $2 oursAB=/dev/shm/f_ours_$1_$2_$4.npy:0,1 joint=/dev/shm/f_ours_$1_$2_$4.npy:2 $L; done; echo CHAINDONE
