export MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=1000000 MALLOC_TRIM_THRESHOLD_=1000000 OMP_NUM_THREADS=1
cd /home/user/work/swarm/f
for q in "mice1 4" "mice2 4" "mice1 1" "mice2 1"; do set -- $q; bash mkorder.sh $q
export JT=f_JN TAG=N; for ct in 0 1; do [ $ct = 1 ] && [ $2 = 1 ] && continue
python3 real3.py $1 $2 3 $ct; python3 blend.py $1 $2 old=/dev/shm/f_ours_$1_$2_0.npy:0,1 newAB=/dev/shm/f_ours_$1_$2_${ct}N.npy:0,1 newjoint=/dev/shm/f_ours_$1_$2_${ct}N.npy:2 BP1=/dev/shm/f_bp_$1_$2_${ct}N_1.npy BP2=/dev/shm/f_bp_$1_$2_${ct}N_2.npy BP3=/dev/shm/f_bp_$1_$2_${ct}N_3.npy | sed "s/^/NEWORDER ctl$ct /"; done; done; echo CHAIN7DONE
