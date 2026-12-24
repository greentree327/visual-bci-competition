cd /home/user/work/swarm/f; export OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1; m=$1; T=$2; B=/dev/shm/f_b_${m}_4_0$T.npy; P=/dev/shm/f_bp_${m}_4_0$T
for t1 in "" 1; do T1N=$t1 python3 blend.py $m 4 old=/dev/shm/f_ours_${m}_4_0.npy:0,1 bE=$B BP3=${P}_3.npy BP4=${P}_4.npy BP4+bE=${P}_4.npy+$B | sed "s/^/CLEAN $T T1=$t1 /"; done
