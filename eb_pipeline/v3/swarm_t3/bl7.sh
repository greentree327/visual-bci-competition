cd /home/user/work/swarm/f; export OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1; m=$1; s=$2; c=${3:-0}; O=/dev/shm/f_ours_${m}_${s}_0.npy:0,1; B=/dev/shm/f_b_${m}_${s}_${c}N.npy; P=/dev/shm/f_bp_${m}_${s}_${c}N
python3 blend.py $m $s bE=$B BP2=${P}_2.npy BP3=${P}_3.npy BP3+bE=${P}_3.npy+$B BP3+old=${P}_3.npy+$O | sed "s/^/ctl$c /"
[ $s = 4 ] && T1N=1 python3 blend.py $m $s bE=$B BP3=${P}_3.npy BP3+bE=${P}_3.npy+$B | sed "s/^/ctl$c T1noise /"
