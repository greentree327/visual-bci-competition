export OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1
cd /home/user/work/swarm/f
for q in "mice1 4" "mice1 1" "mice2 4" "mice2 1"; do set -- $q; B=/dev/shm/f_bp_$1_$2_0; O=/dev/shm/f_ours_$1_$2_0.npy; python3 blend.py $1 $2 oursAB=$O:0,1 BP2+ours=${B}_2.npy+$O:0,1 BP3+ours=${B}_3.npy+$O:0,1 | tail -2; done
