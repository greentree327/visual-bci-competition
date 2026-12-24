export MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=1000000 MALLOC_TRIM_THRESHOLD_=1000000 OMP_NUM_THREADS=1
cd /home/user/work/swarm/f; export JT=f_JH
while pgrep -f "bash chain11.sh" >/dev/null; do sleep 5; done
TAG=C1 CP=1 python3 real3c.py mice2 4 4 1; python3 blend.py mice2 4 bE=/dev/shm/f_b_mice2_4_1C1.npy BP4=/dev/shm/f_bp_mice2_4_1C1_4.npy | sed "s/^/CLEAN PERMUTED /"
echo CHAIN12DONE
