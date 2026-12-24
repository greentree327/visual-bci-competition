export MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=1000000 MALLOC_TRIM_THRESHOLD_=1000000 OMP_NUM_THREADS=1
cd /home/user/work/swarm/f
while pgrep -f "bash chain9.sh" >/dev/null; do sleep 5; done
for t in 1 2 3; do for s in 4 1 2 3; do for m in mice1 mice2; do [ -f /dev/shm/f_t3real_${m}_$s.npz ] || { bash mkorder_real.sh $m $s; python3 t3real.py $m $s 4; rm -f /dev/shm/f_JR_${m}_$s.npy; }; done; done; done
echo CHAIN10DONE
