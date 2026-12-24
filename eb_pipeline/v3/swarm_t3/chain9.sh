export MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=1000000 MALLOC_TRIM_THRESHOLD_=1000000 OMP_NUM_THREADS=1
cd /home/user/work/swarm/f; export JT=f_JN TAG=N
px(){ bash mkorder.sh $1 $2; python3 real3.py $1 $2 $3 0; bash bl7.sh $1 $2; }
re(){ bash mkorder_real.sh $1 $2; python3 t3real.py $1 $2 4; rm -f /dev/shm/f_JR_$1_$2.npy; }
px mice2 4 3
px mice1 1 3
for s in 4 1 2 3; do re mice1 $s; re mice2 $s; done
px mice2 1 3
echo CHAIN9DONE
