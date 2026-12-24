export MALLOC_ARENA_MAX=1 MALLOC_MMAP_THRESHOLD_=1000000 MALLOC_TRIM_THRESHOLD_=1000000 OMP_NUM_THREADS=1
cd /home/user/work/swarm/f; export JT=f_JH
while pgrep -f "bash chain9.sh|bash chain10.sh" >/dev/null; do sleep 5; done
if [ ! -f /dev/shm/f_JH_mice1_4.npy ]; then while [ ! -f ../b/order_held_mice1.npz ]; do sleep 10; done; sleep 5; python3 -c "
import numpy as np
z=np.load('../b/order_held_mice1.npz'); R=np.zeros((5,2748,2748),np.float32); R[z['r'],z['a'],z['b']]=z['p']; np.save('/dev/shm/f_JH_mice1_4.npy',np.log(R+1e-7).clip(-20,0).astype(np.float16))"; fi
for m in mice1 mice2; do for cp in 1 .3; do TAG=C$cp CP=$cp python3 real3c.py $m 4 4 0; bash bl8.sh $m C$cp; done; done
echo CHAIN11DONE
