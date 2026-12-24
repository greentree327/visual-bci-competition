export OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1
cd /home/user/work/swarm/f
python3 - <<'P'
import numpy as np
for m,i in(('mice1',3),('mice2',3)):
    S=np.exp(np.load(f'/dev/shm/f_bp_{m}_4_0_{i}.npy').astype(np.float32)); print(m,'S quantiles',np.quantile(S[::20],[.01,.1,.5,.9,.99]),'diag',np.quantile(np.diag(S),[.01,.1,.5,.9,.99]))
    for e in(.03,.1,.3): np.save(f'/dev/shm/f_eps_{m}_{e}.npy',np.log(S+e).astype(np.float16))
P
for m in mice1 mice2; do python3 blend.py $m 4 oursAB=/dev/shm/f_ours_${m}_4_0.npy:0,1 BP=/dev/shm/f_bp_${m}_4_0_3.npy e.03=/dev/shm/f_eps_${m}_0.03.npy e.1=/dev/shm/f_eps_${m}_0.1.npy e.3=/dev/shm/f_eps_${m}_0.3.npy BP+ours=/dev/shm/f_bp_${m}_4_0_3.npy+/dev/shm/f_ours_${m}_4_0.npy:0,1 | tail -5; done; rm -f /dev/shm/f_eps_*
