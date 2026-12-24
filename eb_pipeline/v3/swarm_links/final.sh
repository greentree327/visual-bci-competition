export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 D=/dev/shm I=/home/user/work/swarm/i B=/home/user/work/swarm/b; cd $I
while :; do c=0; for m in mice1 mice2; do for s in 1 2 3 4; do [ -f $D/f_t3real_${m}_$s.npz ] && c=$((c+1)); done; done; [ $c = 8 ] && break; sleep 10; done; echo "start $(date)"
w(){ while [ $(free -m | awk 'NR==2{print $7}') -lt 5000 ]; do sleep 10; done; }
[ -f ord_mice2_4.npz ] || python3 -c "
import numpy as np; z=np.load('$B/order_held_mice2.npz'); p=z['p'].astype(np.float32); k=p>.005; i=(z['r'][k].astype(np.int64)*2748+z['a'][k])*2748+z['b'][k]; np.savez_compressed('ord_mice2_4.npz',i=i.astype(np.int32),v=p[k].astype(np.float16))"
C=20,20,40,1,2,8
for m in mice1 mice2; do w; python3 full.py $m 4 1,2,3 $C $D/i_full${m}_${m}_4.npy $D/i_new_$m.npy
python3 -c "
import numpy as np; z=np.load('$B/order_held_$m.npz'); R=np.zeros((5,2748,2748),np.float32); R[z['r'].astype(int),z['a'].astype(int),z['b'].astype(int)]=z['p']; R.tofile('$D/i_R.f4'); print('order $m sum p2',(R**2).sum())"
for l in i_full${m}_${m}_4 i_new_$m; do w; echo "== $m links $l"; (cd $B; TCK=old python3 $B/t2id.py $m $D/$l.npy $D/i_R.f4 4); done; rm -f $D/i_R.f4; done
w; python3 bl.py mice2 0 1,2,3 $C; echo FINALDONE
