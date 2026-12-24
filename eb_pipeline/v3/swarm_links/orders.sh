# order without recording X (and without session 4 of its mouse): 6 recordings + both session 5; output sparse npz
cd /home/user/work/swarm/b; export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 D=/dev/shm
while ! grep -q ALLDONE run_real.log; do sleep 5; done
for X in mice1_1 mice1_2 mice1_3 mice2_1 mice2_2 mice2_3; do m=${X:0:5}; o=/home/user/work/swarm/i/ord_$X.npz; [ -f $o ] && continue
while [ $(free -m | awk 'NR==2{print $7}') -lt 5000 ]; do sleep 10; done
F=$(for x in mice1_1 mice1_2 mice1_3 mice1_4 mice2_1 mice2_2 mice2_3 mice2_4; do [ $x = $X ] || [ $x = ${m}_4 ] || printf "$x=$D/b_full_$x.npy,"; done)
EV=0 FILES=${F}s5_mice1=$D/b_u5_mice1.npy,s5_mice2=$D/b_u5_mice2.npy ROUNDS=$D/i_R.f4 python3 cal.py "without $X" mix -it 16
python3 -c "
import numpy as np,sys; R=np.fromfile('$D/i_R.f4',np.float32); i=np.nonzero(R>.005)[0]; np.savez_compressed('$o',i=i.astype(np.int32),v=R[i].astype(np.float16)); print('$X',(R**2).sum(),(R>.9).sum(),len(i),flush=True)"; rm -f $D/i_R.f4; done; echo ORDDONE
