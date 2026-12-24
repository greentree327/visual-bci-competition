# REAL: the 7 other recordings + session 5 of both mice with agent b's final identities. args: mouse session -> f_JR_*
export OMP_NUM_THREADS=1 D=/dev/shm; m=$1; s=$2; cd /home/user/work/swarm/b
F=$(for x in mice1_1 mice1_2 mice1_3 mice1_4 mice2_1 mice2_2 mice2_3 mice2_4; do [ $x != ${m}_$s ] && printf "$x=$D/b_full_$x.npy,"; done)
EV=0 FILES=${F}s5_mice1=$D/b_u5_mice1.npy,s5_mice2=$D/b_u5_mice2.npy ROUNDS=$D/f_Rr.f4 python3 cal.py "REAL without $m $s: 7 + session 5" mix -it 20
python3 - <<P
import numpy as np
R=np.fromfile('/dev/shm/f_Rr.f4',np.float32).reshape(5,2748,2748); np.save('/dev/shm/f_JR_${m}_$s.npy',np.log(R+1e-9).clip(-20,0).astype(np.float16))
P
rm -f $D/f_Rr.f4
