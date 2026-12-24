# PROXY: held-out order from the 7 other recordings, then + session 5 of both mice (identities inferred from that order). args: mouse session
export OMP_NUM_THREADS=1 D=/dev/shm; m=$1; s=$2; cd /home/user/work/swarm/b
F=$(for x in mice1_1 mice1_2 mice1_3 mice1_4 mice2_1 mice2_2 mice2_3 mice2_4; do [ $x != ${m}_$s ] && printf "$x=$D/b_full_$x.npy,"; done); F=${F%,}
python3 -c "import numpy as np; np.savez('/dev/shm/f_eye.npz',P=np.eye(2748,dtype=np.float32))"
for x in mice1 mice2; do f=$D/f_raw5_$x.npy; [ -f $f.ok ] || { python3 lean5.py $x $D/f_eye.npz $f && python3 sync.py $f $x 5 && touch $f.ok; } | tail -1; done
EV=0 FILES=$F ROUNDS=$D/f_Ra.f4 python3 cal.py "without $m $s: 7 recordings" mix -it 15
G=$F; for x in mice1 mice2; do for t in 1 2 3 4; do [ -f $D/f_u5_$x.npy.go.npy ] || { while [ $(free -m | awk 'NR==2{print $7}') -lt 3000 ]; do sleep 5; done; python3 s5up.py $x $D/f_raw5_$x.npy $D/f_Ra.f4 $D/f_u5_$x.npy 3 | tail -2; }; done; G=$G,s5_$x=$D/f_u5_$x.npy; done; rm -f $D/f_Ra.f4
EV=0 FILES=$G ROUNDS=$D/f_Rb.f4 python3 cal.py "without $m $s: 7 + session 5" mix -it 20
rm -f $D/f_u5_*; python3 - <<P
import numpy as np
R=np.fromfile('/dev/shm/f_Rb.f4',np.float32).reshape(5,2748,2748); np.save('/dev/shm/f_JN_${m}_$s.npy',np.log(R+1e-9).clip(-20,0).astype(np.float16))
P
rm -f $D/f_Rb.f4
