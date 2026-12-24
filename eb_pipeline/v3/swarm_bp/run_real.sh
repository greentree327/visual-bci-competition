# Real Task 2: order from all 8 recordings (+ the OTHER mouse's session 5), then identities of session 5. Output: t2real_{mouse}.npz (P groups x characters, float16)
export OMP_NUM_THREADS=1 D=/dev/shm
w8(){ while [ $(free -m | awk 'NR==2{print $7}') -lt 2500 ]; do sleep 5; done; }
mk(){ f=$D/b_full_${1:0:5}_${1:5}.npy; for t in 1 2 3 4 5 6; do [ -f $f.ok ] && return; w8; Z56=0 python3 lean.py full "" $1 && python3 sync.py $f ${1:0:5} ${1:5} && touch $f.ok; done; }
rm -f $D/b_fullmice1_* $D/b_u5mice* $D/b_R?_mice*.f4
for x in mice11 mice12 mice13 mice14 mice21 mice22 mice23 mice24; do mk $x; done
python3 -c "import numpy as np; np.savez('/dev/shm/b_eye.npz',P=np.eye(2748,dtype=np.float32))"
for x in mice1 mice2; do f=$D/b_raw5_$x.npy; for t in 1 2 3; do [ -f $f.ok ] || { w8; python3 lean5.py $x $D/b_eye.npz $f && python3 sync.py $f $x 5 && touch $f.ok; }; done; done
F=$(for x in mice1_1 mice1_2 mice1_3 mice1_4 mice2_1 mice2_2 mice2_3 mice2_4; do printf "$x=$D/b_full_$x.npy,"; done); F=${F%,}
EV=0 FILES=$F ROUNDS=$D/b_Ra.f4 python3 cal.py "real, 8 recordings" mix -it 20
s5(){ w8; python3 s5up.py $1 $D/b_raw5_$1.npy $D/$2 $D/b_u5_$1.npy $3; }   # mouse, order, passes
s5 mice1 b_Ra.f4 4
EV=0 FILES=$F,s5_mice1=$D/b_u5_mice1.npy ROUNDS=$D/b_Rb.f4 python3 cal.py "real, 8 + session 5 mice1" mix -it 25
s5 mice2 b_Rb.f4 6; python3 -c "import numpy as np; np.savez_compressed('t2real_mice2.npz',P=np.load('/dev/shm/b_u5_mice2.npy.P.npz')['P'].astype(np.float16))"
EV=0 FILES=$F,s5_mice2=$D/b_u5_mice2.npy ROUNDS=$D/b_Rb.f4 python3 cal.py "real, 8 + session 5 mice2" mix -it 25
s5 mice1 b_Rb.f4 6; python3 -c "import numpy as np; np.savez_compressed('t2real_mice1.npz',P=np.load('/dev/shm/b_u5_mice1.npy.P.npz')['P'].astype(np.float16))"
echo ALLDONE
