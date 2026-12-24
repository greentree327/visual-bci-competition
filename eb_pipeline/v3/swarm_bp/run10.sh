export OMP_NUM_THREADS=1 D=/dev/shm; m=$1   # held-out mouse
o=$([ $m = mice1 ] && echo mice2 || echo mice1)
w8(){ while [ $(free -m | awk 'NR==2{print $7}') -lt 2500 ]; do sleep 5; done; }
mk(){ f=$D/b_full$1_${2:0:5}_${2:5}.npy; for t in 1 2 3 4 5 6; do [ -f $f.ok ] && return; w8; Z56=0 python3 lean.py full "$1" $2 && python3 sync.py $f ${2:0:5} ${2:5} && touch $f.ok; done; }
for s in 1 2 3 4; do mk $m $m$s; done; for s in 1 2 3 4; do mk "" $o$s; done
for x in $S5; do f=$D/b_raw5${m}_$x.npy; for t in 1 2 3; do [ -f $f.ok ] || { w8; python3 -c "import numpy as np; np.savez('/dev/shm/b_eye.npz',P=np.eye(2748,dtype=np.float32))"; python3 lean5.py $x $D/b_eye.npz $f $m && python3 sync.py $f $x 5 && touch $f.ok; }; done; done
F=$(for s in 1 2 3; do printf "${m}_$s=$D/b_full${m}_${m}_$s.npy,"; done; for s in 1 2 3 4; do printf "${o}_$s=$D/b_full_${o}_$s.npy,"; done); F=${F%,}
EV=0 FILES=$F ROUNDS=$D/b_Ra_$m.f4 python3 cal.py "$m held, 7 recordings" mix -it 15
G=$F; for x in $S5; do w8; python3 s5up.py $x $D/b_raw5${m}_$x.npy $D/b_Ra_$m.f4 $D/b_u5${m}_$x.npy && rm -f $D/b_raw5${m}_$x.npy; G=$G,s5_$x=$D/b_u5${m}_$x.npy; done; rm -f $D/b_Ra_$m.f4
EV=${EVAL:-0} FILES=$G ROUNDS=$D/b_Rb_$m.f4 python3 cal.py "$m held, + session 5" mix -it 25
w8; python3 t2id.py $m $D/b_full${m}_${m}_4.npy $D/b_Rb_$m.f4 5
echo ALLDONE
