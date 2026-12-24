# usage: pipe.sh HELD(mice1|mice2|real) STAGE(old|new|new2)   order from all recordings with old / new / re-fitted links; held-out test for a mouse
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=1 PYTHONDONTWRITEBYTECODE=1 D=/dev/shm I=/home/user/work/swarm/i B=/home/user/work/swarm/b; h=$1; st=$2; cd $B
w8(){ while [ $(free -m | awk 'NR==2{print $7}') -lt 4500 ]; do sleep 5; done; }
try(){ for t in 1 2 3 4; do w8; "$@" && return 0; echo "retry: $*"; sleep 20; done; echo "FAILED $*"; exit 1; }
if [ $h = real ]; then pm=""; REC="mice1_1 mice1_2 mice1_3 mice1_4 mice2_1 mice2_2 mice2_3 mice2_4"; CK=mix; else pm=$h; o=$([ $h = mice1 ] && echo mice2 || echo mice1); REC="${h}_1 ${h}_2 ${h}_3 ${o}_1 ${o}_2 ${o}_3 ${o}_4"; CK=fair:$h; fi
old(){ case $1 in ${pm:-none}_*) f=$D/i_full${pm}_$1.npy; [ -f $f ] || f=$D/b_full${pm}_$1.npy; echo $f;; *) echo $D/b_full_$1.npy;; esac; }
mko(){ for s in $*; do f=$(old ${h}_$s); g=$D/i_full${h}_${h}_$s.npy; [ -f $f ] && { [ $f != $g ] || [ -f $g.ok ]; } && continue; try env Z56=0 python3 $I/lean_i.py full $h $h$s; python3 sync.py $g $h $s && touch $g.ok; done; }
raw5(){ f=$D/i_raw5${h}_$1.npy; [ -f $f.ok ] || { try python3 lean5.py $1 $D/b_eye.npz $f $pm; python3 sync.py $f $1 5 && touch $f.ok; }; }
bp(){ [ -f $1 ] && return; try env EV=0 FILES=$2 ROUNDS=$1.tmp BP=./bp5 python3 cal.py "$h $st" $CK -it $3 $4 $5; mv $1.tmp $1; }
[ $h = real ] || mko 1 2 3 4
[ $st = old ] || { prev=$([ $st = new ] && echo old || echo new); for m in mice1 mice2; do try python3 $I/upd.py $h $m $D/i_cav_${h}_$prev. $D/i_net${st}_$h $D/i_${st}_$h; rm -f $D/i_x_${m}_*.npz; done; rm -f $D/i_full${h}_${h}_[123].npy*; }
F=$(for x in $REC; do [ $st = old ] && printf "$x=$(old $x)," || printf "$x=$D/i_${st}_${h}_$x.npy,"; done); F=${F%,}
bp $D/i_Ra_${h}_$st.f4 $F 15; G=$F
for x in mice1 mice2; do u=$D/i_u5${st}_${h}_$x.npy; [ -f $u.done ] || { raw5 $x; r=$D/i_raw5${h}_$x.npy; if [ $st != old ]; then try python3 $I/app5.py $h $x $D/i_net${st}_${h}_${x}_5.pt $r $D/i_nraw5_$x.npy; r=$D/i_nraw5_$x.npy; fi; try python3 s5up.py $x $r $D/i_Ra_${h}_$st.f4 $u 3; touch $u.done; rm -f $D/i_nraw5_$x.npy* $D/i_raw5${h}_$x.npy*; }; G=$G,s5_$x=$u; done; rm -f $D/i_Ra_${h}_$st.f4
bp $D/i_R_${h}_$st.f4 $G 25 -cav $D/i_cav_${h}_$st.
python3 post.py $D/i_R_${h}_$st.f4 $I/order_${h}_$st.npz
[ $h = real ] || { l=$D/i_${st}_${h}_${h}_4.npy; [ $st = old ] && l=$(old ${h}_4); c=$([ $h = mice1 ] && echo old || echo none); w8; try env TCK=$c SAVE=$I/t2_${h}_$st.npz python3 $I/t2i.py $h $l $D/i_R_${h}_$st.f4 4; }
[ $h = real ] || rm -f $D/i_R_${h}_$st.f4; rm -f $D/i_u5${st}_${h}_* $D/i_${st}_${h}_mice?_[1234].npy; echo "STAGE DONE $h $st $(date)"
