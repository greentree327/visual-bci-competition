# mice2 session 5 without any clock (best fair setting held out); order = 8 recordings + session 5 of mice1 (never mice2's own session 5)
export OMP_NUM_THREADS=1 D=/dev/shm PYTHONPATH=/home/user/work/swarm/b; cd /home/user/work/swarm/b
w8(){ while [ $(free -m | awk 'NR==2{print $7}') -lt $1 ]; do sleep 5; done; }
F=$(for x in mice1_1 mice1_2 mice1_3 mice1_4 mice2_1 mice2_2 mice2_3 mice2_4; do printf "$x=$D/b_full_$x.npy,"; done)
for t in 1 2 3 4; do [ -f $D/m_R81.f4 ] && break; w8 3000; EV=0 FILES=${F}s5_mice1=$D/b_u5_mice1.npy ROUNDS=$D/m_R81.tmp python3 cal.py "real, 8 + s5 mice1" mix -it 25 && mv $D/m_R81.tmp $D/m_R81.f4; done
for t in 1 2 3 4; do [ -f $D/m_raw5.npy.ok ] && break; w8 3500; python3 lean5.py mice2 $D/b_eye.npz $D/m_raw5.npy && python3 sync.py $D/m_raw5.npy mice2 5 && touch $D/m_raw5.npy.ok; done
for t in 1 2 3 4; do [ -f $D/m_u5_mice2.npy.P.npz ] && break; w8 3500; python3 /home/user/work/v18/s5up18.py mice2 $D/m_raw5.npy $D/m_R81.f4 $D/m_u5_mice2.npy 5; done
cp $D/m_u5_mice2.npy.P.npz /home/user/work/v18/t2_mice2_P.npz && rm -f $D/m_raw5.npy* && echo ALLDONE
