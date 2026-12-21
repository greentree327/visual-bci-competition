cd /home/user/work/exp_t3c
while pgrep -f "q1.sh" >/dev/null; do sleep 5; done
V='i:r3e60_1+i:enc3:rep3_a48_0+i:r3_0,r3e60_1,enc3:rep3_a48_0+s:r3_0,r3e60_1,enc3:rep3_a48_0+io:r3_0,r3e60_1,enc3:rep3_a48_0'
VL=w4,b5 python p2.py mice1 3 $V > logs/p2b_mice1_3.log 2>&1; VL=w4,b5 python p2.py mice2 3 $V > logs/p2b_mice2_3.log 2>&1
