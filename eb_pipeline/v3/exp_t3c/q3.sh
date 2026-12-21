cd /home/user/work/exp_t3c
V='i:r3e60_1+i:enc3:rep3_a48_0+i:r3_0,r3e60_1,enc3:rep3_a48_0+s:r3_0,r3e60_1,enc3:rep3_a48_0+io:r3_0,r3e60_1,enc3:rep3_a48_0'
VL=w4,b5 python p2.py mice1 3 $V > logs/p2b_mice1_3.log 2>&1; VL=w4,b5 python p2.py mice2 3 $V > logs/p2b_mice2_3.log 2>&1
W='k+kh+i:r3_0+i:r3_0,r3e60_1,enc3:rep3_a48_0'
python p2.py mice1 0 $W > logs/p2_mice1_0.log 2>&1; python p2.py mice2 0 $W > logs/p2_mice2_0.log 2>&1
