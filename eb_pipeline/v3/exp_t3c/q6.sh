cd /home/user/work/exp_t3c
while pgrep -f "p2.py mice1 3" >/dev/null; do sleep 5; done
M5='r3_0,r3e60_1,r3_2,enc3:rep3_a48_0,enc3:rep3_b64_0'
W='x:cnn2+cnn2+gall+gall,cnn2+ga48,gb64+o:gall'
python wfg.py mice1 3 "$W" > logs/wfg_mice1_3.log 2>&1
python wfg.py mice2 3 "$W" > logs/wfg_mice2_3.log 2>&1
python wf2.py mice1 > logs/wf2_mice1.log 2>&1; python wf2.py mice2 > logs/wf2_mice2.log 2>&1
python wfg.py mice1 0 "$W" > logs/wfg_mice1_0.log 2>&1
python wfg.py mice2 0 "$W" > logs/wfg_mice2_0.log 2>&1
python p2.py mice2 3 "i:$M5+i0:$M5+ix:$M5" > logs/p2c_mice2_3.log 2>&1
python p2.py mice1 0 "i:$M5" > logs/p2c_mice1_0.log 2>&1
python p2.py mice2 0 "i:$M5" > logs/p2c_mice2_0.log 2>&1
python e7.py mice1 b5 3,0 > logs/e7_mice1.log 2>&1; python e7.py mice2 b5 3,0 > logs/e7_mice2.log 2>&1
echo done > logs/q6.done
